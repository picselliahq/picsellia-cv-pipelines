#!/usr/bin/env python3
"""Copy ONE dataset version or model version into the `Picsellia_CI` staging org.

Used when a test needs a new object. It creates the object in `Picsellia_CI` (dry-run by
default) and prints the `[input.*]` TOML block to paste in the test's `run_config.toml`:
the real ids and the object information, nothing else to maintain.

    # a small dataset (15 images + annotations) copied from the public demo org
    scripts/copy_to_ci_org.py dataset --source demo --id <dataset_version_id> \
        --name ci-my_pipeline [--max-images 15] [--no-annotations] [--copy-metadata] --apply

    # a base model (all its files) copied from test-account
    scripts/copy_to_ci_org.py model --source test --id <model_version_id> \
        --name ci-my_model --version v1 [--skip-file onnx-model] --apply

Sources (`--source`): demo = Demo-Account (prod, token PXL_API_TOKEN_PROD), test = test-account
(staging) and ci = Picsellia_CI itself (staging, to reuse an object). The CI org is always written
with PXL_API_TOKEN_STAGING. Tokens come from the environment, never from arguments.

Safety: dry-run by default (read calls only); `--apply` asks to type the org name unless `--yes`.
Idempotent: an existing dataset / version / model / file is reused, a version that already holds
assets is not uploaded again. Re-running without `--apply` on an existing object just prints
its block.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
from pathlib import Path

CI_ORG = "Picsellia_CI"
HOST = "https://staging.picsellia.com"
DATALAKE = "default"
VERSION_NAME = "fixture-v1"
DATA_TAG = "ci-fixture"
CI_TOKEN_ENV = "PXL_API_TOKEN_STAGING"
SOURCES = {
    "demo": ("Demo-Account", "https://app.picsellia.com", "PXL_API_TOKEN_PROD"),
    "test": ("test-account", HOST, "PXL_API_TOKEN_STAGING"),
    "ci": (CI_ORG, HOST, "PXL_API_TOKEN_STAGING"),
}


def log(msg: str) -> None:
    print(msg, flush=True)


def get_or_none(fn, *args):
    from picsellia.exceptions import ResourceNotFoundError

    try:
        return fn(*args)
    except ResourceNotFoundError:
        return None


def dataset_block(target, ds, dv, origin: str) -> str:
    url = (
        f"{HOST}/{target.id}/dataset/{ds.id}/version/{dv.id}"
        "/assets?offset=0&q=&order_by=-created_at"
    )
    return "\n".join(
        [
            "[input.dataset_version]",
            f'id = "{dv.id}"',
            f'name = "{dv.version}"',
            f'origin_name = "{ds.name}"',
            f'url = "{url}"',
            f"# {origin}",
        ]
    )


def model_block(target, model, mv, origin: str) -> str:
    return "\n".join(
        [
            "[input.model_version]",
            f'id = "{mv.id}"',
            f'name = "{mv.name}"',
            f'origin_name = "{model.name}"',
            f'url = "{HOST}/{target.id}/model/{model.id}/version/{mv.id}"',
            f"# {origin}",
        ]
    )


def copy_dataset(args, src_client, target, work: Path) -> None:
    from picsellia.types.enums import AnnotationFileType

    src = src_client.get_dataset_version_by_id(args.id)
    origin = f"copied from {args.source_org} ({src.name} / {src.version}), source version {args.id}"
    log(
        f"source : {src.name} / {src.version} ({src.type}) -> up to {args.max_images} images"
    )

    ds = get_or_none(target.get_dataset, args.name)
    dv = get_or_none(ds.get_version, VERSION_NAME) if ds else None
    filled = len(dv.list_assets(limit=1)) if dv else 0
    log(
        f"target : {args.name}: dataset {'exists' if ds else 'to create'}, "
        f"version {'exists' if dv else 'to create'}, {'already filled' if filled else 'empty'}"
    )
    if args.apply and not filled:
        ds = ds or target.create_dataset(
            args.name, description=f"CI copy of '{src.name}' (generated)"
        )
        dv = dv or ds.create_version(
            VERSION_NAME, description="CI copy (generated)", type=src.type
        )
        assets = src.list_assets(limit=args.max_images)
        files_dir, ann_dir = work / "files", work / "ann"
        files_dir.mkdir()
        ann_dir.mkdir()
        assets.download(str(files_dir))
        kept = [a for a in assets if (files_dir / a.filename).exists()]
        if not kept:
            raise RuntimeError("no asset could be downloaded")
        kwargs = {}
        if args.copy_metadata:
            kwargs["metadata"] = [dict(a.get_data().metadata or {}) for a in kept]
        data = target.get_datalake(name=DATALAKE).upload_data(
            filepaths=[files_dir / a.filename for a in kept], tags=[DATA_TAG], **kwargs
        )
        dv.add_data(data)
        log(f"uploaded {len(kept)} files")
        if args.annotations:
            ann_file = src.export_annotation_file(
                AnnotationFileType.COCO, target_path=str(ann_dir), assets=assets
            )
            result = dv.import_annotations_coco_file(
                ann_file, force_create_label=True, fail_on_asset_not_found=False
            )
            log(
                f"annotations imported on {len(result)} assets, {sum(result.values())} shapes"
            )
    if ds and dv:
        log(
            "\n# paste in the run_config.toml:\n"
            + dataset_block(target, ds, dv, origin)
        )


def copy_model(args, src_client, target, work: Path) -> None:
    src = src_client.get_model_version_by_id(args.id)
    origin = f"copied from {args.source_org} ({src.origin_name} / {src.name}), source version {args.id}"
    skip = set(args.skip_file)
    files = [f for f in src.list_files() if f.name not in skip]
    log(f"source : {src.origin_name} / {src.name} ({len(files)} files)")

    model = get_or_none(target.get_model, args.name)
    mv = get_or_none(model.get_version, args.version) if model else None
    present = {f.name for f in mv.list_files()} if mv else set()
    missing = [f for f in files if f.name not in present]
    log(
        f"target : {args.name}/{args.version}: model {'exists' if model else 'to create'}, "
        f"version {'exists' if mv else 'to create'}, {len(missing)} file(s) to copy"
    )
    if args.apply:
        model = model or target.create_model(
            args.name, description=f"CI copy of {src.origin_name} (generated)"
        )
        mv = mv or model.create_version(
            name=args.version,
            framework=src.framework,
            type=src.type,
            labels=src.labels,
        )
        for f in missing:
            f.download(str(work))
            mv.store(f.name, work / f.filename)
            log(f"stored {f.name}")
    if model and mv:
        log(
            "\n# paste in the run_config.toml:\n"
            + model_block(target, model, mv, origin)
        )


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="kind", required=True)
    for kind in ("dataset", "model"):
        p = sub.add_parser(kind)
        p.add_argument("--source", choices=SOURCES, required=True)
        p.add_argument("--id", required=True, help=f"{kind} version id to copy")
        p.add_argument("--name", required=True, help=f"name of the {kind} in {CI_ORG}")
        p.add_argument(
            "--apply", action="store_true", help="really create (default: dry-run)"
        )
        p.add_argument(
            "--yes", action="store_true", help="with --apply: no confirmation"
        )
    ds, md = sub.choices["dataset"], sub.choices["model"]
    ds.add_argument("--max-images", type=int, default=15)
    ds.add_argument("--no-annotations", dest="annotations", action="store_false")
    ds.add_argument("--copy-metadata", action="store_true")
    md.add_argument("--version", required=True, help="name of the model version")
    md.add_argument("--skip-file", action="append", default=[], help="file not copied")
    args = ap.parse_args()

    args.source_org, source_host, source_env = SOURCES[args.source]
    missing = [e for e in {CI_TOKEN_ENV, source_env} if not os.environ.get(e)]
    if missing:
        log(f"set {', '.join(sorted(missing))} first")
        return 2
    if args.apply and not args.yes:
        answer = input(
            f"This will CREATE data in '{CI_ORG}' on {HOST}. Type '{CI_ORG}' to continue: "
        )
        if answer.strip() != CI_ORG:
            log("aborted")
            return 1

    from picsellia import Client

    target = Client(
        api_token=os.environ[CI_TOKEN_ENV], organization_name=CI_ORG, host=HOST
    )
    src_client = Client(
        api_token=os.environ[source_env],
        organization_name=args.source_org,
        host=source_host,
    )
    log(f"{'APPLY' if args.apply else 'DRY-RUN'} on {CI_ORG} ({HOST})\n")
    work = Path(tempfile.mkdtemp(prefix="ci-copy-"))
    try:
        (copy_dataset if args.kind == "dataset" else copy_model)(
            args, src_client, target, work
        )
    finally:
        shutil.rmtree(work, ignore_errors=True)
    if not args.apply:
        log("\ndry-run: nothing was created. Re-run with --apply to create.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
