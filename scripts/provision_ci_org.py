#!/usr/bin/env python3
"""Provision the CI fixtures of the `Picsellia_CI` staging organization.

Every `tests/<pipeline>/run_config.toml` describes its own fixture in a `[ci_fixture]`
section (removed before the CLI sees the file, see scripts/render_run_config.py):

    [ci_fixture]
    # skip = "reason"          # test intentionally not run, nothing to provision
    # todo = "reason"          # not provisioned unless --include-todo (test skipped until then)

    [ci_fixture.datasets.main]   # one table per dataset; roles: main, detection, test, ...
    name = "ci-mask_cropper"     # dataset created in the CI org (version `dataset_version_name`)
    source = "demo"              # a [sources.*] entry of tests/ci_org.toml
    source_version_id = "..."    # dataset version to copy (read only)
    # max_images = 15            # default: [org].max_images of tests/ci_org.toml
    # annotations = false        # do not copy annotations (e.g. videos)
    # copy_metadata = true       # also copy the data metadata

    [ci_fixture.model]           # at most one model
    name = "ci-yolov8"
    version = "v1"
    source = "test"
    source_version_id = "..."    # model version to copy
    # skip_files = ["onnx-model"]  # files produced by the pipeline, not copied

The script copies a small subset of each source dataset (with its COCO annotations) and the
weights of each source model into the CI org. Several tests can declare the same dataset or
model, provided the definitions are identical.

Safety:
  * DRY-RUN by default: only read calls are made, nothing is created. Writing
    requires `--apply` (and a typed confirmation unless `--yes`).
  * Only the CI client ever writes; the source clients are only read.
  * Idempotent: existing datasets/versions/models/files are reused, a version
    that already holds assets is not uploaded again.
  * Nothing to commit afterwards: the tests find the fixtures by name.

Usage:
  uv run python scripts/provision_ci_org.py                      # dry-run, all
  uv run python scripts/provision_ci_org.py --only 'mask_*'      # dry-run, subset
  uv run python scripts/provision_ci_org.py --apply              # really create

Tokens come from the environment variables named in `[sources.*].token_env`
(never from arguments), plus `PXL_API_TOKEN_STAGING` for the CI org itself.
"""

from __future__ import annotations

import argparse
import fnmatch
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path

import tomllib

REPO = Path(__file__).resolve().parent.parent
UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
DATA_TAG = "ci-fixture"
CI_TOKEN_ENV = "PXL_API_TOKEN_STAGING"
SECTION = "ci_fixture"


# --------------------------------------------------------------------------- fixtures
def collect_fixtures(tests_dir: Path) -> dict[str, dict]:
    """Return {test name: [ci_fixture] section} for every run_config.toml that has one."""
    fixtures: dict[str, dict] = {}
    for cfg in sorted(tests_dir.glob("**/run_config.toml")):
        section = tomllib.loads(cfg.read_text()).get(SECTION)
        if section is not None:
            fixtures[str(cfg.parent.relative_to(tests_dir))] = section
    return fixtures


def check_spec(key: str, label: str, spec: dict, sources: dict) -> list[str]:
    errors = []
    required: tuple[str, ...] = ("name", "source", "source_version_id")
    required += ("version",) if label == "model" else ()
    for field in required:
        if field not in spec:
            errors.append(f"{key}.{label}: missing '{field}'")
    if spec.get("source") not in sources:
        errors.append(f"{key}.{label}: unknown source {spec.get('source')!r}")
    if not UUID_RE.match(str(spec.get("source_version_id", ""))):
        errors.append(f"{key}.{label}: source_version_id is not a UUID")
    return errors


def validate(fixtures: dict[str, dict], org: dict, sources: dict) -> list[str]:
    errors: list[str] = []
    for name, src in sources.items():
        errors += [
            f"[sources.{name}] is missing '{f}'"
            for f in ("org", "host", "token_env")
            if f not in src
        ]
    errors += [
        f"[org] is missing '{f}'"
        for f in ("name", "host", "datalake", "max_images", "dataset_version_name")
        if f not in org
    ]
    seen: dict[tuple[str, ...], tuple[str, dict]] = {}
    for key, fx in fixtures.items():
        if "skip" in fx:
            continue
        specs: list[tuple[str, dict, tuple[str, ...]]] = [
            (f"datasets.{r}", d, ("dataset", d.get("name", "")))
            for r, d in fx.get("datasets", {}).items()
        ]
        if "model" in fx:
            m = fx["model"]
            specs.append(
                ("model", m, ("model", m.get("name", ""), m.get("version", "")))
            )
        if fx.get("datasets") and "main" not in fx["datasets"]:
            errors.append(f"{key}: datasets need a 'main' role")
        for label, spec, ident in specs:
            errors += check_spec(key, label, spec, sources)
            if ident in seen and seen[ident][1] != spec:
                errors.append(
                    f"{key}.{label}: conflicts with the definition of the same "
                    f"{ident[0]} in {seen[ident][0]}"
                )
            seen.setdefault(ident, (key, spec))
    return errors


# --------------------------------------------------------------------------- helpers
def log(msg: str) -> None:
    print(msg, flush=True)


def get_or_none(fn, *args, **kwargs):
    from picsellia.exceptions import ResourceNotFoundError

    try:
        return fn(*args, **kwargs)
    except ResourceNotFoundError:
        return None


def used_sources(fixtures: dict) -> set[str]:
    used: set[str] = set()
    for fx in fixtures.values():
        used |= {d["source"] for d in fx.get("datasets", {}).values()}
        if "model" in fx:
            used.add(fx["model"]["source"])
    return used


# --------------------------------------------------------------------------- dataset
def provision_dataset(
    role: str, spec: dict, org: dict, src_client, target, apply: bool, work: Path
) -> None:
    src = src_client.get_dataset_version_by_id(spec["source_version_id"])
    n = spec.get("max_images", org["max_images"])
    log(
        f"    [{role}] source {src.name} / {src.version} ({src.type}) -> copy up to {n}"
    )

    ds = get_or_none(target.get_dataset, spec["name"])
    dv = get_or_none(ds.get_version, org["dataset_version_name"]) if ds else None
    already = len(dv.list_assets(limit=1)) if dv else 0
    log(
        f"    [{role}] target {spec['name']}: dataset {'exists' if ds else 'to create'}, "
        f"version {'exists' if dv else 'to create'}, {'already filled' if already else 'empty'}"
    )
    if not apply or already:
        return

    from picsellia.types.enums import AnnotationFileType

    ds = ds or target.create_dataset(
        spec["name"], description=f"CI fixture copied from '{src.name}' (generated)"
    )
    dv = dv or ds.create_version(
        org["dataset_version_name"], description="CI fixture (generated)", type=src.type
    )
    assets = src.list_assets(limit=n)
    files_dir, ann_dir = work / role / "files", work / role / "ann"
    files_dir.mkdir(parents=True, exist_ok=True)
    ann_dir.mkdir(parents=True, exist_ok=True)
    assets.download(str(files_dir))
    kept = [a for a in assets if (files_dir / a.filename).exists()]
    if not kept:
        raise RuntimeError(f"[{role}] no asset could be downloaded")
    kwargs = {}
    if spec.get("copy_metadata"):
        kwargs["metadata"] = [dict(a.get_data().metadata or {}) for a in kept]
    data = target.get_datalake(name=org["datalake"]).upload_data(
        filepaths=[files_dir / a.filename for a in kept], tags=[DATA_TAG], **kwargs
    )
    dv.add_data(data)
    log(f"    [{role}] uploaded {len(kept)} files{' with metadata' if kwargs else ''}")

    if not spec.get("annotations", True):
        log(f"    [{role}] annotations: not copied")
        return
    try:
        ann_file = src.export_annotation_file(
            AnnotationFileType.COCO, target_path=str(ann_dir), assets=assets
        )
        result = dv.import_annotations_coco_file(
            ann_file, force_create_label=True, fail_on_asset_not_found=False
        )
        log(
            f"    [{role}] annotations imported on {len(result)} assets, {sum(result.values())} shapes"
        )
    except Exception as e:  # noqa: BLE001 - keep the dataset, report it
        log(f"    [{role}] WARNING annotations not imported ({type(e).__name__}: {e})")


# --------------------------------------------------------------------------- model
def provision_model(spec: dict, src_client, target, apply: bool, work: Path) -> None:
    src_mv = src_client.get_model_version_by_id(spec["source_version_id"])
    skip = set(spec.get("skip_files", []))
    src_files = [f for f in src_mv.list_files() if f.name not in skip]
    log(
        f"    [model] source {src_mv.origin_name}/{src_mv.name} -> {spec['name']}/{spec['version']} "
        f"({len(src_files)} files{', skipping ' + ', '.join(sorted(skip)) if skip else ''})"
    )

    model = get_or_none(target.get_model, spec["name"])
    mv = get_or_none(model.get_version, spec["version"]) if model else None
    present = {f.name for f in mv.list_files()} if mv else set()
    missing = [f for f in src_files if f.name not in present]
    log(
        f"    [model] target: model {'exists' if model else 'to create'}, "
        f"version {'exists' if mv else 'to create'}, {len(missing)} file(s) to copy"
    )
    if not apply:
        return

    model = model or target.create_model(
        spec["name"], description=f"CI copy of {src_mv.origin_name} (generated)"
    )
    mv = mv or model.create_version(
        name=spec["version"],
        framework=src_mv.framework,
        type=src_mv.type,
        labels=src_mv.labels,
    )
    files_dir = work / "model"
    files_dir.mkdir(parents=True, exist_ok=True)
    for f in missing:
        f.download(str(files_dir))
        mv.store(f.name, files_dir / f.filename)
        log(f"    [model] stored {f.name}")


# --------------------------------------------------------------------------- main
def main() -> int:  # noqa: C901 - linear CLI flow
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--tests-dir", type=Path, default=REPO / "tests")
    ap.add_argument("--org-file", type=Path, default=REPO / "tests/ci_org.toml")
    ap.add_argument(
        "--only", action="append", help="fnmatch pattern on the test name (repeatable)"
    )
    ap.add_argument(
        "--apply",
        action="store_true",
        help="really create things in the CI org (default: dry-run)",
    )
    ap.add_argument(
        "--yes", action="store_true", help="with --apply: skip the typed confirmation"
    )
    ap.add_argument(
        "--include-todo",
        action="store_true",
        help="also process fixtures flagged 'todo'",
    )
    args = ap.parse_args()

    conf = tomllib.loads(args.org_file.read_text())
    org, sources = conf["org"], conf.get("sources", {})
    all_fixtures = collect_fixtures(args.tests_dir)
    errors = validate(all_fixtures, org, sources)
    if errors:
        raise SystemExit("invalid [ci_fixture] sections:\n  " + "\n  ".join(errors))

    matched = {
        k: v
        for k, v in all_fixtures.items()
        if not args.only or any(fnmatch.fnmatch(k, p) for p in args.only)
    }
    on_hold = {k: v["skip"] for k, v in matched.items() if "skip" in v}
    todo = {k: v["todo"] for k, v in matched.items() if "todo" in v and "skip" not in v}
    selected = {
        k: v
        for k, v in matched.items()
        if k not in on_hold and (args.include_todo or k not in todo)
    }
    log(
        f"fixtures OK: {len(all_fixtures)} declared, {len(matched)} matched, "
        f"{len(on_hold)} skipped, {len(todo) if not args.include_todo else 0} todo"
    )
    for k, why in on_hold.items():
        log(f"  - skip {k}: {why}")
    for k, why in todo.items():
        if not args.include_todo:
            log(f"  - todo {k}: {why}")

    needed = {CI_TOKEN_ENV} | {sources[s]["token_env"] for s in used_sources(selected)}
    missing = sorted(n for n in needed if not os.environ.get(n))
    if missing:
        log(
            f"\nvalidated only; set {', '.join(missing)} to check the sources and targets"
        )
        return 0 if not args.apply else 2

    if args.apply and not args.yes:
        answer = input(
            f"\nThis will CREATE data in '{org['name']}' on {org['host']}. Type '{org['name']}' to continue: "
        )
        if answer.strip() != org["name"]:
            log("aborted")
            return 1

    from picsellia import Client

    target = Client(
        api_token=os.environ[CI_TOKEN_ENV],
        organization_name=org["name"],
        host=org["host"],
    )
    clients: dict[str, Client] = {}

    def source_client(name: str):
        if name not in clients:
            s = sources[name]
            clients[name] = Client(
                api_token=os.environ[s["token_env"]],
                organization_name=s["org"],
                host=s["host"],
            )
        return clients[name]

    failures: list[str] = []
    log(f"\n{'APPLY' if args.apply else 'DRY-RUN'} on {org['name']} ({org['host']})\n")

    for key, fx in selected.items():
        log(f"[{key}]")
        work = Path(tempfile.mkdtemp(prefix="ci-fixture-"))
        try:
            for role, spec in fx.get("datasets", {}).items():
                provision_dataset(
                    role,
                    spec,
                    org,
                    source_client(spec["source"]),
                    target,
                    args.apply,
                    work,
                )
            if "model" in fx:
                spec = fx["model"]
                provision_model(
                    spec, source_client(spec["source"]), target, args.apply, work
                )
            if not fx.get("datasets") and "model" not in fx:
                log("    datalake-only fixture: nothing to copy")
        except Exception as e:  # noqa: BLE001 - one failing fixture must not stop the others
            failures.append(key)
            log(f"    FAILED {type(e).__name__}: {e}")
        finally:
            shutil.rmtree(work, ignore_errors=True)

    log(
        f"\n{len(selected) - len(failures)} ok, {len(failures)} failed"
        + (f": {', '.join(failures)}" if failures else "")
    )
    if not args.apply:
        log("dry-run: nothing was created. Re-run with --apply to provision.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
