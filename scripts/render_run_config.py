#!/usr/bin/env python3
"""Render a test run_config.toml by resolving its `@placeholders` to Picsellia_CI ids.

The run_configs under `tests/` hold no hard-coded UUIDs. They hold placeholders
that are resolved here, by NAME, in the CI organization (fixtures created by
`scripts/provision_ci_org.py --apply`). The fixture name is the path of the test
folder under `tests/`, e.g. `yolov8/pre_annotation`:

    "@dataset_version"  -> version `dataset_version_name` of the dataset `fixtures.<name>.dataset`
    "@model_version"    -> version `fixtures.<name>.model_version` of the model `fixtures.<name>.model`
    "@datalake"         -> datalake `org.datalake`

There is no lock file to maintain: provisioning a fixture is enough.

The token is read from the `PXL_API_TOKEN` environment variable (scripts/test_pipelines.sh
sets it from `--token`). The organization defaults to `[org].name` of the manifest.
`pxl-pipeline test` itself takes the organization from the login context.

Exit codes: 0 rendered, 3 fixture intentionally not tested (on hold, or flagged `todo`
and not provisioned yet; the reason is printed), 1 error (fixture missing, ...).

Usage:
    PXL_API_TOKEN=... python3 scripts/render_run_config.py --fixture yolov8/pre_annotation \
        --config tests/yolov8/pre_annotation/run_config.toml --out /tmp/run_config.toml
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

import tomllib

REPO = Path(__file__).resolve().parent.parent
PLACEHOLDER_RE = re.compile(r'"@([A-Za-z_]+)"')
SKIP = 3


class FixtureNotFoundError(Exception):
    """The fixture is not provisioned in the CI organization."""


def lookup(kind: str, fixture: str, fx: dict, org: dict, client) -> str:
    """Return the id behind a placeholder, looked up by name with `client`."""
    from picsellia.exceptions import ResourceNotFoundError

    try:
        if kind == "dataset_version":
            return str(
                client.get_dataset(fx["dataset"])
                .get_version(org["dataset_version_name"])
                .id
            )
        if kind == "model_version":
            return str(
                client.get_model(fx["model"]).get_version(fx["model_version"]).id
            )
        if kind == "datalake":
            return str(client.get_datalake(name=org["datalake"]).id)
    except KeyError as e:
        raise ValueError(
            f"@{kind}: the fixture {fixture!r} has no {e} in the manifest"
        ) from e
    except ResourceNotFoundError as e:
        raise FixtureNotFoundError(
            f"@{kind} of {fixture!r} was not found in the CI organization ({e})"
        ) from e
    raise ValueError(f"unknown placeholder @{kind}")


def render(text: str, fixture: str, fx: dict, org: dict, client) -> str:
    cache: dict[str, str] = {}

    def resolve(match: re.Match) -> str:
        kind = match.group(1)
        if kind not in cache:
            cache[kind] = lookup(kind, fixture, fx, org, client)
        return f'"{cache[kind]}"'

    return PLACEHOLDER_RE.sub(resolve, text)


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--fixture", required=True, help="fixture name, e.g. yolov8/pre_annotation"
    )
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, default=REPO / "tests/fixtures.toml")
    ap.add_argument(
        "--organization", help="CI organization (default: [org].name of the manifest)"
    )
    args = ap.parse_args()

    manifest = tomllib.loads(args.manifest.read_text())
    org = manifest["org"]
    if args.fixture in manifest.get("skipped", {}):
        print(f"skipped: {manifest['skipped'][args.fixture]['reason']}")
        return SKIP
    if args.fixture not in manifest.get("fixtures", {}):
        print(
            f"error: '{args.fixture}' is not declared in {args.manifest.name}",
            file=sys.stderr,
        )
        return 1
    fx = manifest["fixtures"][args.fixture]

    text = args.config.read_text()
    rendered = text
    if PLACEHOLDER_RE.search(text):
        token = os.environ.get("PXL_API_TOKEN")
        if not token:
            print(
                "error: PXL_API_TOKEN is required to resolve the fixtures (pass --token to test_pipelines.sh)",
                file=sys.stderr,
            )
            return 1
        try:
            from picsellia import Client

            client = Client(
                api_token=token,
                organization_name=args.organization or org["name"],
                host=org["host"],
            )
            rendered = render(text, args.fixture, fx, org, client)
            tomllib.loads(rendered)  # the result must stay valid TOML
        except FixtureNotFoundError as e:
            if "todo" in fx:
                print(f"skipped: not provisioned in Picsellia_CI ({fx['todo']})")
                return SKIP
            print(
                f"error: {e}\n  provision it with: scripts/provision_ci_org.py --only '{args.fixture}' --apply",
                file=sys.stderr,
            )
            return 1
        except Exception as e:  # noqa: BLE001 - report any API / TOML error as a failed render
            print(f"error: {type(e).__name__}: {e}", file=sys.stderr)
            return 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(rendered)
    return 0


if __name__ == "__main__":
    sys.exit(main())
