#!/usr/bin/env python3
"""Render a test run_config.toml for the CLI: resolve its `@placeholders` and drop `[ci_fixture]`.

Each `tests/<pipeline>/run_config.toml` describes its own CI fixture in a `[ci_fixture]`
section (see scripts/provision_ci_org.py). Its inputs refer to the fixture with
placeholders, resolved here BY NAME in the CI organization (no UUID, no lock file):

    "@dataset_version"        -> version `dataset_version_name` of the dataset `ci_fixture.datasets.main.name`
    "@dataset_version:<role>" -> same, for `ci_fixture.datasets.<role>`
    "@model_version"          -> version `ci_fixture.model.version` of the model `ci_fixture.model.name`
    "@datalake"               -> datalake `org.datalake` (tests/ci_org.toml)

The rendered file (without the `[ci_fixture]` tables) is what `pxl-pipeline test` receives.
The organization of the CLI comes from its login context (`pxl-pipeline login`).

The token is read from the `PXL_API_TOKEN` environment variable (scripts/test_pipelines.sh
sets it from `--token`). The organization defaults to `[org].name` of tests/ci_org.toml.

Exit codes: 0 rendered, 3 test intentionally not run (`ci_fixture.skip`, or `ci_fixture.todo`
and fixture not provisioned yet; the reason is printed), 1 error (fixture missing, ...).

Usage:
    PXL_API_TOKEN=... python3 scripts/render_run_config.py --fixture mask_cropper \
        --config tests/mask_cropper/run_config.toml --out /tmp/run_config.toml
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

import tomllib

REPO = Path(__file__).resolve().parent.parent
PLACEHOLDER_RE = re.compile(r'"@([A-Za-z_]+)(?::([A-Za-z_0-9]+))?"')
HEADER_RE = re.compile(r"^\s*\[\[?\s*([^\[\]]+?)\s*\]\]?\s*(?:#.*)?$")
SECTION = "ci_fixture"
SKIP = 3


class FixtureNotFoundError(Exception):
    """The fixture is not provisioned in the CI organization."""


def strip_ci_fixture(text: str) -> str:
    """Remove every `[ci_fixture...]` table from a TOML text, keeping the rest untouched."""
    out: list[str] = []
    skipping = False
    for line in text.splitlines(keepends=True):
        header = HEADER_RE.match(line)
        if header:
            skipping = header.group(1).split(".")[0].strip() == SECTION
        if not skipping:
            out.append(line)
    return "".join(out)


def lookup(
    kind: str, role: str | None, fixture: str, fx: dict, org: dict, client
) -> str:
    """Return the id behind a placeholder, looked up by name with `client`."""
    from picsellia.exceptions import ResourceNotFoundError

    label = f"@{kind}{':' + role if role else ''}"
    try:
        if kind == "dataset_version":
            name = fx["datasets"][role or "main"]["name"]
            version = client.get_dataset(name).get_version(org["dataset_version_name"])
            return str(version.id)
        if kind == "model_version":
            model = fx["model"]
            return str(client.get_model(model["name"]).get_version(model["version"]).id)
        if kind == "datalake":
            return str(client.get_datalake(name=org["datalake"]).id)
    except KeyError as e:
        raise ValueError(
            f"{label}: [ci_fixture] of {fixture!r} has no {e} entry"
        ) from e
    except ResourceNotFoundError as e:
        raise FixtureNotFoundError(
            f"{label} of {fixture!r} was not found in the CI organization ({e})"
        ) from e
    raise ValueError(f"unknown placeholder @{kind}")


def render(text: str, fixture: str, fx: dict, org: dict, client) -> str:
    cache: dict[tuple[str, str | None], str] = {}

    def resolve(match: re.Match) -> str:
        key = (match.group(1), match.group(2))
        if key not in cache:
            cache[key] = lookup(key[0], key[1], fixture, fx, org, client)
        return f'"{cache[key]}"'

    return PLACEHOLDER_RE.sub(resolve, text)


def main() -> int:  # noqa: C901 - linear CLI flow
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--fixture", required=True, help="test name, e.g. mask_cropper")
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--org-file", type=Path, default=REPO / "tests/ci_org.toml")
    ap.add_argument(
        "--organization", help="CI organization (default: [org].name of the org file)"
    )
    args = ap.parse_args()

    org = tomllib.loads(args.org_file.read_text())["org"]
    text = args.config.read_text()
    fx = tomllib.loads(text).get(SECTION)
    if fx and "skip" in fx:
        print(f"skipped: {fx['skip']}")
        return SKIP

    rendered = strip_ci_fixture(text)
    if PLACEHOLDER_RE.search(rendered):
        if fx is None:
            print(
                f"error: {args.config.name} uses @placeholders but has no [{SECTION}] section",
                file=sys.stderr,
            )
            return 1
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
            rendered = render(rendered, args.fixture, fx, org, client)
        except FixtureNotFoundError as e:
            if "todo" in fx:
                print(f"skipped: not provisioned in Picsellia_CI ({fx['todo']})")
                return SKIP
            print(
                f"error: {e}\n  provision it with: scripts/provision_ci_org.py --only '{args.fixture}' --apply",
                file=sys.stderr,
            )
            return 1
        except Exception as e:  # noqa: BLE001 - report any API error as a failed render
            print(f"error: {type(e).__name__}: {e}", file=sys.stderr)
            return 1
    try:
        tomllib.loads(rendered)  # the result must stay valid TOML
    except tomllib.TOMLDecodeError as e:
        print(f"error: rendered config is not valid TOML ({e})", file=sys.stderr)
        return 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(rendered)
    return 0


if __name__ == "__main__":
    sys.exit(main())
