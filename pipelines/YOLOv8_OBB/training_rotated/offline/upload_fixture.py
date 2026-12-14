"""Upload a fixture made by ``offline/generate_fixture.py`` to Picsellia, with
real rotated rectangles, so the pipeline can run on the platform.

The platform API stores rotated rectangles since hinokuni v3.106 (staging since
v3.106.0-rc.3), but neither the studio nor the Python SDK can create them yet:
rectangles are posted to ``/api/annotation/<id>/bulk-rectangles`` with their
``rotation``, the endpoint ``Annotation.create_multiple_rectangles`` uses.

What ``--apply`` creates in the organization:

- the fixture images in the ``default`` datalake;
- dataset ``<dataset>``, version ``<version>`` (``OBJECT_DETECTION``, rotation
  activated), all splits in one version: the pipeline splits it;
- one annotation per image with its rotated rectangles;
- with ``--weights`` or ``--weights-from``: model ``<model>``, a new
  ``OBJECT_DETECTION`` version holding ``pretrained-weights``.

Then it exports the version as COCO and checks it is the export
``offline/platform_export.py`` expects, and prints the ``[input.*]`` blocks of a
run_config. Without ``--apply`` it only prints what it would do, offline.

The token is read from the environment (``PICSELLIA_STAGING_API_TOKEN`` on
STAGING, ``PICSELLIA_API_TOKEN`` otherwise, or ``--token-env``)::

    python -m offline.upload_fixture --fixture /tmp/obb_fixture --organization Picsellia_CI \\
        --weights-from <model_version_id> --weights-org test-account --apply
"""

import argparse
import json
import os
import tempfile

import numpy as np
import orjson
from offline.platform_export import Rectangle, rectangle_to_coco_bbox_segmentation
from picsellia import Client
from picsellia.exceptions import ResourceNotFoundError
from picsellia.types.enums import AnnotationFileType, Framework, InferenceType

HOSTS = {
    "STAGING": "https://staging.picsellia.com",
    "PROD": "https://app.picsellia.com",
}
SPLITS = ("train", "val", "test")
DATA_TAG = "ci-obb-fixture"
COORDINATE_TOLERANCE = 1e-2  # pixels: the export rounds corners to 3 decimals


def load_fixture(fixture: str) -> tuple[list[str], dict[str, list[Rectangle]]]:
    """Labels and rectangles per image file name, merged over the splits."""
    labels: list[str] = []
    rectangles: dict[str, list[Rectangle]] = {}
    for split in SPLITS:
        with open(os.path.join(fixture, "rectangles", f"{split}.json")) as f:
            content = json.load(f)
        labels = labels or content["labels"]
        for image in content["images"]:
            rectangles[image["file_name"]] = [
                Rectangle(**r) for r in image["rectangles"]
            ]
    return labels, rectangles


def image_paths(fixture: str) -> list[str]:
    return sorted(
        os.path.join(fixture, "images", split, name)
        for split in SPLITS
        for name in os.listdir(os.path.join(fixture, "images", split))
    )


def make_client(args: argparse.Namespace, organization: str) -> Client:
    token_env = args.token_env or (
        "PICSELLIA_STAGING_API_TOKEN"
        if args.env == "STAGING"
        else "PICSELLIA_API_TOKEN"
    )
    token = os.environ.get(token_env)
    if not token:
        raise SystemExit(f"❌ Set {token_env} (or pass --token-env).")
    return Client(api_token=token, organization_name=organization, host=HOSTS[args.env])


# --------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------


def create_dataset_version(client: Client, args: argparse.Namespace, paths: list[str]):
    try:
        dataset = client.get_dataset(args.dataset)
    except ResourceNotFoundError:
        dataset = client.create_dataset(args.dataset)
    else:
        try:
            dataset.get_version(args.version)
        except ResourceNotFoundError:
            pass
        else:
            raise SystemExit(f"❌ {args.dataset}/{args.version} already exists.")

    data = client.get_datalake().upload_data(paths, tags=[DATA_TAG])
    version = dataset.create_version(args.version, type=InferenceType.OBJECT_DETECTION)
    version.connection.patch(
        f"/api/dataset/version/{version.id}",
        data=orjson.dumps({"rotation_activated": True}),
    )
    version.add_data(data)
    print(f"✅ {args.dataset}/{args.version} created with {len(paths)} images")
    return version


def annotate(version, labels: list[str], rectangles: dict[str, list[Rectangle]]) -> int:
    label_ids = {name: str(version.create_label(name).id) for name in labels}
    created = 0
    for asset in version.list_assets():
        boxes = rectangles.get(asset.filename, [])
        if not boxes:
            continue
        annotation = asset.create_annotation(duration=0.0)
        payload = {
            "rectangles": [
                {
                    "x": r.x,
                    "y": r.y,
                    "w": r.w,
                    "h": r.h,
                    "rotation": r.rotation,
                    "label_id": label_ids[r.label],
                }
                for r in boxes
            ]
        }
        version.connection.post(
            f"/api/annotation/{annotation.id}/bulk-rectangles",
            data=orjson.dumps(payload),
        )
        created += len(boxes)
    print(f"✅ {created} rectangles created")
    return created


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------


def create_model_version(client: Client, args: argparse.Namespace, weights_path: str):
    try:
        model = client.get_model(args.model)
    except ResourceNotFoundError:
        model = client.create_model(args.model)
    model_version = model.create_version(
        type=InferenceType.OBJECT_DETECTION, framework=Framework.ONNX
    )
    model_version.store("pretrained-weights", weights_path)
    print(f"✅ {args.model}/{model_version.name} created with pretrained-weights")
    return model_version


def resolve_weights(args: argparse.Namespace, tmp_dir: str) -> str | None:
    if args.weights:
        return args.weights
    if not args.weights_from:
        return None
    source = make_client(args, args.weights_org or args.organization)
    model_file = source.get_model_version_by_id(args.weights_from).get_file(
        "pretrained-weights"
    )
    model_file.download(tmp_dir)
    return os.path.join(tmp_dir, model_file.filename)


# --------------------------------------------------------------------------
# Verification
# --------------------------------------------------------------------------


def verify_export(version, rectangles: dict[str, list[Rectangle]], tmp_dir: str) -> int:
    """Export the version as COCO and compare it with the expected platform
    export of the fixture rectangles. Returns the number of mismatching images."""
    path = version.export_annotation_file(AnnotationFileType.COCO, tmp_dir)
    with open(path) as f:
        coco = json.load(f)
    by_image: dict[int, list[dict]] = {}
    for ann in coco["annotations"]:
        by_image.setdefault(ann["image_id"], []).append(ann)

    mismatches = 0
    for image in coco["images"]:
        exported = sorted(
            _shape_key(a["bbox"], a["segmentation"])
            for a in by_image.get(image["id"], [])
        )
        expected = sorted(
            _shape_key(*rectangle_to_coco_bbox_segmentation(r))
            for r in rectangles.get(image["file_name"], [])
        )
        if not _same_shapes(exported, expected):
            mismatches += 1
            print(
                f"❌ {image['file_name']}: exported {exported} != expected {expected}"
            )
    return mismatches


def _shape_key(bbox, segmentation) -> list[float]:
    return [float(v) for v in bbox] + [float(v) for ring in segmentation for v in ring]


def _same_shapes(a: list[list[float]], b: list[list[float]]) -> bool:
    return len(a) == len(b) and all(
        len(x) == len(y) and np.allclose(x, y, atol=COORDINATE_TOLERANCE)
        for x, y in zip(a, b, strict=True)
    )


# --------------------------------------------------------------------------


def print_run_config(version, model_version) -> None:
    print("\n# run_config blocks")
    print(f'[input.train_dataset_version]\nid = "{version.id}"')
    if model_version is not None:
        print(f'\n[input.model_version]\nid = "{model_version.id}"')


def apply(args: argparse.Namespace, labels, rectangles, paths) -> None:
    client = make_client(args, args.organization)
    with tempfile.TemporaryDirectory() as tmp_dir:
        weights_path = resolve_weights(args, tmp_dir)
        version = create_dataset_version(client, args, paths)
        annotate(version, labels, rectangles)
        model_version = (
            create_model_version(client, args, weights_path) if weights_path else None
        )
        mismatches = verify_export(version, rectangles, tmp_dir)
    if mismatches:
        raise SystemExit(
            f"❌ COCO export differs from offline/platform_export.py on {mismatches} images"
        )
    print("✅ COCO export matches offline/platform_export.py")
    print_run_config(version, model_version)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--fixture", required=True)
    parser.add_argument("--organization", required=True)
    parser.add_argument("--env", choices=sorted(HOSTS), default="STAGING")
    parser.add_argument("--token-env", help="environment variable holding the token")
    parser.add_argument("--dataset", default="ci-YOLOv8_OBB-training_rotated")
    parser.add_argument("--version", default="fixture-v1")
    parser.add_argument("--model", default="ci-yolov8-obb")
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument("--weights", help="local OBB checkpoint, e.g. yolov8n-obb.pt")
    weights.add_argument(
        "--weights-from", help="model version id to copy pretrained-weights from"
    )
    parser.add_argument("--weights-org", help="organization of --weights-from")
    parser.add_argument(
        "--apply", action="store_true", help="really create the objects"
    )
    args = parser.parse_args()

    labels, rectangles = load_fixture(args.fixture)
    paths = image_paths(args.fixture)
    n_rect = sum(len(r) for r in rectangles.values())
    n_rot = sum(1 for rs in rectangles.values() for r in rs if r.rotation)
    print(
        f"{args.env} / {args.organization}: dataset {args.dataset}/{args.version}, "
        f"{len(paths)} images, {n_rect} rectangles ({n_rot} rotated), labels {labels}"
    )
    if args.weights or args.weights_from:
        source = (
            args.weights
            or f"{args.weights_org or args.organization} model version {args.weights_from}"
        )
        print(
            f"model {args.model}: new OBJECT_DETECTION version, pretrained-weights from {source}"
        )
    if not args.apply:
        print("Dry run: nothing created. Add --apply to create these objects.")
        return
    apply(args, labels, rectangles, paths)


if __name__ == "__main__":
    main()
