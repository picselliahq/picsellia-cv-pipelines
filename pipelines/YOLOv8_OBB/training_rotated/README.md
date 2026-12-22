# YOLOv8 OBB — Training on rotated rectangles

Trains a YOLOv8 Oriented Bounding Box detector on a Picsellia
**`OBJECT_DETECTION`** dataset whose rectangles carry a **rotation** (the
platform's upcoming native oriented bounding boxes). The test-split predictions
are pushed back to the experiment as **rotated rectangles**.

> **Status: not released yet.** Neither the released platform nor the Python
> SDK handle rotated rectangles. This pipeline follows the export format of the
> platform branch (picselliahq/hinokuni `development`, OBB stack #9506, #10014,
> #10015) and is validated **offline** with generated annotations, see
> [Local validation](#local-validation).

Use the sibling pipeline `YOLOv8_OBB/training` when the ground truth is stored
as polygons (e.g. the output of `mask_to_obb`).

---

## How the platform will store and export oriented boxes

An oriented box is a regular rectangle with a `rotation` field (#9506):

- `rotation` is in **degrees, clockwise on screen** (y axis down), **around the
  box centre**, normalized to `[0, 180)` and rounded to 3 decimals;
- `x, y, w, h` stay integers; `(x, y)` is the top-left corner of the
  **unrotated** box, so a rotated box may have a negative origin (an unrotated
  one may not);
- `rotation_activated` on the dataset version only lets the studio rotate boxes.

The COCO export (#10014), which this pipeline downloads through
`load_coco_datasets`, has no rotation field, so:

| Rectangle | `bbox` | `segmentation` | `area` |
|---|---|---|---|
| rotated | axis-aligned envelope | `[[x1, y1, x2, y2, x3, y3, x4, y4]]`, the 4 corners clockwise on screen, rounded to 3 decimals | `w * h` |
| unrotated | `[x, y, w, h]` | `[]` | `w * h` |

The `YOLO_OBB` export (#10015) writes `class x1 y1 x2 y2 x3 y3 x4 y4`, corners
normalized and clamped to `[0, 1]`. The SDK will not offer it at first, so the
pipeline builds the same lines from the COCO export, and the local validation
checks they are identical.

`offline/platform_export.py` is a copy of that platform code. If the PRs change
before release, update it and regenerate the fixtures.

---

## What the pipeline does

```
load_coco_datasets ──► prepare_obb_dataset ──► YOLO(...).train ──► test split
  COCO per split        labels/<split>/*.txt     metrics + plots     val(split="test") metrics
  (rotated corners)     (YOLO OBB format)        in experiment       + rotated-rectangle evaluations
```

1. **`load_coco_datasets()`** downloads each split (`train`, `val`, `test`).
2. **`prepare_obb_dataset()`** (`utils/data.py`) writes one YOLO-OBB line per
   rectangle: the 4 corners from `segmentation` for a rotated box, the corners
   of `bbox` otherwise, normalized and clamped to `[0, 1]`. Polygons, RLE masks
   and unknown labels are skipped and counted. It fails if no rectangle could
   be converted and warns if none is rotated.
3. **`load_ultralytics_model()`** loads the `pretrained-weights` file of the
   experiment's base model version (a `yolov8{n,s,m,l,x}-obb.pt` checkpoint).
4. **Training** (`utils/training.py` builds the `YOLO.train` arguments) with
   `UltralyticsObbCallbacks` logging losses, LRs, metrics and plots;
   `best.pt` is stored as the `best-model` artifact.
5. **Test split** (`utils/evaluation.py`):
   - `model.val(split="test")` computes precision, recall, mAP50 and mAP50-95
     with **rotated IoU**, logged as `test/...` values and a `test/metrics`
     per-class table;
   - each `obb.xywhr` prediction becomes a Picsellia rectangle
     (`x = cx - w/2`, `y = cy - h/2`, `rotation = degrees(r)` normalized like
     the platform; Ultralytics and Picsellia share the same angle convention)
     and is posted as an experiment evaluation **with its rotation**.

---

## Input requirements

- **Datasets**: `OBJECT_DETECTION` dataset version(s), rotated or not.
  - 1 dataset → split into train/val/test with `train_set_split_ratio`.
  - 2 datasets (`train`, `test`) → the first one is split into train/val.
  - 3 datasets (`train`, `val`, `test`) → used as-is.
- **Pretrained weights**: a YOLOv8 **OBB** checkpoint attached to the base
  model version as the file named `pretrained-weights`.
- **Model version `inference_type`**: `OBJECT_DETECTION`. The pipeline deploys to
  `YOLOv8-OBB` / `v1-rotated`; `v1` belongs to `YOLOv8_OBB/training`.

Hyperparameters and augmentations are the same as `YOLOv8_OBB/training`
(full `UltralyticsHyperParameters` + `UltralyticsAugmentationParameters`
surface); see its README. Raise `degrees` to teach the model rotated layouts.

---

## Local validation

`offline/` runs the pipeline's own code (`utils/`) on files shaped exactly like
the future platform export, without any Picsellia call. It is excluded from the
Docker image.

```bash
cd pipelines/YOLOv8_OBB/training_rotated
uv sync

# 1. a fixture as the platform will export it (COCO + YOLO_OBB per split)
uv run python -m offline.generate_fixture synthetic --out /tmp/obb_fixture
#    or from real data: any COCO file with polygons or boxes (e.g. a DOTA or
#    mask_to_obb export), each shape becomes its minimum-area rotated rectangle
uv run python -m offline.generate_fixture from-coco \
    --coco export.json --images images/ --out /tmp/obb_fixture

# 2. labels -> training -> test metrics -> evaluation payloads -> previews
uv run python -m offline.run_local --fixture /tmp/obb_fixture --config offline/run_config.toml
#    add --weights yolov8n-obb.pt to start from a pretrained checkpoint
#    (the default yolov8n-obb.yaml trains from scratch, nothing downloaded)
```

`run_local` fails if:

- a label file written by the pipeline differs from the platform's `YOLO_OBB`
  export of the same annotations;
- a predicted rectangle would be refused by the platform (non-integer
  coordinates, rotation outside `[0, 180)`, negative origin on an unrotated
  box).

It writes in `<fixture>/run/`: the Ultralytics runs, `test_metrics.json`,
`evaluations.json` (the body the pipeline would POST) and `previews/`
(ground truth in green, predictions in red, drawn with the platform's corner
formula).

Reference run (synthetic fixture: 80/20/20 images of 512 px, 505 rectangles,
73% rotated; 30 epochs from scratch on CPU): test mAP50 0.94,
mAP50-95 0.63, 107 predicted rectangles, all valid.

---

### Running on the platform before the studio supports rotation

The platform API stores rotated rectangles since hinokuni v3.106 (prod
2026-12-14, staging since v3.106.0-rc.3), but neither the studio nor the SDK
can create them yet. `offline/upload_fixture.py` uploads a fixture with real
rotations through the API (`bulk-rectangles` with `rotation`), activates
rotation on the version, optionally creates an `OBJECT_DETECTION` model version
with `pretrained-weights`, then checks the platform's COCO export against
`offline/platform_export.py` and prints the run_config blocks. Dry run by
default, `--apply` to create:

```bash
PICSELLIA_STAGING_API_TOKEN=... uv run python -m offline.upload_fixture \
    --fixture /tmp/obb_fixture --organization Picsellia_CI \
    --weights-from <model_version_id> --weights-org test-account --apply
```

### CI test

`tests/YOLOv8_OBB/training_rotated/run_config.toml` points to the fixture
uploaded with `upload_fixture.py` in test-account on staging (the organization
the CI on `main` uses): dataset `ci-YOLOv8_OBB-training_rotated/fixture-v1`
(120 synthetic images, 505 rectangles, 365 rotated) and model version
`ci-yolov8-obb-0` (`OBJECT_DETECTION`, `yolov8n-obb.pt`). A green test is not
enough on its own: `pxl-pipeline test` can pass without training, so check the
experiment holds the `test/...` metrics, `best-model` and rotated evaluations.

---

## Caveats

- **SDK without rotation.** `Experiment.add_evaluation` does not send
  `rotation`, so `utils/evaluation.py` posts to the same endpoint
  (`/api/experiment/<id>/evaluations`) with the extra field. Switch back to
  the SDK once it supports rotation. Until the platform accepts `rotation`,
  uploaded evaluations would be stored unrotated.
- **Platform evaluation metrics are not computed.** The platform's evaluation
  metrics do not use the rotation in the OBB branch, so the pipeline logs the
  Ultralytics OBB metrics instead. The predictions are still visible in the
  Evaluations tab.
- **Clamping.** Corners outside the image are clamped to its border, like the
  platform's `YOLO_OBB` export; a box sticking far out loses its rectangular
  shape and Ultralytics fits the minimum-area rectangle back.
- **Unrotated predictions.** The platform refuses a negative origin on an
  unrotated rectangle, so such predictions are cropped to the image.

---

## File map

```
pipelines/YOLOv8_OBB/training_rotated/
├── pipeline.py              # load_coco_datasets → load_ultralytics_model → train
├── steps.py                 # train step + test-split logging and upload
├── utils/
│   ├── data.py              # platform COCO (rotated rectangles) → YOLO-OBB labels + data.yaml
│   ├── training.py          # YOLO.train arguments from the pipeline parameters
│   ├── evaluation.py        # test metrics, xywhr → rotated rectangle, evaluation payloads/upload
│   ├── callbacks.py         # OBB-safe Picsellia training callbacks
│   └── parameters.py        # TrainingHyperParameters
├── offline/                 # offline validation, not shipped in the image
│   ├── platform_export.py   # copy of the platform OBB export (hinokuni development)
│   ├── generate_fixture.py  # synthetic or from-coco fixtures in the platform format
│   ├── run_local.py         # runs utils/ on a fixture and checks the outputs
│   ├── run_config.toml      # parameters for run_local
│   └── upload_fixture.py    # uploads a fixture with rotated rectangles to Picsellia
├── config.toml, pyproject.toml, uv.lock, Dockerfile
```
