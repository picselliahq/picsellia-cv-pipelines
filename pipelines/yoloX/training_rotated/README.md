# YOLOX-OBB — training on rotated rectangles

Trains a YOLOX detector with an angle branch and the KLD loss, after
[YOLOX-OBB](https://github.com/buzhidaoshenme/YOLOX-OBB), on the rotated
rectangles of an `OBJECT_DETECTION` dataset version, and uploads its test
predictions as rotated rectangles.

> **Status — not released.** The platform API stores rectangle rotations since
> hinokuni v3.106 (prod 2026-12-14), but the studio cannot draw them yet
> (hinokuni#10166, draft) and the Python SDK cannot send them (6.37.0). The
> pipeline reads the platform's COCO export and posts evaluations through the
> API, so it works today on datasets created through the API
> (`offline/upload_fixture.py`).

---

## Input format

The pipeline uses the platform's **COCO** export (the engine's
`load_coco_datasets`):

| Rectangle | `segmentation` | `bbox` |
|---|---|---|
| rotated | `[[x1, y1, …, x4, y4]]`: the 4 corners, clockwise, first edge along `w` | axis-aligned envelope |
| unrotated | `[]` | `[x, y, w, h]` |

A platform rectangle is `x, y, w, h` (integers, top-left of the *unrotated*
box) and `rotation` in degrees in `[0, 180)`, clockwise on screen around the
centre. Polygons and masks of the same dataset are skipped.

The model uses `(cx, cy, w, h, angle)` with the angle in `[-90, 90)`, same
direction (OpenCV's `RotatedRect` convention); `obb/geometry.py` converts both
ways.

---

## What the pipeline does

1. **Load** the train/val/test COCO exports and turn every rectangle into a
   model box (counts of rotated / axis-aligned / skipped shapes are printed;
   fails if the training split has no rectangle, warns if none is rotated).
2. **Build** the model (`yolox-nano` … `yolox-x`) and load `pretrained-weights`
   (a YOLOX COCO checkpoint: the angle branch and, if the classes differ, the
   class branch start from scratch), or `best_ckpt.pth` with
   `transfer_learning = true`.
3. **Train** (`obb/trainer.py`): YOLOX's recipe — SGD nesterov with 3 parameter
   groups, `yoloxwarmcos`, EMA, AMP on CUDA, mosaic off for the last epochs —
   in a loop that also runs on CPU/MPS. Validation every `eval_interval`
   epochs with rotated-IoU mAP; the best `val/mAP50-95` checkpoint is kept.
   Logged: `train/total_loss`, `train/kld_loss`, `train/conf_loss`,
   `train/cls_loss`, `train/lr`, `val/mAP50`, `val/mAP50-95`.
4. **Save** `best_ckpt.pth`, `last-epoch-ckpt` and `model-latest` (ONNX).
5. **Evaluate** the best checkpoint on the test split (or val): `test/precision`,
   `test/recall`, `test/mAP50`, `test/mAP50-95` and a per-class table
   `test/metrics`, all with rotated IoU (`obb/metrics.py`), then upload the
   predictions with a score ≥ `prediction_confidence` as rotated evaluations.

### Port from YOLOX-OBB

YOLOX-OBB is a 2021 fork of YOLOX 0.1. Only its oriented parts are ported, onto
the YOLOX vendored here (same copy as `yoloX/training`, unchanged):

| YOLOX-OBB | here |
|---|---|
| `yolo_head_obb_kld.py`: angle conv per level, `(sigmoid - 0.5) * 180` | `obb/head.py` (subclass of the vendored `YOLOXHead`) |
| `KLD_loss.py` | `obb/kld.py`, vectorized; `KL(pred ‖ target)` everywhere (YOLOX-OBB swaps the arguments in the regression loss) |
| SimOTA with KLD as IoU cost | same, on the vendored SimOTA (centre-radius candidates) |
| VOC-like XML + `DOTA2VOC_obb.py` | `obb/data.py` reads the platform COCO export |
| mosaic moving the axis-aligned envelope (so `degrees = 0`) | mosaic + affine on the 4 corners: rotation augmentation is exact |
| polygon NMS (SWIG `polyiou`), apex | OpenCV `NMSBoxesRotated`, `torch.amp` |
| DOTA devkit evaluation, offline | rotated-IoU mAP during training and on test |

Differences: the angle bias starts at 0 (unrotated boxes) instead of the class
prior (about -88°); no L1 loss.

---

## Parameters

Hyperparameters: `architecture` (`yolox-s`), `epochs` (100), `batch_size` (8),
`image_size` (640), `learning_rate` (per image, `0.01/64`), `warmup_epochs` (5),
`no_aug_epochs` (15; both capped at a quarter of the run), `eval_interval` (5),
`device` (`auto`: cuda, then mps, then cpu), `workers` (4), `amp`, `ema`,
`seed`, `nms_threshold` (0.45), `prediction_confidence` (0.25),
`transfer_learning`.

Augmentations: `mosaic_prob` (1.0), `degrees` (10), `translate` (0.1),
`scale_min`/`scale_max` (0.5/1.5), `flip_lr` (0.5), `flip_ud` (0.5),
`hsv_prob` (1.0). Aerial images usually want `degrees = 90` and `flip_ud = 0.5`.

Export: `enable_dynamic_axis`. The ONNX output is `(batch, anchors, 6 + nc)`:
raw `tx, ty, tw, th` (decode with the grids of strides 8/16/32, as YOLOX), the
angle in degrees, then objectness and class scores.

---

## Offline validation

`offline/` is not part of the Docker image.

```bash
uv sync
uv run python -m offline.generate_fixture synthetic --out /tmp/obb_fixture
uv run python -m offline.run_local --fixture /tmp/obb_fixture --config offline/run_config.toml
```

- `platform_export.py`: the platform's rectangle geometry and exports (copied
  from hinokuni #9498/#9864/#9506/#10013–#10016, as in
  `YOLOv8_OBB/training_rotated`).
- `generate_fixture.py`: synthetic images with rotated rectangles (or a COCO
  file of polygons turned into minimum-area rectangles), written as the
  platform exports them.
- `run_local.py`: reads the COCO export like the pipeline and checks every box
  against the stored rectangle, trains, evaluates the test split, checks the
  evaluation payloads against the platform's rules and draws previews.
- `upload_fixture.py`: uploads a fixture to an organization with real rotations
  (dry run by default, `--apply` to create).

Reference run (synthetic fixture: 120 images, 505 rectangles, 72 % rotated;
`yolox-nano` from scratch, 40 epochs on an Apple M-series GPU): see the PR.

## CI test

`tests/yoloX/training_rotated/run_config.toml` uses the fixture uploaded in
test-account on staging (dataset `ci-YOLOv8_OBB-training_rotated/fixture-v1`,
shared with `YOLOv8_OBB/training_rotated`) and the `yoloX/training` CI model
version (`yolox_x.pth`, hence `architecture = "yolox-x"`). A green test is not
enough on its own: check the experiment for the `test/...` metrics, the
artifacts and the rotated evaluations.

---

## Files

```
training_rotated/
├── pipeline.py          # load COCO datasets → build model → train → evaluate
├── steps.py             # train and evaluate steps
├── obb/
│   ├── geometry.py      # model boxes ↔ platform rectangles ↔ COCO corners
│   ├── kld.py           # KLD loss
│   ├── head.py          # YOLOX head with an angle branch
│   ├── model.py         # architectures, checkpoint loading
│   ├── data.py          # COCO reading, mosaic/affine/flip/HSV on corners
│   ├── predict.py       # decoding, rotated NMS
│   ├── metrics.py       # rotated-IoU precision/recall/mAP
│   └── trainer.py       # training loop
├── utils/
│   ├── parameters.py    # hyperparameters, augmentations, export parameters
│   ├── training.py      # glue shared with offline/run_local.py
│   ├── evaluation.py    # rotated evaluations upload
│   └── export.py        # ONNX export
├── offline/             # fixture generation, upload, offline run
└── YOLOX/               # vendored YOLOX (copy of yoloX/training/YOLOX)
```
