# timm — single-label image classification

Any timm classifier fine-tuned on Picsellia **CLASSIFICATION** datasets.

## Model versions (one per backbone)

Deploying creates one model version per backbone under the `timm-classification` model, named after the timm model: `resnet18`, `resnet50`, `resnext50_32x4d`, `convnext_tiny`, `convnext_small`, `convnext_base`, `efficientnet_b0`, `efficientnet_b3`, `tf_efficientnetv2_s`, `mobilenetv3_large_100`, `regnety_040`, `vit_small_patch16_224`, `vit_base_patch16_224`, `swin_tiny_patch4_window7_224`, `deit_small_patch16_224`.

With the default `backbone = "auto"`, an experiment trains the backbone named by its model version. Any other timm model can still be used by setting `backbone` explicitly. To add a backbone to the list, add a `[[model_versions]]` row in [config.toml](config.toml), with its `description` and `tags`.

Fine-tunes any **timm** image classifier (ConvNeXt, EfficientNet, ResNet, Swin, ViT, ... any name of `timm.list_models()`) on Picsellia **CLASSIFICATION** dataset versions, keeps the best epoch, exports a TorchScript model, evaluates on the test split and reports everything to Picsellia.

The pipeline is **single-label**: one class per image. When an image has several different labels, only the first one is used and a warning gives how many images are concerned.

## Requirements

- Dataset versions of type **CLASSIFICATION** for the train, val and test splits. Any other type stops the training at the start with an explicit error.
- A GPU is strongly recommended. Mixed precision (`amp`) only applies on GPU.
- The pretrained weights of timm are downloaded from the Hugging Face Hub when `pretrained_backbone` is true.

## Dataset configurations

| Attached datasets | Aliases | How the splits are made |
|-------------------|---------|-------------------------|
| 1 | `train` | Random split into train / val / test: 80 % / 10 % / 10 % with the default `train_set_split_ratio` |
| 2 | `train` and `test` | `train` is split into train / val; `test` is used as it is |
| 3 | `train`, `val` and `test` | Each dataset is used as it is |

The classes come from the `train` split. Images whose label is not in it are ignored.

## Parameters

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `epochs` | `30` | Passes over the training split |
| `batch_size` | `32` | Images per iteration |
| `image_size` | `224` | Images are resized to `image_size` x `image_size` for training and inference |
| `backbone` | `auto` | Any timm model name. `auto` uses the name of the attached model version (`convnext_tiny` when that name is not a timm model). An unknown name stops the training at the start |
| `pretrained_backbone` | `true` | Start from the timm pretrained weights (ImageNet) |
| `transfer_learning` | `false` | Start from `checkpoint-latest` of the attached model version (same backbone required; the classifier head is re-initialized if the number of classes differs) |
| `drop_rate` | `0.0` | Dropout before the classifier |
| `learning_rate` | `0.0001` | AdamW learning rate |
| `weight_decay` | `0.05` | AdamW weight decay |
| `lr_scheduler` | `cosine` | `cosine` (down to 1 %) or `step` (`lr_scheduler_step_size`, `lr_scheduler_gamma`) |
| `warmup_epochs` | `1` | Linear learning-rate warmup. `0` disables it |
| `label_smoothing` | `0.1` | Label smoothing of the cross-entropy |
| `clip_grad_norm` | `1.0` | Maximum gradient norm, `0` disables it |
| `amp` | `true` | Mixed precision on GPU. Turn it off if the loss becomes NaN |
| `hflip_prob` | `0.5` | Horizontal flip probability (train split only) |
| `random_crop_scale` | `0.5` | Random resized crop keeping at least `1 - scale` of the image area. `0` disables it |
| `color_jitter` | `0.2` | Brightness / contrast / saturation jitter. `0` disables it |
| `keep_best` | `true` | Save the epoch with the best validation accuracy instead of the last |
| `patience` | `0` | Early stopping after this many epochs without improvement, `0` never stops |
| `eval_batch_size` | `32` | Images per batch in validation and test |
| `seed` | `0` | Seeds python, numpy, torch, the splits and the augmentations |
| `export_format` | `torchscript` | The only format supported |

## Outputs

| Artifact | Content |
|----------|---------|
| `checkpoint-latest` | PyTorch weights, `num_classes`, `id2label`, `image_size`, `backbone` |
| `model-latest` | TorchScript model |
| `model-metadata` | Labels, backbone, image size, input and output format |
| `classification-metrics` | Test metrics (JSON, with the confusion matrix) |

**TorchScript model**: input RGB float32 `[B, 3, H, W]` in `[0, 1]` of any size (resizing and normalization are inside); output float32 probabilities `[B, num_classes]` (softmax), column k is label k of `labels`.

**Logs**: `train/loss`, `train/accuracy`, `lr`, `epoch_time_s`, `best_epoch`, `best_accuracy`; `val/loss`, `val/accuracy`, `val/top5_accuracy`, `val/precision`, `val/recall`, `val/f1`; `test/accuracy`, `test/top5_accuracy`, `test/precision`, `test/recall`, `test/f1`, `test/metrics` (table per class), inference times, `export/torchscript_matches_eager`.

Precision, recall and F1 are macro averages over the classes that exist in the ground truth. The evaluations are also sent to Picsellia (one classification per test image, with its confidence) and its own metrics are computed by the platform.
