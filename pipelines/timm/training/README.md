# timm — single-label image classification

Any timm classifier fine-tuned on Picsellia **CLASSIFICATION** datasets. Parameters, dataset configurations and outputs are documented in the `description` of [config.toml](config.toml).

## Model versions (one per backbone)

Deploying creates one model version per backbone under the `timm-classification` model, named after the timm model: `resnet18`, `resnet50`, `resnext50_32x4d`, `convnext_tiny`, `convnext_small`, `convnext_base`, `efficientnet_b0`, `efficientnet_b3`, `tf_efficientnetv2_s`, `mobilenetv3_large_100`, `regnety_040`, `vit_small_patch16_224`, `vit_base_patch16_224`, `swin_tiny_patch4_window7_224`, `deit_small_patch16_224`.

With the default `backbone = "auto"`, an experiment trains the backbone named by its model version. Any other timm model can still be used by setting `backbone` explicitly. To add a backbone to the list, add a `[[model_versions]]` row in [config.toml](config.toml).
