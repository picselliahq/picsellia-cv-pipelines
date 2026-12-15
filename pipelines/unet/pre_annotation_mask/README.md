# UNet pre-annotation (MASK)

Processing pipeline (`PRE_ANNOTATION`) that pre-annotates a MASK dataset version with a UNet trained by [`unet/training_mask`](../training_mask/README.md).

1. Loads the dataset version (images) and the model version.
2. Rebuilds the UNet from the `checkpoint-latest` file (weights, encoder, `image_size`, labels).
3. Predicts the class map of each image at its original resolution and keeps one binary mask per class (background excluded, masks under `min_mask_pixels` dropped, pixels under `confidence_threshold` set to background).
4. Writes a COCO file (RLE segmentation, `score` = mean class probability) and imports it with the chosen `annotation_mode`.

See [config.toml](config.toml) for the inputs and parameters.

```bash
pxl-pipeline test unet/pre_annotation_mask --run-config-file tests/unet/pre_annotation_mask/run_config.toml
```
