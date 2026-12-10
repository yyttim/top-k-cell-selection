# Rebuilding the image features

The main experiments use frozen features. To extract them from images, install [PyTorch with CUDA](https://pytorch.org/get-started/locally/) alongside the project requirements. We used PyTorch 2.7.0 with CUDA 12.8.

Download `cell-screening-images.zip` and `cell-screening-encoder.zip` from the [release](https://github.com/yyttim/top-k-cell-selection/releases/tag/v1.0.0) into `inputs/`. Run the following from the repository root.

```sh
python -m zipfile -e inputs/cell-screening-images.zip inputs/images
python -m zipfile -e inputs/cell-screening-encoder.zip inputs/model
python -m encoder.extract_features inputs/images --encoders inputs/model --out reproduced/features
```

Pass `reproduced/features` to `reproduce.py` in place of the feature archive. The main screen uses the first 128 principal components. The feature sweep uses up to 256.

## Pretraining

We trained the CNN–ViT to predict six fluorescence contrasts from 20,178 cocktail-stained cells. Spatial validation selected epoch 68 of 80. After refitting on all cells, we combined the 256-dimensional embedding with 384 radial basis features and fitted PCA.

To retrain the encoder, save [encoder-training.npz](https://github.com/yyttim/top-k-cell-selection/releases/download/v1.0.0/encoder-training.npz) in `inputs/`.

```sh
python -m encoder.pretrain_encoder inputs/encoder-training.npz --out reproduced/model
```

Repeat feature extraction with `--encoders reproduced/model` to use the new weights and projection.

The [original CNN–ViT implementation](https://github.com/saqibnaziir/Single-Cell-Phenotyping/tree/56a42e77bf6a7c5fcbbf8967dc209e2ee8f3d5df) by Saqib Nazir and Ardhendu Behera is included under its [MIT license](vendor/LICENSE).
