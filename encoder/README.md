# Image encoder

The screening experiments start from frozen features. To rebuild them from the four illumination views, install [PyTorch with CUDA](https://pytorch.org/get-started/locally/) alongside the main requirements. We tested feature extraction with PyTorch 2.7.0 and CUDA 12.8.

Download [cell-screening-images.zip](https://github.com/yyttim/top-k-cell-selection/releases/download/v1.0.0/cell-screening-images.zip) and [cell-screening-encoder.zip](https://github.com/yyttim/top-k-cell-selection/releases/download/v1.0.0/cell-screening-encoder.zip) into `inputs/`. Run from the repository root.

```sh
python -m zipfile -e inputs/cell-screening-images.zip inputs/images
python -m zipfile -e inputs/cell-screening-encoder.zip inputs/model
python -m encoder.extract_features inputs/images --encoders inputs/model --out reproduced/features
```

Use `reproduced/features` in place of `inputs/cell-screening-features.zip`. The main experiment uses the first 128 components and the feature sweep uses up to 256.

## Pretraining

To train the encoder from scratch, download [encoder-training.npz](https://github.com/yyttim/top-k-cell-selection/releases/download/v1.0.0/encoder-training.npz) into `inputs/`.

We fit the [CNN–ViT](https://github.com/saqibnaziir/Single-Cell-Phenotyping/tree/56a42e77bf6a7c5fcbbf8967dc209e2ee8f3d5df) to six fluorescence contrasts on 20,178 cocktail-stained cells. Spatial validation selected 68 of 80 epochs. After refitting, we combined the 256 shared features with 384 radial basis functions and fitted PCA on the same cells.

```sh
python -m encoder.pretrain_encoder inputs/encoder-training.npz --out reproduced/model
```

To use the new weights and projection, rerun extraction with `--encoders reproduced/model`. If the bootstrap draws change, the within-field permutation and training-threshold controls use the current contrasts to calibrate their intervals. The original joint calibration applies only to matching resamples.

The [original model](vendor/reference_model.py) is distributed under its [MIT license](vendor/LICENSE).
