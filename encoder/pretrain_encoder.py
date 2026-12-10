"""Train the CNN–ViT on cocktail-stained cells and fit the RBF and PCA transforms."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.distance import cdist, pdist
from sklearn.preprocessing import StandardScaler

from .vendor.reference_model import OptimizedHybridMultiTaskModel

SEED = 42
EPOCHS = 80


def normalize(images, device):
    return torch.as_tensor(images, device=device, dtype=torch.float32).div_(255).sub_(0.5).div_(0.5)


def reflect(images, flip):
    # Flipping an axis also exchanges its two illumination directions.
    if flip & 1:
        images = images.flip(-1)[:, [1, 0, 2, 3]]
    if flip & 2:
        images = images.flip(-2)[:, [0, 1, 3, 2]]
    return images


def init_model(device):
    torch.manual_seed(SEED)
    return OptimizedHybridMultiTaskModel(num_proteins=6).to(device)


def train_stage(images, targets, training, validation, epochs):
    device = images.device
    ids = torch.as_tensor(np.flatnonzero(training), device=device)
    held = torch.as_tensor(np.flatnonzero(validation), device=device)
    y = targets[training].astype(np.float64)
    mu, sd = y.mean(0), y.std(0)
    labels = torch.as_tensor((targets - mu) / sd, device=device, dtype=torch.float32)
    model = init_model(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003, weight_decay=0.01, fused=True)
    generator = torch.Generator(device=device).manual_seed(SEED + 1081)
    augment = np.random.default_rng(SEED + 1819)
    best_error, best_epoch = np.inf, 0
    for epoch in range(epochs):
        cosine = 0.05 + 0.95 * (1 + np.cos(np.pi * epoch / EPOCHS)) / 2
        optimizer.param_groups[0]["lr"] = 0.0003 * min(1, (epoch + 1) / 4) * cosine
        model.train()
        torch.manual_seed(SEED + epoch * 7651)
        order = torch.randperm(len(ids), device=device, generator=generator)
        for take in order.split(128):
            ix = ids[take]
            pred = model(reflect(images[ix], int(augment.integers(4))))[1]
            loss = torch.nn.functional.mse_loss(pred, labels[ix])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()
        if len(held):
            model.eval()
            with torch.inference_mode():
                pred = torch.cat([model(images[ix])[1] for ix in held.split(256)])
                rmse = (pred - labels[held]).square().mean(0).sqrt()
                error = rmse.square().mean().sqrt().item()
            if error < best_error:
                best_error, best_epoch = error, epoch + 1
        if (epoch + 1) % 20 == 0 or epoch + 1 == epochs:
            print(f"Epoch {epoch + 1}/{epochs}", flush=True)
    return model, best_epoch, mu, sd


@torch.inference_mode()
def embeddings(model, images):
    model.eval()
    return np.concatenate(
        [
            model(x, return_features=True)[2]["shared_features"].cpu().numpy()
            for x in images.split(256)
        ]
    )


def fit_map(training):
    subset = training[np.random.default_rng(442).choice(len(training), 1800, replace=False)]
    standard = StandardScaler().fit(subset)
    basis = standard.transform(subset)
    centers = basis[np.random.default_rng(155).choice(len(basis), 384, replace=False)]
    gamma = 0.8 / np.median(pdist(centers, "sqeuclidean"))

    def radial(x):
        return np.exp(-gamma * cdist(x, centers, "sqeuclidean")).astype(np.float32)

    kernel_scale = StandardScaler().fit(radial(basis))
    design = []
    for part in np.array_split(training, int(np.ceil(len(training) / 384))):
        x = standard.transform(part).clip(-9, 9)
        design.append(np.column_stack((x, kernel_scale.transform(radial(x)))))
    expanded = np.concatenate(design).astype(np.float64)
    center = expanded.mean(0)
    expanded -= center
    values, vectors = np.linalg.eigh(expanded.T @ expanded / len(expanded))
    ev = values[::-1]
    # Both feature widths use the same whitening floor.
    floor = 0.02 * ev[:128].mean()
    projection = vectors[:, ::-1] / np.sqrt(ev + floor)
    return {
        "center": center,
        "projection": projection,
        "kernel_centers": centers,
        "kernel_gamma": gamma,
        "h_mean": standard.mean_,
        "h_scale": standard.scale_,
        "kernel_mean": kernel_scale.mean_,
        "kernel_scale": kernel_scale.scale_,
    }


def fit(data, out, checkpoint):
    with np.load(data) as bank:
        if int(bank["source"]) != 1:
            raise ValueError("Expected cocktail-stained cells from the training preparation")
        images = normalize(bank["images"], "cuda")
        targets, blocks = bank["targets"], bank["block"]
    if len(targets) != 20178 or not np.isfinite(targets).all():
        raise ValueError("Expected the 20,178 labeled cocktail cells")

    out.mkdir(parents=True, exist_ok=True)
    if checkpoint:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        y = targets.astype(np.float64)
        np.testing.assert_allclose(y.mean(0), state["mu"], rtol=0, atol=1e-8)
        np.testing.assert_allclose(y.std(0), state["sd"], rtol=0, atol=1e-8)
        model = init_model(images.device)
        model.load_state_dict(state["state"])
    else:
        held_blocks = np.random.default_rng(83026).permutation(np.unique(blocks))[:8]
        held = np.isin(blocks, held_blocks)
        selected, epoch, _, _ = train_stage(images, targets, ~held, held, EPOCHS)
        del selected
        print(f"Refitting on all {len(images):,} cells for {epoch} epochs", flush=True)
        model, _, mu, sd = train_stage(
            images, targets, np.ones_like(held), np.zeros_like(held), epoch
        )
        torch.save(
            {
                "state": {k: v.cpu() for k, v in model.state_dict().items()},
                "seed": SEED,
                "epoch": epoch,
                "mu": mu.tolist(),
                "sd": sd.tolist(),
            },
            out / "encoder1.pt",
        )

    mapping = fit_map(embeddings(model, images))
    projection = mapping["projection"]
    mapping["projection"] = projection[:, :128]
    maps = out / "feature_maps"
    maps.mkdir(exist_ok=True)
    np.savez_compressed(maps / "encoder1.npz", **mapping)
    np.savez_compressed(
        maps / "encoder1_extension.npz",
        projection=projection[:, 128:],
        base_sha256=hashlib.sha256(mapping["projection"].tobytes()).hexdigest(),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path, help="Path to encoder-training.npz")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--checkpoint", type=Path, help="Fit only the projection for these weights")
    args = cli.parse_args()
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    fit(args.data, args.out, args.checkpoint)
