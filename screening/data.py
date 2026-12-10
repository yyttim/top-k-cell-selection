"""Load frozen features and sample training fields."""

import hashlib
import json
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path
from zipfile import ZipFile

import numpy as np

WIDTHS = (8, 16, 32, 64, 96, 128, 192, 256)
SEEDS = np.random.default_rng(5192026).choice(10_000_000, 40, replace=False) + 100000
INPUTS = [
    "batch1_rows.npz",
    "batch0_rows.npz",
    "encoder1_batch1.npy",
    "encoder1_batch0.npy",
]


@contextmanager
def open_bundle(path):
    with tempfile.TemporaryDirectory() as tmp:
        root = path if path.is_dir() else Path(tmp)
        if not path.is_dir():
            with ZipFile(path) as archive:
                members = ["manifest.json", *INPUTS]
                if "MODEL_LICENSE.txt" in archive.namelist():
                    members.append("MODEL_LICENSE.txt")
                for name in members:
                    with archive.open(name) as src, (root / name).open("wb") as dest:
                        shutil.copyfileobj(src, dest)
        meta = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        if meta["format"] != 1 or set(meta["sha256"]) not in (
            set(INPUTS),
            {*INPUTS, "MODEL_LICENSE.txt"},
        ):
            raise ValueError("Unrecognized screening input bundle")
        for name in meta["sha256"]:
            with (root / name).open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != meta["sha256"][name]:
                    raise ValueError(f"Input checksum failed for {name}")
        yield root, meta["markers"]


def read_marker(root, batch, marker, width=128):
    """Read a marker slide using the feature map fitted on the training preparation."""
    with np.load(root / f"batch{batch}_rows.npz") as rows:
        take = rows["marker"] == marker
        data = {k: rows[k][take] for k in ("ids", "fluorescence", "field", "block", "fit")}
    features = np.load(root / f"encoder1_batch{batch}.npy", mmap_mode="r")
    return features[take, :width].astype(float), data


def field_draw(train, seed, marker_index, fields=64):
    """Keep each spatial block intact when assigning the three folds."""
    rng = np.random.default_rng(seed + marker_index * 551)
    available = np.unique(train["field"][train["fit"]])
    if fields is not None and not 1 <= fields <= len(available):
        raise ValueError(f"Requested {fields} fields, but {len(available)} are eligible")
    sampled = np.isin(train["field"], rng.permutation(available)[:fields]) & train["fit"]
    groups = train["block"][sampled]
    folds = np.full(len(groups), -1)
    for k, part in enumerate(np.array_split(rng.permutation(np.unique(groups)), 3)):
        folds[np.isin(groups, part)] = k
    return sampled, folds
