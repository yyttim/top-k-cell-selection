from pathlib import Path

import numpy as np
import pytest

from screening.data import field_draw
from screening.logistic import logistic_path
from screening.regression import field_ablation_slopes

FIXTURES = Path(__file__).parent / "fixtures"


def test_notebook_screen():
    with np.load(FIXTURES / "cd3_screen.npz") as cells:
        slopes = field_ablation_slopes(
            cells["train_x"].astype(float),
            cells["train_y"],
            cells["train_field"],
            cells["train_fold"],
        )
        scores = cells["test_x"] @ slopes
        ids, truth = cells["test_ids"], cells["test_y"]
    gold = np.lexsort((ids, -truth))[: (len(ids) + 9) // 10]
    selected = [np.lexsort((ids, -score))[:96] for score in scores.T]
    np.testing.assert_array_equal([np.isin(s, gold).sum() for s in selected], [76, 77, 76, 76, 73])
    assert len(np.intersect1d(selected[0], selected[3])) == 63


def test_one_class_spatial_fold():
    x = np.arange(18, dtype=float).reshape(6, 3)
    for y in (np.zeros(6), np.ones(6)):
        fits = logistic_path(x, y, [1, 0.01])
        for slope, bias in fits:
            np.testing.assert_array_equal(slope, np.zeros(3))
            np.testing.assert_allclose(bias, np.log((y.sum() + 0.5) / (6.5 - y.sum())))


def test_draw_respects_the_field_budget_and_spatial_blocks():
    fields = np.repeat(np.arange(80), 3)
    train = {"field": fields, "block": fields // 4, "fit": fields < 72}
    take, folds = field_draw(train, seed=17, marker_index=0)
    assert np.unique(fields[take]).size == 64
    assert train["fit"][take].all()
    blocks = train["block"][take]
    assert all(np.unique(folds[blocks == b]).size == 1 for b in np.unique(blocks))
    with pytest.raises(ValueError, match="eligible"):
        field_draw(train, seed=17, marker_index=0, fields=73)


def test_feature_bundle_validates_only_the_fitting_encoder(tmp_path):
    import hashlib
    import json
    from zipfile import ZipFile

    from screening.data import INPUTS, open_bundle, read_marker

    for batch in (0, 1):
        rows = {
            "ids": [100 + batch],
            "fluorescence": [0.3],
            "field": [0],
            "block": [0],
            "fit": [True],
            "marker": [0],
        }
        np.savez(tmp_path / f"batch{batch}_rows.npz", **rows)
        np.save(tmp_path / f"encoder1_batch{batch}.npy", [[float(batch)]])
    hashes = {key: hashlib.sha256((tmp_path / key).read_bytes()).hexdigest() for key in INPUTS}
    (tmp_path / "manifest.json").write_text(
        json.dumps({"format": 1, "markers": ["CD3"], "sha256": hashes})
    )
    pack = tmp_path / "features.zip"
    with ZipFile(pack, "w") as z:
        for name in ("manifest.json", *INPUTS):
            z.write(tmp_path / name, name)
    with open_bundle(pack) as (root, markers):
        assert markers == ["CD3"]
        x, cells = read_marker(root, 0, 0)
        np.testing.assert_array_equal(x, [[0.0]])
        np.testing.assert_array_equal(cells["ids"], [100])
