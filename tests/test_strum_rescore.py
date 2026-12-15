"""Checks for the shared strum classifier and held-out comparison."""

import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import check_grad

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/standard_chroma"))
from rescore import FEATURES, candidate_features, mean_chroma, objective


def test_frame_overlap_at_strum_boundaries():
    x = np.eye(3, 12)
    means = mean_chroma(np.array([0, 1, 3, 4]), x, [.5, 2, 3.5])
    np.testing.assert_allclose(means, [(x[0]+2*x[1])/3, (2*x[1]+x[2])/3, x[2]])


def test_no_strums_or_neighbors():
    for n in (0, 1):
        means = mean_chroma(np.array([0, 1]), np.ones((1, 12)), [.1][:n])
        x = candidate_features(np.zeros((n, 24)), means, np.empty(0))
        assert x.shape == (n, 24, len(FEATURES)) and np.isfinite(x).all()
        assert np.all(x[:, :, 6:] == 0)


def test_features_for_major_and_minor():
    network = np.zeros((2, 24))
    network[:, 0] = [.25, .75]
    x = candidate_features(network, np.tile(np.arange(12), (2, 1)), np.array([.25]))
    np.testing.assert_array_equal(x[0, 0, 2:6], [0, 4, 7, 3])
    np.testing.assert_array_equal(x[0, 12, 2:6], [0, 3, 7, 4])
    np.testing.assert_array_equal(x[0, 0, 6:], [0, .75, 0, .5625])
    np.testing.assert_array_equal(x[1, 0, 6:], [.25, 0, .1875, 0])


def test_transposition_shifts_scores_by_the_same_interval():
    rng = np.random.default_rng(1)
    network, h = rng.random((5, 24)), rng.random((5, 12))
    shift = np.roll(np.arange(24).reshape(2, 12), 7, axis=1).ravel()
    rank = rng.random(4)
    features = candidate_features(network, h, rank)
    new = candidate_features(network[:, shift], np.roll(h, 7, axis=1), rank)
    np.testing.assert_allclose(new, features[:, shift])


def test_gradient_and_zero_time():
    rng = np.random.default_rng(2)
    x, y = rng.normal(size=(5, 24, 10)), rng.random((5, 24))
    w = rng.normal(size=10)
    y[-1] = 0
    loss, grad = objective(w, x, y)
    a, b = objective(w, x[:-1], y[:-1])
    np.testing.assert_allclose([loss, *grad], [a, *b])
    err = check_grad(lambda v: objective(v, x, y)[0], lambda v: objective(v, x, y)[1], w)
    assert err < 1e-4


def test_group_folds_and_paired_scores():
    folder = ROOT / "results/standard_chroma/rescore"
    with (folder / "per_recording.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len({r["id"] for r in rows}) == 418
    assert len({r["fit_group"] for r in rows}) == 145
    for i in range(5):
        fit = json.loads((folder / f"fits/fold_{i}.json").read_text())
        assert set(fit["training_groups"]) == {r["fit_group"] for r in rows if int(r["fold"]) != i}
        assert set(fit["heldout_records"]) == {r["id"] for r in rows if int(r["fold"]) == i}
        assert not set(fit["training_groups"]).intersection(
            r["fit_group"] for r in rows if int(r["fold"]) == i)
    for r in rows:
        net = float(r["fixed_vs_stage2"]) - float(r["spoiled_vs_stage2"])
        assert abs(net - (float(r["rescore_seconds"]) - float(r["stage2_seconds"]))) < 1e-7
        assert float(r["recovered_both_wrong"]) <= float(r["fixed_vs_stage2"]) + 1e-7
