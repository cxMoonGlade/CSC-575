"""Check the disagreement targets, decision rule and grouped evaluation."""

import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import check_grad

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/standard_chroma"))
from adaptive import SIZES, evidence, fit, objective, select, targets


def test_disagreement_time_is_split_at_changes():
    seconds = np.array([[1, 0, 0], [.1, .4, .2], [0, 0, 0]])
    y = targets(seconds, np.array([0, 1, 2]), np.array([0, 0, 0]))
    np.testing.assert_allclose(y, [[0, 0, 0], [.4, .1, .2], [0, 0, 0]])


def test_advantage_can_exceed_winner_gap():
    network = np.array([[.9, .8, .2], [.3, .4, .1]])
    acoustic = np.array([[.5, .1, .7], [.2, .7, .4]])
    n, a, x = evidence(network, acoustic)
    np.testing.assert_array_equal(n, [0, 1])
    np.testing.assert_array_equal(a, [2, 1])
    np.testing.assert_allclose(x[0], [.1, .2, .7, .2, .1, .25, .5])
    np.testing.assert_allclose(x[1], [.1, .3, 0, 0, .1, .25, .5])
    np.testing.assert_allclose(evidence(network[:, ::-1], acoustic[:, ::-1])[2], x)


def test_gradients_and_candidate_constraint():
    rng = np.random.default_rng(8)
    x, y, w = rng.normal(size=(8, 7)), rng.random((8, 3)), rng.normal(size=21)
    err = check_grad(lambda v: objective(v, x, y)[0], lambda v: objective(v, x, y)[1], w)
    assert err < 1e-4
    n, a = np.array([3, 4]), np.array([5, 4])
    for k in SIZES.values():
        for outcome, expected in ((0, n), (1, a)):
            target = np.tile([0., 0., 2.], (8, 1))
            target[:, outcome] = 1.
            model = fit(np.ones_like(x), target, k)
            np.testing.assert_array_equal(select(n, a, x[:2], model), expected)


def test_original_groups_and_net_time():
    folder = ROOT / "results/standard_chroma/adaptive"
    with (folder / "per_recording.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len({r["id"] for r in rows}) == 418
    assert len({r["fit_group"] for r in rows}) == 145
    for fold in range(5):
        params = json.loads((folder / f"fits/fold_{fold}.json").read_text())
        test = [r for r in rows if int(r["fold"]) == fold]
        assert set(params["heldout_records"]) == {r["id"] for r in test}
        assert set(params["training_groups"]) == {r["fit_group"] for r in rows if int(r["fold"]) != fold}
        assert not set(params["training_groups"]).intersection(r["fit_group"] for r in test)
        for name, k in SIZES.items():
            weights = np.array(params["models"][name]["weights"])
            assert weights.shape == (k+1, 3) and np.isfinite(weights).all()
    for r in rows:
        for method in ("acoustic", *SIZES):
            diff = float(r[method + "_seconds"]) - float(r["neural_seconds"])
            net = float(r[method + "_recovered"]) - float(r[method + "_spoiled"])
            assert abs(diff - net) < 1e-7


def test_strata_and_pooled_time_match_recordings():
    folder = ROOT / "results/standard_chroma/adaptive"

    def read(name):
        with (folder / (name + ".csv")).open() as stream:
            return list(csv.DictReader(stream))

    files, bins = read("per_recording"), read("strata")
    for summary in read("summary"):
        ds, method = summary["dataset"], summary["method"]
        members = [r for r in files if r["dataset"] == ds]
        correct = sum(float(r[method + "_seconds"]) for r in members)
        support = sum(float(r["scoreable_seconds"]) for r in members)
        assert abs(correct / support - float(summary["duration_accuracy"])) < 1e-10
        if method != "adaptive":
            continue
        strata = [r for r in bins if r["dataset"] == ds]
        assert len(strata) == 4
        for field in ("spoiled", "recovered"):
            total = sum(float(r["adaptive_" + field]) for r in members)
            assert abs(total - sum(float(r[field]) for r in strata)) < 1e-7
