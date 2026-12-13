"""Independent synthetic checks of the fixed readout; no study inputs."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import logsumexp


PATH = Path(__file__).resolve().parents[1] / "docs/research/whole_change_2026-12-08/cell_identity_head.py"
SPEC = importlib.util.spec_from_file_location("cell_identity_head_independent", PATH)
head = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(head)


def test_time_energy_and_reference_risk_use_distinct_group_denominators():
    # The unlabelled group must influence the functional penalty, but no CE.
    x = np.array([[-2., 0.], [1., 2.], [3., -1.], [7., 3.], [9., -2.]])
    seconds = np.array([1., 3., 2., 5., 1.])
    groups = np.array(["g1", "g1", "g2", "unlabelled", "unlabelled"])
    targets = np.array([[.25, .5, 0.], [0., 1., .5], [0., .5, .25], [0., 0., 0.], [0., 0., 0.]])
    keys = sorted(set(groups))
    statistics = head.group_statistics(x, seconds, groups)
    whitener = head.prepare_whitener(statistics, keys)
    h = head.transform(x, whitener)
    theta = np.array([[.1, -.4, .2], [.3, .2, -.1], [-.2, .5, .3]])
    logits = h @ theta
    logp = logits - logsumexp(logits, axis=1)[:, None]
    direct_risk = 0.
    direct_energy = 0.
    for group in keys:
        take = groups == group
        total_time = seconds[take].sum()
        support = targets[take].sum()
        direct_energy += np.sum(seconds[take, None] * logits[take] ** 2) / total_time / len(keys)
        if support > 0:
            direct_risk -= np.sum(targets[take] * logp[take]) / support
    weighted = head.prepare_targets(targets, groups, keys)
    objective, _ = head.numpy_objective(theta.ravel(), h, weighted["targets"])
    assert weighted["zero_support_groups"] == 1
    assert weighted["D"] == {"g1": 2.25, "g2": .75, "unlabelled": 0.}
    assert whitener["training_group_seconds"] == {"g1": 4., "g2": 2., "unlabelled": 6.}
    assert direct_energy == pytest.approx(np.sum(theta ** 2), abs=2e-14)
    assert objective == pytest.approx(direct_risk + .5 * direct_energy, abs=2e-14)
    # Using reference mass for whitening would violate the declared penalty.
    reference_energy = sum(np.sum(targets[groups == g].sum(axis=1)[:, None] * logits[groups == g] ** 2)
                           / weighted["D"][g] for g in ("g1", "g2")) / 2
    assert abs(reference_energy - direct_energy) > .05


def test_subdividing_same_feature_cell_preserves_both_weighted_geometries():
    x = np.array([[-2., 1.], [1., -1.], [3., 2.]])
    seconds = np.array([4., 2., 3.])
    targets = np.array([[1., 2., 0.], [0., .5, 1.], [1., 0., 1.]])
    groups = np.array(["a", "a", "b"])
    split_x = np.r_[x[:1], x]
    split_seconds = np.r_[1., 3., seconds[1:]]
    split_targets = np.r_[targets[:1] / 4, targets[:1] * 3 / 4, targets[1:]]
    split_groups = np.array(["a", "a", "a", "b"])
    original = head.group_statistics(x, seconds, groups)
    split = head.group_statistics(split_x, split_seconds, split_groups)
    for group in ("a", "b"):
        for key in ("T", "mean", "cov"):
            np.testing.assert_allclose(original[group][key], split[group][key], atol=1e-15)
    whitener = head.prepare_whitener(original, ["a", "b"])
    theta = np.arange(9, dtype=float) / 10
    first = head.numpy_objective(theta, head.transform(x, whitener),
                                head.prepare_targets(targets, groups, ["a", "b"])["targets"])
    second = head.numpy_objective(theta, head.transform(split_x, whitener),
                                 head.prepare_targets(split_targets, split_groups, ["a", "b"])["targets"])
    np.testing.assert_allclose(first[0], second[0], atol=1e-15)
    np.testing.assert_allclose(first[1], second[1], atol=1e-15)


def test_near_cutoff_zero_column_is_explicit_invariance_limit():
    # Adding an identically zero coordinate changes d in the frozen tolerance.
    # This is a documented boundary of redundancy invariance, not a new rule.
    variance = 2.5 * np.finfo(float).eps
    two = {"g": {"T": 1., "rows": 4, "mean": np.zeros(2), "cov": np.diag([1., variance])}}
    three = {"g": {"T": 1., "rows": 4, "mean": np.zeros(3), "cov": np.diag([1., variance, 0.])}}
    w2 = head.prepare_whitener(two, ["g"])
    w3 = head.prepare_whitener(three, ["g"])
    assert w2["tol"] < variance < w3["tol"]
    assert w2["rank"] == 2 and w3["rank"] == 1
    query = np.array([[0., np.sqrt(variance)], [0., -np.sqrt(variance)]])
    h2 = head.transform(query, w2)
    h3 = head.transform(np.c_[query, np.zeros(2)], w3)
    assert np.linalg.norm(h2[0] - h2[1]) == pytest.approx(2.)
    np.testing.assert_array_equal(h3[0], h3[1])


def test_backend_claim_of_zero_gradient_cannot_bypass_reference_gate(monkeypatch):
    # Exercise the acceptance logic without needing any GPU or model forward.
    def backend(h, targets, name):
        assert name == "torch"
        return lambda theta: (0., np.zeros_like(theta))

    def solver(objective, initial, **kwargs):
        value, gradient = objective(initial)
        assert value == 0. and np.all(gradient == 0.)
        return SimpleNamespace(x=initial, success=True, status=0, fun=value,
                               nit=0, nfev=1, message="synthetic backend convergence")

    monkeypatch.setattr(head, "make_objective", backend)
    monkeypatch.setattr(head, "minimize", solver)
    with pytest.raises(head.NumericalFitError) as caught:
        head.fit_softmax(np.ones((2, 1)), np.array([[1., 0.], [1., 0.]]),
                         ["g", "g"], ["g"], backend="torch")
    report = caught.value.report
    assert report["optimizer_success"] is True
    assert report["accepted"] is False
    assert report["failure_kind"] == "gradient_gate"
    assert report["grad_inf"] == .5
    assert report["backend_gradient_max_abs_difference"] == .5


def test_nonfinite_backend_recheck_is_rejected_even_at_cpu_stationarity(monkeypatch):
    monkeypatch.setattr(head, "make_objective",
                        lambda h, t, b: lambda theta: (float("nan"), np.full_like(theta, np.nan)))
    monkeypatch.setattr(head, "minimize", lambda obj, initial, **kw:
                        SimpleNamespace(x=initial, success=True, status=0, fun=0., nit=0, nfev=1,
                                        message="synthetic stationary candidate"))
    with pytest.raises(head.NumericalFitError) as caught:
        head.fit_softmax(np.ones((2, 1)), np.eye(2), ["g", "g"], ["g"], backend="torch")
    assert caught.value.report["grad_inf"] == 0.
    assert caught.value.report["failure_kind"] == "nonfinite_final_evaluation"
    assert caught.value.report["accepted"] is False
