"""Synthetic semantic checks; no real action features or models are evaluated."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

SOURCE = Path(__file__).resolve().parents[1] / "docs/research/whole_change_2026-12-08/action_evidence_audit.py"
spec = importlib.util.spec_from_file_location("independent_action_evidence_audit", SOURCE)
audit = importlib.util.module_from_spec(spec); spec.loader.exec_module(audit)


def test_mean_precedes_nonlinear_outside_class_maximum():
    times = np.array([0., 1., 1.5, 2.])
    states = [0, 1, 1, 0]
    e = np.eye(24)[states]
    p = np.zeros((4, 24)); p[1, 2] = 1.; p[2, 3] = 1.
    runs = [dict(lo=0, hi=1), dict(lo=1, hi=3), dict(lo=3, hi=4)]
    actions = [dict(run_index=1, a_state=0, b_state=1)]
    x, means = audit.reconstruct_observation(times, e, p, runs, actions, 3.)
    assert x.shape == (1, 18)
    assert x[0, 3] == pytest.approx(np.log(2))
    assert x[0, 6:12].tolist() == [-1., -1., 1., -1., -1., -1.]
    assert x[0, 15] == .5  # P middle outside maximum after averaging.
    assert max(p[1].max(), p[2].max()) == 1.
    assert means[1]["seconds"] == 1.


def test_group_moments_are_equal_group_not_equal_action_and_exclude_heldout():
    x = np.array([[0.], [2.], [8.], [999.]])
    groups = np.array(["a", "a", "b", "held"])
    mean, covariance = audit.independent_training_moments(x, groups, ["a", "b"])
    assert mean[0] == 4.5
    assert covariance[0, 0] == pytest.approx(12.75)
    x[-1] = -1e30
    assert np.array_equal(mean, audit.independent_training_moments(x, groups, ["a", "b"])[0])
    with pytest.raises(ValueError, match="Empty group"):
        audit.independent_training_moments(x, groups, ["a", "absent"])


def test_loss_neutral_group_zero_but_its_input_changes_whitening():
    x = np.array([[0.], [2.], [10.]])
    groups = np.array(["decisive", "decisive", "neutral"])
    y = np.array([[1., 0.], [0., 1.], [0., 0.]])
    h = np.column_stack((np.ones(3), x))
    theta = np.zeros((2, 2))
    loss, gradient, support = audit.independent_loss_gradient(theta, h, y, groups, ["decisive", "neutral"])
    assert loss == pytest.approx(np.log(2))
    assert support == {"decisive": 2., "neutral": 0.}
    assert audit.independent_training_moments(x, groups, ["decisive", "neutral"])[0][0] == 5.5
    x[-1] = 1e6
    h2 = np.column_stack((np.ones(3), x))
    loss2, gradient2, _ = audit.independent_loss_gradient(theta, h2, y, groups, ["decisive", "neutral"])
    assert loss == loss2 and np.array_equal(gradient, gradient2)


def test_two_column_analytic_gradient_and_logodds_penalty():
    rng = np.random.default_rng(12)
    h = np.column_stack((np.ones(6), rng.normal(size=(6, 3))))
    theta = rng.normal(size=(4, 2))*.2
    y = np.eye(2)[[0, 1, 0, 1, 1, 0]]; y[2] = 0
    groups = np.array(["a"]*3+["b"]*3)
    _, gradient, _ = audit.independent_loss_gradient(theta, h, y, groups, ["a", "b"])
    numerical = np.zeros_like(theta)
    for index in np.ndindex(theta.shape):
        plus, minus = theta.copy(), theta.copy()
        plus[index] += 1e-6; minus[index] -= 1e-6
        lp = audit.independent_loss_gradient(plus, h, y, groups, ["a", "b"])[0]
        lm = audit.independent_loss_gradient(minus, h, y, groups, ["a", "b"])[0]
        numerical[index] = (lp-lm)/2e-6
    np.testing.assert_allclose(gradient, numerical, rtol=0, atol=1e-9)
    w = np.array([1., -2., .5])
    columns = np.column_stack((-w/2, w/2))
    assert .5*np.sum(columns**2) == .25*np.sum(w**2)


def test_empty_and_neutral_group_losses_remain_null():
    y = np.array([[0., 1.], [0., 0.]])
    logp = {head: np.log(np.array([[.25, .75], [.9, .1]])) for head in audit.HEADS}
    rows = audit.conditional_group_losses(logp, y, np.array(["k:a", "k:n"]), ["k:a", "k:n", "k:empty"])
    by_group = {r["group"]: r for r in rows}
    assert by_group["k:empty"]["actions"] == 0 and by_group["k:empty"]["methods"]["g"]["conditional_ce"] is None
    assert by_group["k:n"]["neutral"] == 1 and by_group["k:n"]["methods"]["g"]["conditional_ce"] is None
    assert by_group["k:a"]["methods"]["g"]["strong_ce"] == pytest.approx(-np.log(.75))
    assert by_group["k:a"]["methods"]["g"]["failure_ce"] is None


def test_positive_guard_rejects_one_group_dominance_without_refitting():
    rows = []
    for index, advantage in enumerate([1., -.1, -.1]):
        methods = {head: dict(conditional_ce=1.+advantage, strong_ce=1.+advantage, failure_ce=None)
                   for head in ("g", "e", "p")}
        methods["ep"] = dict(conditional_ce=1., strong_ce=1., failure_ce=None)
        rows.append(dict(group=f"k:{index}", actions=1, decisive=1, strong=1, failure=0, neutral=0, methods=methods))
    result = audit.source_group_criteria(rows, datasets=("k",))[0]
    assert all(c["primary_pass"] for c in result["controls"].values())
    assert result["supports_fixed_family"] is False
    assert result["controls"]["g"]["positive_group_omissions"][0]["mean_advantage"] == pytest.approx(-.1)
    for row in rows:
        for head in ("g", "e", "p"):
            row["methods"][head]["conditional_ce"] = row["methods"][head]["strong_ce"] = 1.1
    assert audit.source_group_criteria(rows, datasets=("k",))[0]["supports_fixed_family"] is True


def test_whitener_checks_full_spectrum_without_fixing_eigenvector_signs():
    path = SOURCE.with_name("cell_identity_head_r3.py")
    spec = importlib.util.spec_from_file_location("fixed_head_whitener_fixture", path)
    head = importlib.util.module_from_spec(spec); spec.loader.exec_module(head)
    x = np.array([[0., 0.], [1., 2.], [0., 0.], [1., 2.], [100., 200.]])
    groups = np.array(["a", "a", "b", "b", "held"])
    stats = head.group_statistics(x, np.ones(5), groups)
    white = head.prepare_whitener(stats, ["a", "b"])
    result = audit.check_whitener(x, groups, ["a", "b"], white)
    assert result["rank"] == 1 and result["functional_covariance_maxabs_error"] < 1e-12
    white["U"] = -white["U"]
    assert audit.check_whitener(x, groups, ["a", "b"], white)["rank"] == 1
    white["all_eigenvalues"][0] = 2*white["tol"]
    with pytest.raises(ValueError, match="spectrum"):
        audit.check_whitener(x, groups, ["a", "b"], white)


def test_all_reporting_levels_and_exact_criterion_flags_match_toy_producer():
    path = SOURCE.with_name("action_evidence.py")
    spec = importlib.util.spec_from_file_location("fixed_action_summary_fixture", path)
    producer = importlib.util.module_from_spec(spec); spec.loader.exec_module(producer)
    manifest = dict(cases=[], records=[], folds=[])
    labels = np.array([1, 0, 1, -1, 0])
    groups = ["klangio:a", "klangio:b", "idmt:a", "idmt:b", "idmt:empty"]
    bounds = [(0, 2), (2, 3), (3, 4), (4, 5), (5, 5)]
    for i, (group, (lo, hi)) in enumerate(zip(groups, bounds)):
        dataset = group.split(":")[0]
        rid = "record_"+str(i)
        manifest["records"].append(dict(id=rid, population=dataset, case_lo=lo, case_hi=hi))
        manifest["folds"].append(dict(group=group, case_indices=list(range(lo, hi))))
        manifest["cases"].extend(dict(case_id=f"{rid}:{j}", fit_group=group, dataset=dataset, population=dataset) for j in range(lo, hi))
    probs = np.array([[.2, .8], [.7, .3], [.4, .6], [.9, .1], [.8, .2]])
    logp = {head: np.log(probs) for head in audit.HEADS}
    got = audit.flat_summary(manifest, labels, logp)
    expected = producer.summarize(manifest, labels, logp)
    audit.io.compare_subset(expected, got, "complete toy summaries")
    assert len(got["rows"]) == (2+2+5+5)*4
    assert got["primary_all_six"] is False and got["positive_check_all_six"] is False
    expected["comparisons"][0]["primary_lower"] = True
    with pytest.raises(ValueError):
        audit.io.compare_subset(expected, got, "exact boolean criteria")
