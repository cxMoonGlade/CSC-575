"""CPU-only synthetic checks of the independent completed-fit auditor."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

PATH = Path(__file__).resolve().parents[1] / "docs/research/whole_change_2026-12-08/cell_identity_fit_audit.py"
SPEC = importlib.util.spec_from_file_location("cell_identity_fit_audit_test", PATH)
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


def test_independent_moments_use_time_groups_and_exclude_heldout():
    x = np.array([[0., 1.], [2., 3.], [8., -2.], [9., 4.]])
    seconds = np.array([1., 3., 5., 2.])
    groups = np.array(["a", "a", "b", "heldout"])
    stats = audit.independent_group_moments(x, seconds, groups)
    class Guard(dict):
        def __getitem__(self, key):
            assert key != "heldout"
            return super().__getitem__(key)
    mean, covariance, _, _ = audit.independent_training_geometry(Guard(stats), ["a", "b"], slice(None))
    weights = np.array([1/8, 3/8, 1/2])
    expected_mean = weights @ x[:3]
    expected_covariance = sum(w*np.outer(z-expected_mean, z-expected_mean) for w, z in zip(weights, x[:3]))
    np.testing.assert_allclose(mean, expected_mean)
    np.testing.assert_allclose(covariance, expected_covariance)
    np.testing.assert_allclose(stats["a"]["mean"], [1.5, 2.5])


def test_target_denominators_keep_zero_reference_group_and_mixed_cells():
    targets = np.zeros((4, 24))
    targets[0, :2], targets[1, 2], targets[2, 3] = [.5, .25], 1.25, 4.
    weighted, denominator = audit.independent_targets(targets, ["a", "a", "b", "zero"], ["a", "b", "zero"])
    assert denominator == {"a": 2., "b": 4., "zero": 0.}
    assert weighted[:2].sum() == weighted[2].sum() == 1.
    assert weighted[3].sum() == 0.
    with pytest.raises(ValueError, match="held-out"):
        audit.independent_targets(targets, ["a", "a", "b", "heldout"], ["a", "b", "zero"])


def test_independent_loss_gradient_finite_difference_and_ridge():
    rng = np.random.default_rng(10)
    x = rng.normal(size=(5, 3))
    mean, vectors, values = np.array([.2, -.1, .4]), np.eye(3), np.array([.5, 2., 1.])
    theta = rng.normal(size=(4, 24))*.1
    targets = rng.random((5, 24))
    targets /= targets.sum()
    loss, gradient = audit.independent_loss_gradient(x, mean, vectors, values, theta, targets, "numpy")
    assert np.isfinite(loss)
    for index in ((0, 0), (1, 13), (3, 23)):
        perturb = np.zeros_like(theta)
        perturb[index] = 1e-6
        right = audit.independent_loss_gradient(x, mean, vectors, values, theta+perturb, targets, "numpy")[0]
        left = audit.independent_loss_gradient(x, mean, vectors, values, theta-perturb, targets, "numpy")[0]
        assert gradient[index] == pytest.approx((right-left)/2e-6, abs=1e-9)
    penalty, penalty_gradient = audit.independent_loss_gradient(x, mean, vectors, values, theta, np.zeros_like(targets), "numpy")
    assert penalty == pytest.approx(.5*np.sum(theta**2))
    np.testing.assert_array_equal(penalty_gradient, theta)


def test_whitener_allows_basis_rotation_but_rejects_wrong_rank():
    angle = .31
    vectors = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    spectrum = np.ones(2)
    tol = 2*np.finfo(float).eps
    saved = {"feature_dim": 2, "rank": 2, "mean": np.zeros(2), "U": vectors,
             "eigenvalues": spectrum, "all_eigenvalues": spectrum, "tol": tol}
    result = audit.verify_geometry(saved, np.zeros(2), np.eye(2), spectrum, tol)
    assert result["independent_whitened_covariance_max_abs_error"] < 1e-15
    with pytest.raises(ValueError, match="rank"):
        audit.verify_geometry({**saved, "rank": 1}, np.zeros(2), np.eye(2), spectrum, tol)
    with pytest.raises(ValueError, match="eigen residual"):
        audit.verify_geometry(saved, np.zeros(2), np.diag([1., 2.]), spectrum, tol)


def test_reference_ids_do_not_net_new_matches_against_losses():
    old_pair = {"reference_time": 1., "prediction_time": 1.01, "before": "C:maj", "after": "F:maj"}
    new_pair = {"reference_time": 2., "prediction_time": 2., "before": "F:maj", "after": "G:maj"}
    old = {"change_pairs": [old_pair]}
    new = {"change_pairs": [new_pair]}
    trace = audit.reference_identity_trace(old, new, "change")
    assert trace["original_count"] == 1 and trace["retained_count"] == 0
    assert trace["lost"] == [old_pair] and trace["new"] == [new_pair]
    reassigned = audit.reference_identity_trace(old, {"change_pairs": [{**old_pair, "prediction_time": .97}]}, "change")
    assert not reassigned["lost"] and len(reassigned["reassigned"]) == 1


def test_full_cell_targets_prefix_and_complete_merged_output():
    times = np.array([.2, .9, 1.4])
    reference = [[0., .6, "C:maj"], [.6, 1.1, "F:maj"], [1.3, 2., "C:maj"]]
    target, support = audit.independent_cell_support(times, reference, 2.)
    assert support["prefix_support_seconds"] == pytest.approx(.2)
    assert support["mixed_cells"] == 2
    assert target.sum() == pytest.approx(1.6)
    c, f = audit.LABELS.index("C:maj"), audit.LABELS.index("F:maj")
    assert audit.intervals_from_path(times, [c, c, f], 2.) == [(0., .2, "N"), (.2, 1.4, "C:maj"), (1.4, 2., "F:maj")]
    assert audit.intervals_from_path([], [], 1.) == [(0., 1., "N")]


def make_row(identifier, group, support, correct, nll, *, losses=0):
    metric = {k: 0 for k in audit.TOTAL_KEYS}
    metric.update(scoreable_seconds=support, correct_seconds=correct, stable_switches=1 if support else 0)
    original = {**metric, "stable_switches": 2 if support else 0}
    return {"id": identifier, "evaluation_group": group, "metrics": metric, "original": original,
            "event_support_seconds": support, "event_correct_seconds": correct, "ce_numerator": nll,
            "prefix_seconds": .1, "prefix_support_seconds": 0.,
            "labelled_trace": {"lost": [1]*losses, "new": [], "reassigned": []},
            "timing_trace": {"lost": [], "new": [], "reassigned": []}}


def test_group_ce_full_duration_and_zero_support_are_not_conflated():
    rows = [make_row("a", "short", 1., .5, 1.), make_row("b", "long", 9., 9., 27.),
            make_row("z", "zero", 0., 0., 0.)]
    report = audit.aggregate(rows)
    assert report["group_mean_ce"] == 2.
    assert report["duration_ce"] == 2.8
    assert report["zero_event_support_groups"] == 1 and report["defined_ce_groups"] == 2
    assert report["strong_output_criterion"]
    rows[0]["labelled_trace"]["lost"] = [1]
    assert not audit.aggregate(rows)["strong_output_criterion"]


@pytest.mark.parametrize("bad", ["elapsed_seconds=1\nelapsed_seconds=2\nmax_rss_kib=10\nexit_status=0\n",
                                  "elapsed_seconds=nan\nuser_seconds=0\nsystem_seconds=0\nmax_rss_kib=10\nexit_status=0\n",
                                  "elapsed_seconds=1\nmax_rss_kib=10\nexit_status=0\n"])
def test_process_cost_rejects_duplicate_nonfinite_or_incomplete(bad):
    with pytest.raises(ValueError):
        audit.parse_process(bad)


def test_failed_process_cost_is_retained_not_treated_as_success():
    parsed = audit.parse_process("elapsed_seconds=.2\nuser_seconds=.1\nsystem_seconds=.1\nmax_rss_kib=100\nexit_status=1\n")
    assert parsed["exit_status"] == 1 and parsed["complete_cpu_wall_rss_exit"]


def test_upstream_pass_must_bind_this_study_training_and_sources(tmp_path):
    study, upstream = tmp_path / "study", tmp_path / "observation_audit"
    study.mkdir(); upstream.mkdir()
    training, source = study / "training.npy", tmp_path / "source.py"
    training.write_bytes(b"training bytes"); source.write_text("# fixture\n")
    for name in ("freeze.json", "manifest.json", "target_complete.json"):
        (study / name).write_text("{}")
    frozen = {"sources": {str(source): audit.digest(source)}}
    target = {"artifacts": {str(training): audit.digest(training)}}
    verified = {str(source.resolve()): audit.digest(source), str(training.resolve()): audit.digest(training)}
    audit.save(upstream / "verified_hashes.json", verified)
    run = {"status": "passed", "study_absolute": str(study),
           "study_freeze_sha256": audit.digest(study / "freeze.json"), "manifest_sha256": audit.digest(study / "manifest.json"),
           "target_complete_sha256": audit.digest(study / "target_complete.json"),
           "verified_hashes_sha256": audit.digest(upstream / "verified_hashes.json")}
    audit.save(upstream / "run.json", run)
    assert audit.upstream_pass(audit.Inputs(), upstream, study, frozen, target)["large_feature_payload_rehashed"] is False
    (study / "target_complete.json").write_text('{"changed":true}')
    with pytest.raises(ValueError, match="Hash mismatch"):
        audit.upstream_pass(audit.Inputs(), upstream, study, frozen, target)


def test_audit_refuses_partial_study_and_preserves_failure(tmp_path):
    study, output = tmp_path / "missing_study", tmp_path / "audit"
    with pytest.raises(FileNotFoundError):
        audit.audit(study, tmp_path / "upstream", output, backend="numpy")
    failure = json.loads((output / "run.json").read_text())
    assert failure["status"] == "failed" and failure["phase"] == "completion_and_input_binding"
    with pytest.raises(FileExistsError):
        audit.audit(study, tmp_path / "upstream", output, backend="numpy")


def synthetic_saved_fit(study):
    """Publish a stationary uniform toy head, without invoking any optimizer."""
    (study / "training").mkdir(parents=True)
    (study / "group_moments").mkdir()
    records = [{"id": name, "fit_group": group, "event_count": 1}
               for name, group in (("a", "g0"), ("b", "g1"), ("c", "gz"))]
    ledger = {"records": [{"id": r["id"], "fit_group": r["fit_group"], "lo": i, "hi": i+1}
                          for i, r in enumerate(records)]}
    groups = np.array(["g0", "g1", "gz"])
    x = np.zeros((3, 780)); x[:, 768] = [.4, 0., 2.]
    targets = np.vstack([np.full(24, .5/24), np.full(24, 1/24), np.zeros(24)])
    data = {"targets": targets, "cell_seconds": np.ones(3), "group_ids": groups, "point": x, "cell": x}
    for key, value in data.items():
        np.save(study / "training" / (key + ".npy"), value)
    for view in audit.VIEWS:
        np.savez(study / "group_moments" / (view + ".npz"), group_names=groups,
                 mean=x, cov=np.zeros((3, 780, 780)), T=np.ones(3), rows=np.ones(3, int))
    audit.save(study / "target_complete.json", {"fixture": True})
    directory = study / "fits" / "group_000" / "point_C"
    directory.mkdir(parents=True)
    spectrum = np.r_[np.zeros(11), 1.]
    vectors = np.zeros((12, 1)); vectors[0, 0] = 1.
    mean = np.r_[1., np.zeros(11)]
    theta = np.zeros((2, 24))
    np.savez(directory / "arrays.npz", theta=theta, whitener_mean=mean, whitener_U=vectors,
             whitener_eigenvalues=np.array([1.]), whitener_all_eigenvalues=spectrum)
    loss = np.log(24.)
    report = {"fit_id": "group_000/point_C", "heldout_group": "g0", "method": "point_C",
        "arrays": str(directory / "arrays.npz"), "arrays_sha256": audit.digest(directory / "arrays.npz"),
        "training_groups": ["g1", "gz"], "training_record_ids": ["b", "c"], "heldout_record_ids": ["a"],
        "training_rows": 2, "heldout_rows": 1, "fixed_backend": "torch",
        "training_class_support_seconds": targets[1:].sum(axis=0).tolist(),
        "target_complete_sha256": audit.digest(study / "target_complete.json"),
        "moment_artifact": str(study / "group_moments" / "point.npz"),
        "moment_artifact_sha256": audit.digest(study / "group_moments" / "point.npz"),
        "whitener_metadata": {"feature_dim": 12, "rank": 1, "tol": 12*np.finfo(float).eps,
            "training_groups": ["g1", "gz"], "training_rows": 2, "training_group_seconds": {"g1": 1., "gz": 1.}},
        "fit_report": {"training_groups": ["g1", "gz"], "group_support_seconds": {"g1": float(targets[1].sum()), "gz": 0.},
            "positive_support_groups": 1, "zero_support_groups": 1, "shape": [2, 24], "candidate_theta": theta.tolist(),
            "options": audit.OPTIONS, "initialization": "zeros", "backend": "torch", "accepted": True,
            "optimizer_success": True, "accept_grad_inf": 1e-6, "gradient": theta.tolist(), "grad_inf": 0.,
            "objective": loss, "optimizer_objective": loss, "initial_objective": loss,
            "backend_objective_abs_difference": 0., "backend_gradient_max_abs_difference": 0.,
            "parameter_error_l2_bound": 0., "objective_gap_bound": 0., "fit_seconds": .01}}
    audit.save(directory / "fit.json", report)
    item = {"heldout_group": "g0", "method": "point_C", "fit_id": "group_000/point_C",
            "report": str(directory / "fit.json"), "report_sha256": audit.digest(directory / "fit.json")}
    inputs = audit.Inputs(); inputs.track(study / "target_complete.json")
    return inputs, {"records": records}, ledger, {"fits": [item]}, report


def test_saved_fit_reconstruction_includes_unlabelled_time_and_exact_exclusion(tmp_path):
    inputs, manifest, ledger, prediction, _ = synthetic_saved_fit(tmp_path)
    _, checks, moments, models, phases = audit.audit_fits(inputs, tmp_path, manifest, ledger, prediction, "numpy")
    assert len(checks) == 1 and len(moments) == 6
    assert checks[0]["zero_support_groups"] == 1 and checks[0]["rank"] == 1
    assert checks[0]["independent_gradient_inf"] < 1e-12
    assert ("g0", "point_C") in models and phases["independent_final_loss_gradient_seconds"] >= 0


def test_saved_fit_reconstruction_rejects_heldout_membership(tmp_path):
    inputs, manifest, ledger, prediction, report = synthetic_saved_fit(tmp_path)
    report["training_groups"] = ["g0", "gz"]
    path = Path(prediction["fits"][0]["report"])
    path.write_text(json.dumps(report))
    prediction["fits"][0]["report_sha256"] = audit.digest(path)
    with pytest.raises(ValueError, match="held-out group excluded"):
        audit.audit_fits(inputs, tmp_path, manifest, ledger, prediction, "numpy")
