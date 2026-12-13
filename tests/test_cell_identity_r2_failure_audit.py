"""Synthetic numerical/inventory checks, with no optimizer or prediction reads."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "docs/research/whole_change_2026-12-08/cell_identity_r2_failure_audit.py"
SPEC = importlib.util.spec_from_file_location("cell_identity_r2_failure_audit_test", PATH)
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


def numerical_fixture():
    x = np.array([[1.], [-2.]])
    target = np.vstack((np.full(24, 1/24), np.zeros(24)))
    groups = np.array(["a", "zero"])
    training = ["a", "zero"]
    basis = {"rank": 0, "training_groups": training, "mean": np.zeros(1), "U": np.empty((1, 0)), "eigenvalues": np.empty(0)}
    theta = np.zeros((1, 24))
    weights, support = audit.core.independent_targets(target, groups, training)
    loss, gradient = audit.core.independent_loss_gradient(x, basis["mean"], basis["U"], basis["eigenvalues"], theta, weights, "numpy")
    report = {"accepted": False, "optimizer_success": False, "optimizer_status": 2,
        "failure_kind": "optimizer_failure", "message": "ABNORMAL: synthetic", "training_groups": training,
        "backend": "torch", "initialization": "zeros", "options": audit.core.OPTIONS, "accept_grad_inf": 1e-6,
        "candidate_theta": theta.tolist(), "gradient": gradient.tolist(), "shape": [1, 24],
        "group_support_seconds": support, "positive_support_groups": 1, "zero_support_groups": 1,
        "objective": loss, "optimizer_objective": loss, "grad_inf": float(np.max(np.abs(gradient))),
        "initial_objective": np.log(24), "parameter_error_l2_bound": float(np.linalg.norm(gradient)),
        "objective_gap_bound": float(.5*np.sum(gradient**2)), "backend_objective_abs_difference": 0.,
        "backend_gradient_max_abs_difference": 0., "iterations": 49, "evaluations": 98}
    return x, target, groups, training, basis, report


def test_small_gradient_does_not_turn_optimizer_failure_into_acceptance():
    args = numerical_fixture()
    result = audit.diagnose_candidate(*args)
    assert result["gradient_condition_passes"]
    assert not result["optimizer_success_condition_passes"] and not result["combined_acceptance_passes"]
    assert result["gradient_max_abs_difference"] == 0.
    assert all(row["training_support_seconds"] > 0 for row in result["training_class_coverage"])
    assert result["original_gpu_vector_not_saved"] and not result["gpu_recomputation_performed"]


@pytest.mark.parametrize("change", ["success_flag", "gradient", "lost_group"])
def test_bad_failure_claim_gradient_or_training_group_is_rejected(change):
    x, target, groups, training, basis, report = numerical_fixture()
    if change == "success_flag": report["optimizer_success"] = True
    elif change == "gradient": report["gradient"][0][0] += .001
    else: report["training_groups"] = ["a"]
    with pytest.raises(ValueError):
        audit.diagnose_candidate(x, target, groups, training, basis, report)


def inventory_fixture(study):
    records = [{"id": "a", "fit_group": "g0"}, {"id": "b", "fit_group": "g1"}]
    (study / "fits").mkdir(parents=True)
    (study / "group_moments").mkdir()
    completed, predicted, paths = [], [], []
    paths.extend(study / "group_moments" / (v + ".npz") for v in audit.core.VIEWS)
    paths.extend(study / "predictions" / r["id"] / (m + ".csv") for r in records for m in audit.core.BASELINES)
    sequence = [(g, m) for g in ("g0", "g1") for m in audit.core.METHODS][:8]
    for group, method in sequence:
        fid = f"group_{int(group[-1]):03d}/{method}"
        report = study / "fits" / fid / "fit.json"
        completed.append({"heldout_group": group, "method": method, "fit_id": fid, "report": str(report)})
        paths.extend((report, report.parent / "arrays.npz"))
        identifier = "a" if group == "g0" else "b"
        folder = study / "predictions" / identifier
        predicted.append({"id": identifier, "method": method, "heldout_group": group, "fit_id": fid,
                          "fit_report": str(report), "archive": str(folder / (method + ".npz")),
                          "intervals": str(folder / (method + ".csv"))})
        paths.extend((folder / (method + ".npz"), folder / (method + ".csv")))
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(b"opaque: do not decode")
    failure = {"status": "failed", "error_type": "NumericalFitError", "error": "optimizer_failure",
        "heldout_metrics_evaluated": False, "current": {"fit_id": "group_001/point_FC", "heldout_group": "g1", "method": "point_FC"},
        "completed_fits": completed, "partial_predictions": predicted,
        "artifacts": {str(p): audit.core.digest(p) for p in paths}}
    return records, failure


def test_exact_partial_inventory_is_verified_without_decoding_any_prediction(tmp_path, monkeypatch):
    records, failure = inventory_fixture(tmp_path)
    monkeypatch.setattr(np, "load", lambda *a, **k: pytest.fail("prediction content decoded"))
    groups, accepted = audit.check_partial_inventory(tmp_path, failure, records)
    assert groups == ["g0", "g1"] and len(accepted) == 8


@pytest.mark.parametrize("change", ["missing_fit", "missing_prediction", "extra_file", "partial_evaluation", "evaluated_flag"])
def test_partial_inventory_or_evaluation_mutations_are_rejected(tmp_path, change):
    records, failure = inventory_fixture(tmp_path)
    if change == "missing_fit": failure["completed_fits"].pop()
    elif change == "missing_prediction": failure["partial_predictions"].pop()
    elif change == "extra_file": (tmp_path / "predictions" / "unexpected.npz").write_bytes(b"extra")
    elif change == "partial_evaluation": (tmp_path / "evaluation").mkdir()
    else: failure["heldout_metrics_evaluated"] = True
    with pytest.raises(ValueError):
        audit.check_partial_inventory(tmp_path, failure, records)


def test_basis_is_restored_from_fixed_combined_source_not_other_columns():
    means = np.zeros((3, 780)); means[0, 779] = -2.; means[1, 779] = 2.; means[2] = 100.
    moment = {"group_names": np.array(["a", "b", "heldout"]), "mean": means,
              "cov": np.zeros((3, 780, 780)), "T": np.ones(3), "rows": np.ones(3, int)}
    combined = audit.restore_basis(moment, ["a", "b"], slice(0, 780))
    local = audit.restore_basis(moment, ["a", "b"], slice(0, 768))
    assert combined["rank"] == 1 and local["rank"] == 0
    np.testing.assert_array_equal(combined["eigenvalues"], [4.])


def test_failed_audit_attempt_is_preserved(tmp_path):
    output = tmp_path / "audit"
    with pytest.raises(FileNotFoundError):
        audit.audit(tmp_path / "missing", tmp_path / "observation", output)
    run = json.loads((output / "run.json").read_text())
    assert run["status"] == "failed" and run["phase"] == "binding"
    with pytest.raises(FileExistsError):
        audit.audit(tmp_path / "missing", tmp_path / "observation", output)
