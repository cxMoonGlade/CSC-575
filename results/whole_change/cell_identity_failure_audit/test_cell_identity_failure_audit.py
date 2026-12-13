"""CPU-only synthetic checks; no optimization or learned predictions."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

PATH = Path(__file__).resolve().parents[1] / "docs/research/whole_change_2026-12-08/cell_identity_failure_audit.py"
SPEC = importlib.util.spec_from_file_location("cell_identity_failure_audit_test", PATH)
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


def numerical_fixture():
    basis = {"rank": 0, "training_groups": ["a", "zero"], "mean": np.array([0.]),
             "U": np.empty((1, 0)), "eigenvalues": np.empty(0)}
    x = np.array([[1.], [7.]])
    target = np.zeros((2, 24)); target[0] = np.r_[.2, np.full(23, .8/23)]
    groups = np.array(["a", "zero"])
    weights, denominators = audit.independent.independent_targets(target, groups, basis["training_groups"])
    theta = np.zeros((1, 24)); theta[0, 0] = .01
    loss, gradient = audit.independent.independent_loss_gradient(x, basis["mean"], basis["U"], basis["eigenvalues"], theta, weights, "numpy")
    report = {"accepted": False, "optimizer_success": True, "failure_kind": "gradient_gate",
        "training_groups": basis["training_groups"], "backend": "torch", "initialization": "zeros",
        "options": audit.independent.OPTIONS, "accept_grad_inf": 1e-6, "candidate_theta": theta.tolist(),
        "gradient": gradient.tolist(), "shape": [1, 24], "group_support_seconds": denominators,
        "positive_support_groups": 1, "zero_support_groups": 1, "objective": loss,
        "optimizer_objective": loss, "grad_inf": float(np.max(np.abs(gradient))),
        "backend_objective_abs_difference": 0., "backend_gradient_max_abs_difference": 1e-15,
        "initial_objective": np.log(24.), "objective_gap_bound": float(.5*np.sum(gradient**2)),
        "parameter_error_l2_bound": float(np.linalg.norm(gradient)), "iterations": 2, "evaluations": 3,
        "message": "synthetic relative objective stop"}
    return x, target, groups, basis, report


def test_independent_numerical_rejection_and_all_class_coverage():
    x, target, groups, basis, report = numerical_fixture()
    result = audit.verify_failure_numbers(x, target, groups, ["a", "zero"], basis, report)
    assert result["independent_gradient_inf"] > .1
    assert result["gradient_max_abs_difference"] == 0.
    assert result["zero_reference_training_groups"] == 1
    assert all(row["positive_training_groups"] == 1 for row in result["training_class_coverage"])
    assert result["gpu_vector_not_saved"] and not result["gpu_recomputation_performed"]


def test_wrong_saved_gradient_or_heldout_membership_is_not_called_numerical_failure():
    x, target, groups, basis, report = numerical_fixture()
    report["gradient"][0][0] += .01
    with pytest.raises(ValueError, match="CPU gradient"):
        audit.verify_failure_numbers(x, target, groups, ["a", "zero"], basis, report)
    x, target, groups, basis, report = numerical_fixture()
    report["training_groups"] = ["a", "heldout"]
    with pytest.raises(ValueError, match="exclusion"):
        audit.verify_failure_numbers(x, target, groups, ["a", "zero"], basis, report)


def test_basis_restoration_uses_saved_group_moments_and_fixed_F_block():
    archive = {"group_names": np.array(["a", "b", "heldout"]), "mean": np.zeros((3, 780)),
               "cov": np.zeros((3, 780, 780)), "T": np.array([1., 3., 7.]), "rows": np.array([1, 2, 3])}
    archive["mean"][0, 0] = -1.; archive["mean"][1, 0] = 1.
    archive["mean"][2] = 100.
    archive["mean"][:, 779] = [-1000., 1000., 9000.]
    basis = audit.restore_exact_basis(archive, ["a", "b"])
    assert basis["rank"] == 1 and basis["feature_dim"] == 768
    np.testing.assert_array_equal(basis["mean"], np.zeros(768))
    np.testing.assert_array_equal(basis["eigenvalues"], [1.])
    assert basis["training_groups"] == ["a", "b"] and basis["training_rows"] == 3


def inventory_fixture(study):
    records = [{"id": "a", "fit_group": "g0"}, {"id": "b", "fit_group": "g1"}]
    for folder in ("fits", "group_moments", "predictions"):
        (study / folder).mkdir(parents=True)
    paths = [study / "group_moments" / (v + ".npz") for v in ("point", "cell")]
    paths += [study / "predictions" / r["id"] / (m + ".csv") for r in records for m in ("joint_model", "raw_projection")]
    for path in paths:
        path.parent.mkdir(exist_ok=True); path.write_bytes(b"synthetic")
    failure = {"status": "failed", "error_type": "NumericalFitError", "error": "gradient_gate",
        "completed_fits": [], "partial_predictions": [], "heldout_metrics_evaluated": False,
        "current": {"fit_id": "group_000/point_F", "heldout_group": "g0", "method": "point_F"},
        "artifacts": {audit.independent.relative(p): audit.independent.digest(p) for p in paths}}
    return records, failure


def test_failure_inventory_requires_only_baselines_and_no_completion(tmp_path):
    records, failure = inventory_fixture(tmp_path)
    assert audit.check_failure_inventory(tmp_path, failure, records) == ["g0", "g1"]
    (tmp_path / "predictions" / "a" / "point_F.npz").write_bytes(b"forbidden learned path")
    with pytest.raises(ValueError, match="Unexpected"):
        audit.check_failure_inventory(tmp_path, failure, records)
    (tmp_path / "predictions" / "a" / "point_F.npz").unlink()
    (tmp_path / "prediction_complete.json").write_text("{}")
    with pytest.raises(ValueError, match="evaluation"):
        audit.check_failure_inventory(tmp_path, failure, records)


def test_failure_auditor_preserves_its_own_failed_attempt(tmp_path):
    output = tmp_path / "audit"
    with pytest.raises(FileNotFoundError):
        audit.audit(tmp_path / "missing", tmp_path / "upstream", output)
    failure = json.loads((output / "run.json").read_text())
    assert failure["status"] == "failed" and failure["phase"] == "binding"
    with pytest.raises(FileExistsError):
        audit.audit(tmp_path / "missing", tmp_path / "upstream", output)
