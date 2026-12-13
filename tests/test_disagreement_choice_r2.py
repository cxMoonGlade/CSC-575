"""Synthetic numerical recovery and isolated-pipeline checks; no real R2 fitting."""
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "docs/research/whole_change_2026-12-08"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


r = load(HERE / "disagreement_choice_r2.py", "disagreement_r2_tests")


def test_private_base_does_not_mutate_original_module_or_disk():
    ordinary = load(HERE / "disagreement_choice.py", "ordinary_disagreement")
    solver, options, protocol = ordinary.fit_model, ordinary.OPTIONS.copy(), ordinary.PROTOCOL
    before = (HERE / "disagreement_choice.py").read_bytes()
    saved_path = sys.path.copy()
    second = r.load_base()
    assert second is not ordinary and second is not r.BASE
    assert sys.path == saved_path
    assert ordinary.fit_model is solver and ordinary.OPTIONS == options and ordinary.PROTOCOL == protocol
    assert ordinary.OPTIONS["ftol"] == 1e-12
    assert r.BASE.OPTIONS == r.SOLVER and r.BASE.fit_model is r.fit_model
    assert (HERE / "disagreement_choice.py").read_bytes() == before


def test_stationary_initialization_has_zero_cycles_and_preserves_exact_tie():
    margins = np.zeros((2, 2)); weights = np.ones((2, 2))
    for model in r.BASE.LEARNERS:
        fit = r.fit_model(margins, weights, model)
        assert fit["accepted"] and fit["optimizer_success"]
        assert fit["coefficients"] == [0., 0., 0.]
        assert fit["cycles"] == fit["cycles_attempted"] == fit["root_calls"] == 0
        assert fit["full_objective_gradient_evaluations"] == 1
        assert fit["cycle_history"][0]["phase"] == "initial"
    e, p = np.zeros((1, 24)), np.zeros((1, 24))
    e[0, 5] = p[0, 2] = 1.
    assert r.BASE.choose(e, p, [0., 0., 0.])["path"].tolist() == [5]


@pytest.mark.parametrize("model", r.BASE.LEARNERS)
def test_coordinate_solution_agrees_with_same_synthetic_objective(model):
    ordinary = r.load_base()
    x = np.array([.1, .2, .3, .4, .6, .8, .9])
    margins = np.column_stack([1 - x, x])
    weights = np.column_stack([1 - x, x])
    fit, reference = r.fit_model(margins, weights, model), ordinary.fit_model(margins, weights, model)
    assert fit["accepted"] and reference["accepted"]
    assert fit["projected_gradient_unit_step_inf"] <= 1e-8
    assert fit["objective"] == pytest.approx(reference["objective"], abs=1e-10)
    values = [v["objective"] for v in fit["cycle_history"]]
    assert all(b <= a + 1e-12 for a, b in zip(values, values[1:]))
    assert fit["cycles_attempted"] == fit["cycles"]
    assert fit["full_objective_gradient_evaluations"] == fit["cycles"] + 1
    expected_intercept = float(np.log(weights[:, 1].sum()) - np.log(weights[:, 0].sum()))
    assert fit["initial_active_parameters"] == [expected_intercept, *([0.] * len(r.BASE.ACTIVE[model]))]


def test_boundary_weights_and_negative_intercept_are_preserved():
    margins = np.ones((3, 2)); weights = np.array([[.8, .2], [.8, .2], [.8, .2]])
    fit = r.fit_model(margins, weights, "both")
    assert fit["accepted"] and fit["cycles"] == 0
    assert fit["coefficients"][0] == pytest.approx(np.log(.25), abs=1e-14)
    assert fit["coefficients"][1:] == [0., 0.]


def test_no_supervision_and_one_sided_targets_never_call_root(monkeypatch):
    def forbidden(*a, **k):
        raise AssertionError("No root is permitted")
    monkeypatch.setattr(r, "brentq", forbidden)
    for weights, kind in ((np.zeros((2, 2)), "uninformative_candidate_targets"),
                          (np.array([[1., 0.], [2., 0.]]), "one_sided_candidate_targets")):
        fit = r.fit_model(np.ones((2, 2)), weights, "both")
        assert not fit["accepted"] and not fit["optimizer_called"] and fit["failure_kind"] == kind


def test_root_failure_records_partial_cycle_without_fallback(monkeypatch):
    def failed(*a, **k):
        raise RuntimeError("synthetic root failure")
    monkeypatch.setattr(r, "brentq", failed)
    x = np.array([.1, .3, .7, .9])
    fit = r.fit_model(np.column_stack([1-x, x]), np.column_stack([1-x, x]), "both")
    assert not fit["accepted"] and not fit["optimizer_success"]
    assert fit["cycles"] == 0 and fit["cycles_attempted"] == 1
    assert fit["root_calls"] == 1 and fit["root_bracket_attempts"] == 1
    assert fit["cycle_history"][-1]["phase"] == "failed_partial_cycle"
    assert not fit["cycle_history"][-1]["completed_cycle"]
    assert "synthetic root failure" in fit["message"]


def test_cycle_limit_does_not_accept_merely_looser_gate(monkeypatch):
    monkeypatch.setitem(r.SOLVER, "max_cycles", 0)
    margins = np.array([[0., 1.]])
    weights = np.array([[1., 1.0000001]])
    # Construct a synthetic authoritative full-gradient check between the solver
    # target and the unchanged outer acceptance. No actual fit is reconfigured.
    original = r.BASE.objective
    def moderate(*args):
        value, gradient = original(*args)
        gradient[:] = 5e-7
        return value, gradient
    monkeypatch.setattr(r.BASE, "objective", moderate)
    fit = r.fit_model(margins, weights, "P_margin")
    assert fit["projected_gradient_unit_step_inf"] < r.BASE.KKT_TOL
    assert not fit["optimizer_success"] and not fit["accepted"]
    assert "cycle limit" in fit["message"]


def prepare_synthetic_recovery(tmp_path):
    base_tests = load(ROOT / "tests/test_disagreement_choice.py", "r2_synthetic_base_tests")
    r1, manifest, put = base_tests.prepared_synthetic_study(tmp_path)
    failure_file = r1 / "fits" / "synthetic_failed_fit.json"
    put(failure_file, {"accepted": False})
    put(r1 / "fit_failure.json", {"fit": str(failure_file), "report": {"accepted": False}})
    audit = tmp_path / "failure_audit"
    ledger = {str(p): r.inherited.digest(p) for p in (r1 / "freeze.json", r1 / "fit_failure.json", failure_file)}
    put(audit / "inputs.json", ledger)
    put(audit / "run.json", {"status": "failure_confirmed", "partial_outputs_scored": 0,
        "evaluation_absent": True, "prediction_completion_absent": True, "failed_fit": str(failure_file),
        "freeze_sha256": r.inherited.digest(r1 / "freeze.json")})
    r2 = tmp_path / "r2"
    previous = Path(manifest["previous_study"])
    r.prepare(r2, previous, audit, production=False)
    return r2, r1, put


def test_end_to_end_24_fit_barrier_and_r2_freeze_rejects_r1(tmp_path):
    study, r1, _ = prepare_synthetic_recovery(tmp_path)
    before = {str(p): r.inherited.digest(p) for p in r1.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match="own R2"):
        r.check(r1)
    with pytest.raises(FileNotFoundError):
        r.BASE.evaluate(study)
    assert not (study / "evaluation").exists()
    result = r.BASE.fit_predict(study)
    assert result == {"records": 7, "fits": 24, "prediction_rows": 56}
    _, _, fits = r.completed_predictions(study)
    assert all(fit["projected_gradient_unit_step_inf"] <= 1e-8 for fit in fits.values())
    assert all(fit["initial_active_parameters"][1:] == [0.] * len(fit["active_margins"]) for fit in fits.values())
    assert r.BASE.evaluate(study)["method_rows"] == 56
    assert before == {str(p): r.inherited.digest(p) for p in r1.rglob("*") if p.is_file()}
    assert not (r1 / "evaluation").exists() and not (r1 / "prediction_complete.json").exists()


def test_r2_cannot_accept_resumed_or_evaluated_r1(tmp_path):
    study, r1, _ = prepare_synthetic_recovery(tmp_path)
    r.check(study)
    (r1 / "evaluation").mkdir()
    with pytest.raises(ValueError, match="resumed or evaluated"):
        r.check(study)


def test_failed_root_is_saved_by_inherited_pipeline_without_completion_marker(tmp_path, monkeypatch):
    study, _, _ = prepare_synthetic_recovery(tmp_path)
    original = r.fit_model
    def failed(*args):
        report = original(*args)
        report.update(accepted=False, optimizer_success=False, message="synthetic failure")
        return report
    monkeypatch.setattr(r.BASE, "fit_model", failed)
    with pytest.raises(RuntimeError, match="failed"):
        r.BASE.fit_predict(study)
    assert (study / "fit_failure.json").exists()
    assert not (study / "prediction_complete.json").exists()
