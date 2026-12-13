"""Synthetic R2 workflow; upstream failure-audit provenance is mocked."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from test_action_evidence_workflow import miniature

SOURCE = Path(__file__).resolve().parents[1] / "docs/research/whole_change_2026-12-08/action_evidence_r2.py"
spec = importlib.util.spec_from_file_location("action_evidence_r2_workflow", SOURCE)
r2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r2)


@pytest.fixture
def prepared_r2(miniature, monkeypatch):
    original, parent, tests, _, old_source = miniature
    original.prepare(parent, test_record=tests)
    root = parent.parent
    opaque = parent / "scores/old_partial.npz"
    opaque.parent.mkdir()
    opaque.write_bytes(b"An old score archive must never be decoded by R2.")
    failure = parent / "fit_failure.json"
    original.save(failure, dict(status="failed", proper_losses_evaluated=False))
    audit = root / "synthetic_failure_audit"
    audit.mkdir()
    original.save(audit / "run.json", dict(status="passed", fixture_only=True))
    monkeypatch.setattr(r2.BASE.core, "path_of", original.path_of)
    monkeypatch.setattr(r2, "PARENT", original)
    monkeypatch.setattr(r2, "PARENT_STUDY", parent)
    monkeypatch.setattr(r2, "FAILURE_AUDIT", audit)
    for module in (r2, r2.BASE):
        monkeypatch.setattr(module, "relative", original.relative)
        monkeypatch.setattr(module, "path_of", original.path_of)
    monkeypatch.setattr(r2, "parent_inventory", lambda p: original.read(failure))
    def audit_fixture(inputs, p):
        for path in (failure, opaque, audit / "run.json"):
            inputs.track(path)
        return original.read(audit / "run.json")
    monkeypatch.setattr(r2, "failure_evidence", audit_fixture)
    new_source = root / "r2_source.py"
    new_source.write_text("synthetic_r2_source = 1\n")
    monkeypatch.setattr(r2, "source_paths", lambda prior: [old_source, new_source])
    test_record = root / "r2_tests.json"
    original.save(test_record, dict(status="passed", sources={original.relative(p): original.digest(p)
                  for p in (old_source, new_source)}, sources_unchanged=True, passed=1, failures=0, errors=0))
    before = {p: original.digest(p) for p in parent.rglob("*") if p.is_file()}
    study = root / "r2"
    r2.prepare(study, test_record=test_record)
    return original, parent, study, before


def test_newton_scores_evaluate_with_parent_unchanged(prepared_r2, monkeypatch):
    original, parent, study, before = prepared_r2
    archive = r2.BASE.archive
    def guard(path):
        resolved = Path(path).resolve()
        assert not resolved.is_relative_to(parent / "fits")
        assert not resolved.is_relative_to(parent / "scores")
        return archive(path)
    monkeypatch.setattr(r2.BASE, "archive", guard)
    assert r2.fit_predict(study)["fits"] == 16
    marker = r2.read(study / "prediction_complete.json")
    for item in marker["fits"]:
        report = r2.read(r2.path_of(item["report"]))["kernel_report"]
        assert report["solver_success"] and report["solver_status"] == "converged_original_cpu_gradient"
        assert "optimizer_success" not in report and report["initialization"] == "zeros"
        assert report["grad_inf"] <= 1e-6 and report["history"][0]["iteration"] == 0
        np.testing.assert_array_equal(np.asarray(report["candidate_theta"]).sum(axis=1), 0.)
    assert r2.evaluate(study)["score_rows"] == 32
    for name in ("manifest.json", "observations_complete.json", "targets_complete.json"):
        assert (study / name).read_bytes() == (parent / name).read_bytes()
    assert (study / "targets").is_symlink() and (study / "targets").resolve() == parent / "targets"
    assert {p: original.digest(p) for p in parent.rglob("*") if p.is_file()} == before


def test_newton_failure_does_not_publish_scores_or_evaluate(prepared_r2, monkeypatch):
    original, parent, study, before = prepared_r2
    def failed_fit(*args, **kwargs):
        raise RuntimeError("synthetic Newton failure")
    monkeypatch.setattr(r2.NEWTON, "fit_softmax", failed_fit)
    with pytest.raises(RuntimeError, match="synthetic Newton failure"):
        r2.fit_predict(study)
    failed = r2.read(study / "fit_failure.json")
    assert failed["completed_predictions"] == [] and not failed["proper_losses_evaluated"]
    with pytest.raises(FileNotFoundError):
        r2.evaluate(study)
    assert not (study / "prediction_complete.json").exists() and not (study / "evaluation").exists()
    assert {p: original.digest(p) for p in parent.rglob("*") if p.is_file()} == before


def test_actual_solver_status_is_required_even_with_consistent_hashes(prepared_r2):
    _, _, study, _ = prepared_r2
    r2.fit_predict(study)
    marker_path = study / "prediction_complete.json"
    marker = r2.read(marker_path)
    report_path = r2.path_of(marker["fits"][0]["report"])
    report = r2.read(report_path)
    report["kernel_report"]["solver_success"] = False
    report["kernel_report"]["solver_status"] = "not_converged"
    report_path.write_text(json.dumps(report))
    marker["artifacts"][r2.relative(report_path)] = r2.digest(report_path)
    marker_path.write_text(json.dumps(marker))
    with pytest.raises(ValueError, match="accepted numerical gate"):
        r2.evaluate(study)
    assert not (study / "evaluation").exists()
