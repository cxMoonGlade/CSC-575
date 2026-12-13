"""Synthetic R3 reuse and pipeline checks; no real data or CUDA execution."""
import importlib.util
import json
from pathlib import Path
import shutil

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "docs/research/whole_change_2026-12-08"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


r3 = load("cell_identity_r3_wrapper_tests", HERE / "cell_identity_study_r3.py")
old_tests = load("cell_identity_r3_old_fixture", ROOT / "tests/test_cell_identity_study.py")


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def fixture(tmp_path, monkeypatch):
    m, parent, manifest = old_tests.toy(tmp_path, monkeypatch)
    root, here = m.ROOT, m.ROOT / "sources"
    here.mkdir()
    prior = root / "r2"
    prior.mkdir()
    original_source = root / "original_source.py"
    original_source.write_text("# Synthetic frozen parent dependency\n")
    freeze = m.read_json(parent / "freeze.json")
    freeze["sources"] = {m.relative(original_source): m.digest(original_source)}
    dump(parent / "freeze.json", freeze)
    dump(prior / "freeze.json", {**freeze, "bindings": {}})
    m.attach_targets(parent)
    failure = {"status": "failed", "error": "optimizer_failure", "completed_fits": [{}]*8, "partial_predictions": [{}]*32,
               "heldout_metrics_evaluated": False, "current": {"fit_id": "group_000/point_F"}}
    dump(parent / "fit_failure.json", {"status": "failed", "error": "gradient_gate"})
    dump(prior / "fit_failure.json", failure)
    audited, observed, synthetic = root / "failure_audit", root / "observation_audit", root / "synthetic"
    audit_artifact = audited / "numbers.json"
    dump(audit_artifact, {"fixture": "No optimization performed"})
    dump(audited / "run.json", {"status": "passed", "study_freeze_sha256": m.digest(prior / "freeze.json"),
        "failure_sha256": m.digest(prior / "fit_failure.json"), "gradient_condition_passes": True,
        "optimizer_success_condition_passes": False, "combined_acceptance_passes": False,
        "heldout_metrics_computed": False, "heldout_prediction_contents_read": False,
        "candidate_predictions_generated": False, "optimization_calls": 0,
        "counts": {"completed_fits": 8, "learned_prediction_paths": 32, "heldout_metrics": 0},
        "artifacts": {audit_artifact.name: m.digest(audit_artifact)}})
    dump(observed / "run.json", {"status": "passed", "study_freeze_sha256": m.digest(parent / "freeze.json"),
                                 "target_complete_sha256": m.digest(parent / "target_complete.json")})
    for name in ("cell_identity_head.py", "cell_identity_head_r2.py", "cell_identity_head_r3.py", "cell_identity_head_r3_synthetic_fit.py",
                 "cell_identity_head_r2_synthetic_recipe.json", "cell_identity_study_r3.py"):
        shutil.copy2(HERE / name, here / name)
    protocol = here / "cell_identity_r3_protocol.md"
    protocol.write_text("Synthetic wrapper fixture; gtol equals the existing CPU gate.\n")
    synthetic.mkdir()
    theta = np.zeros((781, 24)); gradient = np.full_like(theta, 1e-8)
    np.savez(synthetic / "fit_arrays.npz", theta=theta)
    report = {"accepted": True, "optimizer_success": True, "backend": "torch", "options": r3.revised_head.OPTIONS,
        "initialization": "zeros", "shape": [781, 24], "candidate_theta": theta.tolist(), "gradient": gradient.tolist(),
        "grad_inf": 1e-8, "accept_grad_inf": 1e-6, "objective": 10., "optimizer_objective": 10.,
        "backend_objective_abs_difference": 0., "backend_gradient_max_abs_difference": 0.}
    dump(synthetic / "fit.json", {"report": report, "whitener_metadata": {"rank": 780}})
    dump(synthetic / "generated_inputs.json", {"fixture": "No actual full-size inputs or optimization"})
    prior_inputs = root / "prior_synthetic_inputs.json"
    shutil.copy2(synthetic / "generated_inputs.json", prior_inputs)
    synthetic_sources = {m.relative(here / name): m.digest(here / name) for name in
                         ("cell_identity_head.py", "cell_identity_head_r2.py", "cell_identity_head_r3.py", "cell_identity_head_r3_synthetic_fit.py",
                          "cell_identity_head_r2_synthetic_recipe.json")}
    dump(synthetic / "run.json", {"status": "passed", "actual_data_read": False, "candidate_predictions_evaluated": False,
        "construction_arrays_exact_R2": True,
        "options": r3.revised_head.OPTIONS, "grad_inf": 1e-8, "objective": 10., "N": 38567, "d": 780, "classes": 24,
        "groups": 145, "rank": 780, "recipe_sha256": m.digest(here / "cell_identity_head_r2_synthetic_recipe.json"),
        "sources": synthetic_sources, "fit_report_sha256": m.digest(synthetic / "fit.json"),
        "fit_arrays_sha256": m.digest(synthetic / "fit_arrays.npz"),
        "generated_inputs_sha256": m.digest(synthetic / "generated_inputs.json")})
    parent_completed = m.completed_targets
    for name, value in {"ROOT": root, "HERE": here, "PARENT": parent, "PRIOR": prior, "OBSERVATION_AUDIT": observed,
                        "SYNTHETIC": synthetic, "PRIOR_SYNTHETIC_INPUTS": prior_inputs,
                        "PROTOCOL": protocol, "original": m,
                        "PARENT_COMPLETED_TARGETS": parent_completed,
                        "relative": m.relative, "digest": m.digest, "read": m.read_json,
                        "save": m.save, "verify": m.verify}.items():
        monkeypatch.setattr(r3, name, value)
    sources = [original_source, protocol, *sorted(p for p in here.iterdir() if p.suffix in (".py", ".json"))]
    monkeypatch.setattr(r3, "source_paths", lambda parent: sorted(set(sources)))
    monkeypatch.setattr(r3.importlib.metadata, "version", lambda name: "synthetic-test-version")
    test_record = root / "tests_pass.json"
    dump(test_record, {"status": "passed", "passed": 1, "failures": 0, "errors": 0, "sources_unchanged": True,
                       "sources": {m.relative(p): m.digest(p) for p in r3.source_paths(parent)}})
    # Ensure activate's permitted module assignments are restored after each test.
    monkeypatch.setattr(m, "head", m.head)
    monkeypatch.setattr(m, "completed_targets", m.completed_targets)
    return {"module": m, "parent": parent, "prior": prior, "study": root / "r3", "manifest": manifest,
            "failure_audit": audited, "observed_audit": observed, "synthetic": synthetic, "test_record": test_record,
            "parent_completed": parent_completed}


def prepare(f):
    return r3.prepare(f["study"], test_record=f["test_record"], failure_audit=f["failure_audit"])


def byte_snapshot(folder):
    return {str(p.relative_to(folder)): r3.digest(p) for p in folder.rglob("*") if p.is_file()}


def test_prepare_owns_freeze_copies_exact_markers_and_preserves_parent(tmp_path, monkeypatch):
    f = fixture(tmp_path, monkeypatch)
    before = byte_snapshot(f["parent"])
    result = prepare(f)
    assert result["status"] == "prepared" and result["fits_expected"] == 18
    frozen = r3.read(f["study"] / "freeze.json")
    assert frozen["schema"] == "cell_identity_numerical_r3_v1"
    assert frozen["numerical_change"] == {"gtol_before": 1e-8, "gtol_after": 1e-6, "matched_existing_CPU_gate": True}
    assert not frozen["partial_fit_warm_start"] and not frozen["fresh_data_used"]
    for name in ("manifest.json", "training.json", "target_complete.json"):
        assert (f["study"] / name).read_bytes() == (f["parent"] / name).read_bytes()
    for name in ("training", "observations"):
        assert (f["study"] / name).is_symlink()
        assert (f["study"] / name).resolve() == (f["parent"] / name).resolve()
    assert r3.completed_targets(f["study"])[0] == f["manifest"]
    assert byte_snapshot(f["parent"]) == before
    with pytest.raises(FileExistsError):
        prepare(f)


def test_link_redirection_to_identical_bytes_is_rejected(tmp_path, monkeypatch):
    f = fixture(tmp_path, monkeypatch); prepare(f)
    copy = f["study"].parent / "other_training"
    shutil.copytree(f["parent"] / "training", copy)
    (f["study"] / "training").unlink()
    (f["study"] / "training").symlink_to(copy, target_is_directory=True)
    with pytest.raises(ValueError, match="exact audited arrays"):
        r3.completed_targets(f["study"])


@pytest.mark.parametrize("mutation", ["copied_marker", "parent_input", "source_snapshot", "warmstart"])
def test_check_rejects_changed_binding_or_recovery_scope(tmp_path, monkeypatch, mutation):
    f = fixture(tmp_path, monkeypatch); prepare(f)
    if mutation == "copied_marker":
        (f["study"] / "target_complete.json").write_text("{}")
    elif mutation == "parent_input":
        path = f["parent"] / "training" / "point.npy"
        with path.open("ab") as stream: stream.write(b"changed")
    elif mutation == "source_snapshot":
        next(p for p in (f["study"] / "source_snapshot").rglob("*") if p.is_file()).write_text("changed")
    else:
        path = f["study"] / "freeze.json"; value = r3.read(path); value["partial_fit_warm_start"] = True; dump(path, value)
    with pytest.raises(ValueError):
        r3.completed_targets(f["study"])


@pytest.mark.parametrize("mutation", ["optimized", "learned_paths", "wrong_failure", "wrong_observation"])
def test_prepare_rejects_invalid_parent_audit(tmp_path, monkeypatch, mutation):
    f = fixture(tmp_path, monkeypatch)
    path = f["failure_audit"] / "run.json"
    value = r3.read(path)
    if mutation == "optimized": value["optimization_calls"] = 1
    elif mutation == "learned_paths": value["counts"]["learned_prediction_paths"] = 31
    elif mutation == "wrong_failure": value["failure_sha256"] = "0"*64
    else:
        path = f["observed_audit"] / "run.json"; value = r3.read(path); value["target_complete_sha256"] = "0"*64
    dump(path, value)
    with pytest.raises(ValueError): prepare(f)
    assert not f["study"].exists()


@pytest.mark.parametrize("mutation", ["real_data", "wrong_options", "bad_gradient", "nan_gradient", "negative_gradient", "changed_recipe", "changed_source"])
def test_prepare_rejects_invalid_synthetic_evidence(tmp_path, monkeypatch, mutation):
    f = fixture(tmp_path, monkeypatch)
    path = f["synthetic"] / "run.json"; value = r3.read(path)
    if mutation == "real_data": value["actual_data_read"] = True
    elif mutation == "wrong_options": value["options"]["ftol"] = 1e-12
    elif mutation == "bad_gradient": value["grad_inf"] = 2e-6
    elif mutation == "nan_gradient": value["grad_inf"] = float("nan")
    elif mutation == "negative_gradient": value["grad_inf"] = -1e-8
    elif mutation == "changed_recipe": value["recipe_sha256"] = "0"*64
    else:
        (r3.HERE / "cell_identity_head_r3_synthetic_fit.py").write_text("changed source")
    dump(path, value)
    with pytest.raises(ValueError): prepare(f)
    assert not f["study"].exists()


@pytest.mark.parametrize("mutation", ["unaccepted", "report_gradient", "theta_mismatch"])
def test_rebound_but_inconsistent_synthetic_fit_report_is_rejected(tmp_path, monkeypatch, mutation):
    f = fixture(tmp_path, monkeypatch)
    path = f["synthetic"] / "fit.json"; value = r3.read(path)
    if mutation == "unaccepted": value["report"]["accepted"] = False
    elif mutation == "report_gradient": value["report"]["gradient"][0][0] = 2e-8
    else: value["report"]["candidate_theta"][0][0] = 1.
    dump(path, value)
    run_path = f["synthetic"] / "run.json"; run = r3.read(run_path)
    run["fit_report_sha256"] = r3.digest(path); dump(run_path, run)
    with pytest.raises(ValueError, match="numerical gate"):
        prepare(f)
    assert not f["study"].exists()


def test_fixed_delta_rejects_any_second_source_change(tmp_path, monkeypatch):
    f = fixture(tmp_path, monkeypatch)
    path = r3.HERE / "cell_identity_head_r3.py"
    path.write_text(path.read_text().replace('"maxiter": 1000', '"maxiter": 999'))
    with pytest.raises(ValueError, match="only the internal"):
        prepare(f)


@pytest.mark.parametrize("mutation", ["construction_flag", "construction_values", "prior_evaluation", "prior_completion"])
def test_r3_rejects_changed_synthetic_construction_or_evaluated_prior(tmp_path, monkeypatch, mutation):
    f = fixture(tmp_path, monkeypatch)
    if mutation == "construction_flag":
        path = f["synthetic"] / "run.json"
        value = r3.read(path); value["construction_arrays_exact_R2"] = False; dump(path, value)
    elif mutation == "construction_values":
        dump(r3.PRIOR_SYNTHETIC_INPUTS, {"changed": True})
    elif mutation == "prior_evaluation":
        (f["prior"] / "evaluation").mkdir()
    else:
        dump(f["prior"] / "prediction_complete.json", {"status": "complete"})
    with pytest.raises(ValueError):
        prepare(f)
    assert not f["study"].exists()


def test_r3_full_toy_pipeline_starts_every_fit_at_zero_and_writes_only_own_outputs(tmp_path, monkeypatch):
    f = fixture(tmp_path, monkeypatch); prepare(f)
    m = f["module"]
    before = byte_snapshot(f["parent"])
    prior_before = byte_snapshot(f["prior"])
    r3.activate()
    assert m.head is r3.revised_head and m.completed_targets is r3.completed_targets
    assert r3.PARENT_COMPLETED_TARGETS is f["parent_completed"]
    minimize = r3.revised_head.minimize
    starts = []
    def zero_start(fun, x0, *args, **kwargs):
        assert np.array_equal(x0, np.zeros_like(x0))
        assert kwargs["options"] == {"ftol": 0., "gtol": 1e-6, "maxiter": 1000}
        starts.append(x0.shape)
        return minimize(fun, x0, *args, **kwargs)
    monkeypatch.setattr(r3.revised_head, "minimize", zero_start)
    evaluator = m.evaluate_intervals
    monkeypatch.setattr(m, "evaluate_intervals", lambda *a, **k: pytest.fail("heldout metrics before predictions complete"))
    fitted = m.fit_predict(f["study"])
    assert len(starts) == fitted["fit_count"] == 18 and fitted["method_rows"] == 24
    marker = m.read_json(f["study"] / "prediction_complete.json")
    assert marker["freeze_sha256"] == m.digest(f["study"] / "freeze.json")
    assert marker["target_complete_sha256"] == m.digest(f["parent"] / "target_complete.json")
    assert not marker["heldout_metrics_evaluated"]
    for row in marker["fits"]:
        assert (m.ROOT / row["report"]).is_relative_to(f["study"])
        _, fitted_head, report = m.load_fit(m.ROOT / row["report"])
        assert fitted_head["report"]["initialization"] == "zeros"
        assert fitted_head["report"]["options"]["ftol"] == 0.
        assert report["heldout_group"] not in report["training_groups"]
    monkeypatch.setattr(m, "evaluate_intervals", evaluator)
    assert m.evaluate(f["study"])["method_rows"] == 32
    assert byte_snapshot(f["parent"]) == before
    assert not (f["parent"] / "prediction_complete.json").exists()
    assert not (f["parent"] / "evaluation").exists()
    assert byte_snapshot(f["prior"]) == prior_before
