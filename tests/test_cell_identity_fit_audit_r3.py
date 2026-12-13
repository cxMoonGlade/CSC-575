"""CPU-only checks of R3 numerical/provenance/cost audit composition."""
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
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


audit = load("cell_identity_r3_audit_tests", HERE / "cell_identity_fit_audit_r3.py")
old = load("cell_identity_r3_audit_old_fixture", ROOT / "tests/test_cell_identity_fit_audit.py")


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")


def test_options_are_isolated_for_all_three_numerical_generations():
    assert audit.core.OPTIONS == {"ftol": 0., "gtol": 1e-6, "maxiter": 1000}
    assert audit.prior_checks.core.OPTIONS == {"ftol": 0., "gtol": 1e-8, "maxiter": 1000}
    assert old.audit.OPTIONS == {"ftol": 1e-12, "gtol": 1e-8, "maxiter": 1000}
    assert audit.core.MODEL_GRADIENT_GATE == audit.prior_checks.core.MODEL_GRADIENT_GATE == old.audit.MODEL_GRADIENT_GATE == 1e-6


def reuse_fixture(tmp_path, monkeypatch):
    parent, prior, study = (tmp_path / name for name in ("r1", "r2", "r3"))
    for folder in (parent, prior, study): folder.mkdir()
    for name in ("training", "observations"):
        (parent / name).mkdir(); (parent / name / "data.bin").write_bytes(b"fixed")
        (study / name).symlink_to(parent / name, target_is_directory=True)
    source = tmp_path / "old.py"; source.write_text("# fixed\n")
    original = {"sources": {str(source): audit.core.digest(source)}}
    second = {"sources": dict(original["sources"])}
    dump(parent / "freeze.json", original); dump(prior / "freeze.json", second)
    original_sha = audit.core.digest(parent / "freeze.json")
    for name, value in (("manifest.json", {}), ("training.json", {}), ("target_complete.json", {"freeze_sha256": original_sha})):
        dump(parent / name, value); shutil.copy2(parent / name, study / name)
    frozen = {"schema": "cell_identity_numerical_r3_v1", "parent_freeze_sha256": original_sha,
        "prior_freeze_sha256": audit.core.digest(prior / "freeze.json"), "sources": dict(second["sources"]),
        "numerical_change": {"gtol_before": 1e-8, "gtol_after": 1e-6, "matched_existing_CPU_gate": True},
        "partial_fit_warm_start": False, "fresh_data_used": False, "candidate": "cell_FC",
        "reused_directories": ["training", "observations"], "manifest_sha256": audit.core.digest(study / "manifest.json")}
    inputs = audit.core.Inputs(); inputs.track(parent / "freeze.json"); inputs.track(prior / "freeze.json")
    monkeypatch.setattr(audit, "PARENT", parent); monkeypatch.setattr(audit, "PRIOR", prior)
    return inputs, study, parent, prior, frozen, original, second


def test_reuse_keeps_R1_targets_and_separate_R2_history(tmp_path, monkeypatch):
    args = reuse_fixture(tmp_path, monkeypatch)
    audit.verify_r3_reuse(*args)
    _, study, parent, _, frozen, _, _ = args
    assert (study / "target_complete.json").read_bytes() == (parent / "target_complete.json").read_bytes()
    assert json.loads((study / "target_complete.json").read_text())["freeze_sha256"] == frozen["parent_freeze_sha256"]


@pytest.mark.parametrize("change", ["target_generation", "redirected_arrays", "warm_start", "prior_source"])
def test_reuse_rejects_generation_or_source_mutations(tmp_path, monkeypatch, change):
    args = reuse_fixture(tmp_path, monkeypatch)
    _, study, parent, _, frozen, _, _ = args
    if change == "target_generation": dump(study / "target_complete.json", {"freeze_sha256": "r3"})
    elif change == "redirected_arrays":
        other = tmp_path / "copy"; shutil.copytree(parent / "training", other)
        (study / "training").unlink(); (study / "training").symlink_to(other, target_is_directory=True)
    elif change == "warm_start": frozen["partial_fit_warm_start"] = True
    else: frozen["sources"] = {}
    with pytest.raises(ValueError): audit.verify_r3_reuse(*args)


def prior_failure_fixture(tmp_path):
    prior, folder = tmp_path / "r2", tmp_path / "failure_audit"
    prior.mkdir(); folder.mkdir()
    dump(prior / "freeze.json", {"fixture": True})
    (prior / "group_moments").mkdir(); artifact = prior / "group_moments" / "opaque.npz"; artifact.write_bytes(b"hash only")
    failure = {"status": "failed", "error": "optimizer_failure", "completed_fits": [{}]*8,
               "partial_predictions": [{}]*32, "heldout_metrics_evaluated": False,
               "artifacts": {str(artifact): audit.core.digest(artifact)}}
    dump(prior / "fit_failure.json", failure)
    audited_artifact = folder / "numbers.json"; dump(audited_artifact, {"fixture": True})
    run = {"status": "passed", "study_absolute": str(prior), "study_freeze_sha256": audit.core.digest(prior / "freeze.json"),
        "failure_sha256": audit.core.digest(prior / "fit_failure.json"), "gradient_condition_passes": True,
        "optimizer_success_condition_passes": False, "combined_acceptance_passes": False, "optimization_calls": 0,
        "candidate_predictions_generated": False, "heldout_prediction_contents_read": False, "heldout_metrics_computed": False,
        "counts": {"completed_fits": 8, "learned_prediction_paths": 32, "heldout_metrics": 0},
        "artifacts": {audited_artifact.name: audit.core.digest(audited_artifact)}}
    dump(folder / "run.json", run)
    frozen = {"failure_audit": str(folder / "run.json"), "bindings": {str(audited_artifact): audit.core.digest(audited_artifact)}}
    inputs = audit.core.Inputs(); inputs.track(prior / "freeze.json")
    return inputs, prior, frozen, folder


def test_R2_failure_uses_real_boolean_schema_without_invented_alias(tmp_path, monkeypatch):
    inputs, prior, frozen, folder = prior_failure_fixture(tmp_path)
    assert "failure_independently_reproduced" not in json.loads((folder / "run.json").read_text())
    monkeypatch.setattr(np, "load", lambda *a, **k: pytest.fail("old prediction content read"))
    result = audit.validate_prior_failure(inputs, prior, frozen)
    assert result["accepted_fits_preserved_not_reused"] == 8
    assert result["partial_predictions_hashed_not_scored"] == 32


@pytest.mark.parametrize("change", ["success_flag", "metrics", "partial_evaluation"])
def test_R2_history_cannot_be_promoted_or_evaluated(tmp_path, change):
    inputs, prior, frozen, folder = prior_failure_fixture(tmp_path)
    path = folder / "run.json"; run = json.loads(path.read_text())
    if change == "success_flag": run["combined_acceptance_passes"] = True
    elif change == "metrics": run["heldout_metrics_computed"] = True
    else: (prior / "evaluation").mkdir()
    dump(path, run)
    with pytest.raises(ValueError): audit.validate_prior_failure(inputs, prior, frozen)


def test_saved_fit_reconstruction_changes_only_expected_options(tmp_path):
    inputs, manifest, ledger, prediction, report = old.synthetic_saved_fit(tmp_path)
    report["fit_report"]["options"] = dict(audit.core.OPTIONS)
    path = Path(prediction["fits"][0]["report"]); dump(path, report)
    prediction["fits"][0]["report_sha256"] = audit.core.digest(path)
    _, fits, _, _, _ = audit.core.audit_fits(inputs, tmp_path, manifest, ledger, prediction, "numpy")
    assert fits[0]["independent_gradient_inf"] < 1e-12
    with pytest.raises(ValueError, match="Fixed solver"):
        audit.prior_checks.core.audit_fits(inputs, tmp_path, manifest, ledger, prediction, "numpy")


def synthetic_fixture(tmp_path):
    prior, current = tmp_path / "synthetic_r2", tmp_path / "synthetic_r3"
    prior.mkdir(); current.mkdir()
    generated = {"X": {"array_sha256": "synthetic-only", "shape": [38567, 780]}}
    dump(prior / "generated_inputs.json", generated); dump(current / "generated_inputs.json", generated)
    dump(prior / "run.json", {"generated_inputs_sha256": audit.core.digest(prior / "generated_inputs.json")})
    theta = np.zeros((1, 24)); gradient = np.zeros_like(theta)
    np.savez(current / "fit_arrays.npz", theta=theta)
    report = {"accepted": True, "optimizer_success": True, "initialization": "zeros", "options": audit.core.OPTIONS,
        "backend": "torch", "accept_grad_inf": 1e-6, "objective": 1., "optimizer_objective": 1.,
        "backend_objective_abs_difference": 0., "backend_gradient_max_abs_difference": 0.,
        "gradient": gradient.tolist(), "grad_inf": 0., "candidate_theta": theta.tolist()}
    dump(current / "fit.json", {"report": report})
    sources = {str(p.relative_to(ROOT)): audit.core.digest(p) for p in [HERE / name for name in
        ("cell_identity_head.py", "cell_identity_head_r2.py", "cell_identity_head_r3.py",
         "cell_identity_head_r3_synthetic_fit.py", "cell_identity_head_r2_synthetic_recipe.json")]}
    run = {"status": "passed", "actual_data_read": False, "candidate_predictions_evaluated": False,
        "construction_arrays_exact_R2": True, "options": audit.core.OPTIONS, "N": 38567, "d": 780, "classes": 24, "groups": 145,
        "rank": 0, "grad_inf": 0., "sources": sources,
        "recipe_sha256": audit.core.digest(HERE / "cell_identity_head_r2_synthetic_recipe.json"),
        "generated_inputs_sha256": audit.core.digest(current / "generated_inputs.json"),
        "fit_report_sha256": audit.core.digest(current / "fit.json"), "fit_arrays_sha256": audit.core.digest(current / "fit_arrays.npz")}
    dump(current / "run.json", run)
    paths = [current / name for name in ("fit.json", "fit_arrays.npz", "generated_inputs.json")] + [prior / "generated_inputs.json"]
    frozen = {"synthetic_fit": str(current / "run.json"), "bindings": {str(p): audit.core.digest(p) for p in paths}}
    return current, prior, frozen, {"synthetic_fit": str(prior / "run.json")}


def test_fixed_synthetic_validation_binds_identical_prior_arrays(tmp_path):
    current, prior, frozen, prior_frozen = synthetic_fixture(tmp_path)
    checked = audit.validate_synthetic(audit.core.Inputs(), frozen, prior_frozen)
    assert checked["generated_inputs_exact_R2"] is True
    assert checked["grad_inf"] == 0.


@pytest.mark.parametrize("field", ["objective", "optimizer_objective", "backend_objective_abs_difference", "backend_gradient_max_abs_difference"])
def test_nonfinite_synthetic_report_fields_are_rejected_even_if_rebound(tmp_path, field):
    current, _, frozen, prior_frozen = synthetic_fixture(tmp_path)
    path = current / "fit.json"; fit = json.loads(path.read_text())
    fit["report"][field] = float("nan"); dump(path, fit)
    run_path = current / "run.json"; run = json.loads(run_path.read_text())
    run["fit_report_sha256"] = audit.core.digest(path); dump(run_path, run)
    frozen["bindings"][str(path)] = audit.core.digest(path)
    with pytest.raises(ValueError, match="synthetic fit gate"):
        audit.validate_synthetic(audit.core.Inputs(), frozen, prior_frozen)


def cost_fixture(tmp_path):
    parent, prior, study, output = (tmp_path / n for n in ("cell_identity", "cell_identity_r2", "cell_identity_r3", "cell_identity_fit_audit_r3"))
    for p in (parent, prior, study, output): p.mkdir()
    generation = [(parent, (("prepare", 0), ("extract", 0), ("observe", 0), ("attach_targets", 0), ("fit_predict", 1))),
                  (prior, (("prepare", 0), ("fit_predict", 1))),
                  (study, (("prepare", 0), ("fit_predict", 0), ("evaluate", 0)))]
    for folder, names in generation:
        for name, status in names:
            wall = 10.40 if folder == parent and status else 17.54 if folder == prior and status else 1.
            (tmp_path / (folder.name + "_" + name + "_time.txt")).write_text(f"elapsed_seconds={wall}\nuser_seconds=.5\nsystem_seconds=.1\nmax_rss_kib=100\nexit_status={status}\n")
    for name in ("cell_identity_observation_audit", "cell_identity_failure_audit", "cell_identity_r2_failure_audit",
                 "cell_identity_r2_synthetic_fit", "cell_identity_r3_synthetic_fit"):
        (tmp_path / (name + "_time.txt")).write_text("elapsed_seconds=1\nuser_seconds=.5\nsystem_seconds=.1\nmax_rss_kib=100\nexit_status=0\n")
    (tmp_path / "cell_identity_synthetic_benchmark_time.txt").write_text("elapsed_seconds=4.63\nmax_rss_kib=100\nexit_status=0\n")
    (tmp_path / "cell_identity_fit_audit_r3_time.txt").write_text("")
    freezes = []
    for index, wall in enumerate((7.2, 8.8, 10.5)):
        artifact = tmp_path / f"test{index}.log"; artifact.write_text("synthetic")
        path = tmp_path / f"test{index}.json"
        dump(path, {"status": "passed", "returncode": 0, "passed": 10, "wrapper_wall_seconds": wall,
                    "artifacts": {str(artifact): audit.core.digest(artifact)}})
        freezes.append({"test_record": str(path)})
    freezes[2]["prepare_seconds_before_freeze"] = .2
    for folder in (parent, prior):
        dump(folder / "fit_failure.json", {"elapsed_seconds": 1., "phases_seconds": {"nested": .2}, "numerical_report": {"fit_seconds": .1}})
    context = {"parent": parent, "prior": prior, "parent_frozen": freezes[0], "prior_frozen": freezes[1], "frozen": freezes[2],
               "prediction": {"costs": {"nested": .5}}, "evaluation": {"costs": {"nested": .3}}}
    return study, context, output


def test_three_generation_costs_do_not_omit_failures_or_double_count_nested(tmp_path):
    study, context, output = cost_fixture(tmp_path)
    result = audit.cost_inventory(audit.core.Inputs(), study, context, [{"fit_seconds_reported": .1}], output)
    assert len(result["required_process_reports"]) == 15
    assert result["wall_sums_by_scope_seconds"] == pytest.approx({"producer": 35.94, "prerequisite_audit": 3., "fixed_synthetic": 2.})
    assert result["pre_execution_test_wrapper_wall_sum_seconds"] == 26.5
    assert len(result["supplementary_process_reports"]) == 1
    assert not result["supplementary_process_reports"][0]["complete_cpu_wall_rss_exit"]
    assert not result["historical_research_cost_complete"] and not result["nonexistent_extraction_or_evaluation_stages_imputed"]


def test_missing_R2_failure_cost_rejects_completed_cost_claim(tmp_path):
    study, context, output = cost_fixture(tmp_path)
    (tmp_path / "cell_identity_r2_fit_predict_time.txt").unlink()
    with pytest.raises(ValueError, match="Missing required"):
        audit.cost_inventory(audit.core.Inputs(), study, context, [], output)


def test_current_audit_log_and_timer_are_deferred_but_prior_logs_are_bound(tmp_path):
    study, context, output = cost_fixture(tmp_path)
    own_log = tmp_path / (output.name + ".log")
    own_log.write_text("audit still running\n")
    prior_log = tmp_path / "cell_identity_r2_fit_predict.log"
    prior_log.write_text("preserved failed attempt\n")
    inputs = audit.core.Inputs()
    result = audit.cost_inventory(inputs, study, context, [], output)
    assert str(own_log.resolve()) not in inputs.hashes
    assert str((tmp_path / (output.name + "_time.txt")).resolve()) not in inputs.hashes
    assert inputs.hashes[str(prior_log.resolve())] == audit.core.digest(prior_log)
    assert result["own_process_log_published_after_exit"] == audit.relative(own_log)
    own_log.write_text("audit still running\naudit finished\n")
    assert all(audit.core.digest(Path(path)) == sha for path, sha in inputs.hashes.items())


def test_partial_audit_attempt_is_saved_without_reading_real_study(tmp_path):
    output = tmp_path / "audit"
    with pytest.raises(FileNotFoundError):
        audit.audit(tmp_path / "missing", tmp_path / "observation", output, backend="numpy")
    report = json.loads((output / "run.json").read_text())
    assert report["status"] == "failed" and report["phase"] == "three_generation_provenance"
    with pytest.raises(FileExistsError):
        audit.audit(tmp_path / "missing", tmp_path / "observation", output, backend="numpy")
