"""Independent completed-fit audit with three preserved numerical generations."""
from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import resource
import shutil
import time
import traceback

import numpy as np
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def isolated(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


BASE_PATH = HERE / "cell_identity_fit_audit.py"
R2_PATH = HERE / "cell_identity_fit_audit_r2.py"
core = isolated("_cell_identity_r3_independent_kernels", BASE_PATH)
prior_checks = isolated("_cell_identity_r3_prior_provenance", R2_PATH)
core.OPTIONS = {"ftol": 0., "gtol": 1e-6, "maxiter": 1000}
PARENT = ROOT / "results/whole_change/cell_identity"
PRIOR = ROOT / "results/whole_change/cell_identity_r2"
DEFAULT = ROOT / "results/whole_change/cell_identity_r3"
DEFAULT_OUTPUT = ROOT / "results/whole_change/cell_identity_fit_audit_r3"
require, relative, path_of = core.require, core.relative, core.path_of


def verify_r3_reuse(inputs, study, parent, prior, frozen, parent_frozen, prior_frozen):
    require(frozen["schema"] == "cell_identity_numerical_r3_v1", "Expected R3 freeze")
    require(parent == PARENT.resolve() and prior == PRIOR.resolve(), "Changed data or prior-attempt identity")
    require(frozen["parent_freeze_sha256"] == inputs.hashes[str(parent / "freeze.json")]
            and frozen["prior_freeze_sha256"] == inputs.hashes[str(prior / "freeze.json")], "Three-generation freeze binding")
    require(frozen["numerical_change"] == {"gtol_before": 1e-8, "gtol_after": 1e-6, "matched_existing_CPU_gate": True}
            and frozen["partial_fit_warm_start"] is False and frozen["fresh_data_used"] is False
            and frozen["candidate"] == "cell_FC" and frozen["reused_directories"] == ["training", "observations"], "R3 scope changed")
    require(all(frozen["sources"].get(name) == sha for name, sha in prior_frozen["sources"].items()), "Changed or omitted prior source")
    require(all(prior_frozen["sources"].get(name) == sha for name, sha in parent_frozen["sources"].items()), "Changed original scientific source")
    for name in ("manifest.json", "training.json", "target_complete.json"):
        path = inputs.track(parent / name)
        inputs.track(study / name, inputs.hashes[str(path)])
        require((study / name).read_bytes() == path.read_bytes(), "R3 copied ledger changed: " + name)
    for name in ("training", "observations"):
        require((study / name).is_symlink() and (study / name).resolve() == (parent / name).resolve(), "R3 reused-array path changed")
    require(frozen["manifest_sha256"] == inputs.hashes[str(study / "manifest.json")], "R3 manifest binding")
    before = inputs.track(HERE / "cell_identity_head_r2.py").read_bytes()
    after = inputs.track(HERE / "cell_identity_head_r3.py").read_bytes()
    needle = b'"gtol": 1e-8'
    require(before.count(needle) == 1 and after == before.replace(needle, b'"gtol": 1e-6'), "R3 changes more than internal gtol")


def validate_prior_failure(inputs, prior, frozen):
    failure_path = prior / "fit_failure.json"
    failure = inputs.json(failure_path)
    require(failure["status"] == "failed" and failure["error"] == "optimizer_failure"
            and len(failure["completed_fits"]) == 8 and len(failure["partial_predictions"]) == 32
            and failure["heldout_metrics_evaluated"] is False, "Original R2 stopping record changed")
    require(not any((prior / name).exists() for name in ("prediction_complete.json", "evaluation_complete.json", "evaluation")), "R2 partial outputs were evaluated")
    inputs.verify(failure["artifacts"])
    actual = {relative(p) for folder in ("fits", "group_moments", "predictions") for p in (prior / folder).rglob("*") if p.is_file()}
    require(actual == set(failure["artifacts"]), "R2 partial artifact inventory changed")
    run_path = path_of(frozen["failure_audit"])
    run = inputs.json(run_path)
    require(run["status"] == "passed" and Path(run["study_absolute"]).resolve() == prior
            and run["study_freeze_sha256"] == inputs.hashes[str(prior / "freeze.json")]
            and run["failure_sha256"] == inputs.hashes[str(failure_path)]
            and run["gradient_condition_passes"] is True and run["optimizer_success_condition_passes"] is False
            and run["combined_acceptance_passes"] is False and run["optimization_calls"] == 0
            and run["candidate_predictions_generated"] is False and run["heldout_prediction_contents_read"] is False
            and run["heldout_metrics_computed"] is False, "R2 failure audit does not verify the preserved rejection")
    require({k: run["counts"][k] for k in ("completed_fits", "learned_prediction_paths", "heldout_metrics")}
            == {"completed_fits": 8, "learned_prediction_paths": 32, "heldout_metrics": 0}, "R2 audit scope changed")
    for name, sha in run["artifacts"].items(): inputs.track(run_path.parent / name, sha)
    prior_checks.require_bound(inputs, frozen, [run_path.parent / name for name in run["artifacts"]])
    return {"path": relative(run_path), "sha256": inputs.hashes[str(run_path)], "failure_sha256": run["failure_sha256"],
            "accepted_fits_preserved_not_reused": 8, "partial_predictions_hashed_not_scored": 32,
            "no_recognition_result_from_R2_failure": True}


def validate_synthetic(inputs, frozen, prior_frozen):
    path = path_of(frozen["synthetic_fit"])
    run = inputs.json(path)
    require(run["status"] == "passed" and run["actual_data_read"] is False and run["candidate_predictions_evaluated"] is False
            and run["construction_arrays_exact_R2"] is True and run["options"] == core.OPTIONS
            and [run[k] for k in ("N", "d", "classes", "groups")] == [38567, 780, 24, 145]
            and np.isfinite(run["grad_inf"]) and 0 <= run["grad_inf"] <= 1e-6, "R3 fixed synthetic validation")
    inputs.verify(run["sources"])
    required = [HERE / name for name in ("cell_identity_head.py", "cell_identity_head_r2.py", "cell_identity_head_r3.py",
                "cell_identity_head_r3_synthetic_fit.py", "cell_identity_head_r2_synthetic_recipe.json")]
    require(all(run["sources"].get(relative(p)) == core.digest(p) for p in required), "R3 synthetic source coverage")
    inputs.track(HERE / "cell_identity_head_r2_synthetic_recipe.json", run["recipe_sha256"])
    prior_run_path = path_of(prior_frozen["synthetic_fit"])
    prior_run = inputs.json(prior_run_path)
    prior_inputs_path = prior_run_path.parent / "generated_inputs.json"
    old_inputs = inputs.json(prior_inputs_path, prior_run["generated_inputs_sha256"])
    generated = inputs.json(path.parent / "generated_inputs.json", run["generated_inputs_sha256"])
    require(generated == old_inputs, "R3 synthetic arrays differ from the predeclared R2 construction")
    report = inputs.json(path.parent / "fit.json", run["fit_report_sha256"])["report"]
    theta = inputs.archive(path.parent / "fit_arrays.npz", run["fit_arrays_sha256"])["theta"]
    gradient = np.asarray(report["gradient"], float)
    require(report["accepted"] is True and report["optimizer_success"] is True and report["initialization"] == "zeros"
            and report["options"] == core.OPTIONS and report["backend"] == "torch" and report["accept_grad_inf"] == 1e-6
            and theta.shape == gradient.shape == (run["rank"] + 1, 24) and np.isfinite(theta).all() and np.isfinite(gradient).all()
            and np.isfinite([report["objective"], report["optimizer_objective"], report["backend_objective_abs_difference"],
                             report["backend_gradient_max_abs_difference"]]).all()
            and np.array_equal(theta, np.asarray(report["candidate_theta"], float))
            and run["grad_inf"] == report["grad_inf"] == float(np.max(np.abs(gradient))), "R3 synthetic fit gate")
    prior_checks.require_bound(inputs, frozen, [path.parent / name for name in ("fit.json", "fit_arrays.npz", "generated_inputs.json")] + [prior_inputs_path])
    return {"path": relative(path), "sha256": inputs.hashes[str(path)], "recipe_sha256": run["recipe_sha256"],
            "generated_inputs_exact_R2": True, "grad_inf": run["grad_inf"]}


def load_completed(inputs, study, observation_audit):
    frozen = inputs.json(study / "freeze.json")
    require(frozen["schema"] == "cell_identity_numerical_r3_v1", "Wrong result generation")
    parent, prior = path_of(frozen["parent_study"]), path_of(frozen["prior_attempt"])
    parent_frozen = inputs.json(parent / "freeze.json", frozen["parent_freeze_sha256"])
    prior_frozen = inputs.json(prior / "freeze.json", frozen["prior_freeze_sha256"])
    for folder, record in ((study, frozen), (prior, prior_frozen)):
        inputs.verify(record["sources"]); inputs.verify(record["bindings"])
        for name, sha in record["sources"].items(): inputs.track(folder / "source_snapshot" / name, sha)
        inputs.track(path_of(record["protocol"]), record["protocol_sha256"])
    prior_checks.verify_reuse(prior, parent, prior_frozen, parent_frozen, inputs)
    verify_r3_reuse(inputs, study, parent, prior, frozen, parent_frozen, prior_frozen)
    manifest = inputs.json(study / "manifest.json", frozen["manifest_sha256"])
    ledger = inputs.json(study / "training.json")
    target = inputs.json(study / "target_complete.json")
    parent_target = inputs.json(parent / "target_complete.json")
    observations = inputs.json(parent / "observations_complete.json")
    require(target["status"] == "complete" and target["freeze_sha256"] == frozen["parent_freeze_sha256"], "Targets must retain original generation")
    require(frozen["fits_expected"] == ledger["expected_fits"], "Complete fixed fit count")
    require(path_of(frozen["observation_audit"]) == observation_audit / "run.json", "Observation audit identity")
    upstream = core.upstream_pass(inputs, observation_audit, parent, parent_frozen, parent_target)
    inputs.verify(target["artifacts"]); inputs.verify(target["inputs"])
    paths = [parent / name for name in ("freeze.json", "manifest.json", "training.json", "target_complete.json", "observations_complete.json", "fit_failure.json")]
    paths += [prior / "freeze.json", prior / "fit_failure.json"]
    paths += [path_of(frozen[k]) for k in ("failure_audit", "observation_audit", "synthetic_fit", "test_record")]
    prior_checks.require_bound(inputs, frozen, paths)
    for marker in (target, observations):
        require(all(frozen["bindings"].get(name) == sha for name, sha in marker["artifacts"].items()), "Unbound reused array")
    # This old helper retains its own R2 OPTIONS; do not substitute R3's gtol.
    r1_history = prior_checks.failure_and_synthetic_links(inputs, prior, parent, prior_frozen)
    r2_failure = validate_prior_failure(inputs, prior, frozen)
    synthetic = validate_synthetic(inputs, frozen, prior_frozen)
    tests = inputs.json(path_of(frozen["test_record"]))
    require(tests["status"] == "passed" and tests["sources"] == frozen["sources"] and tests["sources_unchanged"] is True
            and tests["passed"] > 0 and tests["failures"] == tests["errors"] == 0, "R3 pre-execution tests")
    prediction = inputs.json(study / "prediction_complete.json")
    evaluation = inputs.json(study / "evaluation_complete.json")
    own_sha = inputs.hashes[str(study / "freeze.json")]
    require(not (study / "fit_failure.json").exists(), "A failed R3 is not a completed efficacy study")
    for marker in (prediction, evaluation):
        require(marker["status"] == "complete" and marker["freeze_sha256"] == own_sha, "R3 outputs bound to another generation")
        inputs.verify(marker["artifacts"])
    require(prediction["target_complete_sha256"] == inputs.hashes[str(study / "target_complete.json")]
            and evaluation["prediction_complete_sha256"] == inputs.hashes[str(study / "prediction_complete.json")], "R3 completion chain")
    require(prediction["heldout_metrics_evaluated"] is False and prediction["backend"] == "torch"
            and prediction["candidate"] == evaluation["candidate"] == "cell_FC" and evaluation["new_method_promoted"] is False, "Same candidate and all-output barrier")
    prior_checks.exact_output_inventory(study, manifest, ledger, prediction, evaluation)
    return {"parent": parent, "prior": prior, "frozen": frozen, "parent_frozen": parent_frozen, "prior_frozen": prior_frozen,
            "manifest": manifest, "ledger": ledger, "target": target, "prediction": prediction, "evaluation": evaluation,
            "observation_audit": upstream, "history": {"R1": r1_history, "R2_failure": r2_failure, "R3_synthetic": synthetic}}


def cost_inventory(inputs, study, context, fits, own_output):
    parent, prior = context["parent"], context["prior"]
    definitions = {}
    for name in ("prepare", "extract", "observe", "attach_targets"):
        definitions["R1_" + name] = (parent.parent / (parent.name + "_" + name + "_time.txt"), 0, "producer")
    definitions["R1_failed_fit"] = (parent.parent / (parent.name + "_fit_predict_time.txt"), 1, "producer")
    for label, folder, stages in (("R2", prior, (("prepare", 0), ("fit_predict", 1))),
                                 ("R3", study, (("prepare", 0), ("fit_predict", 0), ("evaluate", 0)))):
        for stage, status in stages:
            definitions[label + "_" + stage] = (folder.parent / (folder.name + "_" + stage + "_time.txt"), status, "producer")
    for label, name in (("original_observation_audit", "cell_identity_observation_audit"),
                        ("R1_failure_audit", "cell_identity_failure_audit"), ("R2_failure_audit", "cell_identity_r2_failure_audit")):
        definitions[label] = (parent.parent / (name + "_time.txt"), 0, "prerequisite_audit")
    for label, name in (("R2_fixed_synthetic", "cell_identity_r2_synthetic_fit"), ("R3_fixed_synthetic", "cell_identity_r3_synthetic_fit")):
        definitions[label] = (parent.parent / (name + "_time.txt"), 0, "fixed_synthetic")
    require(len({p.resolve() for p, _, _ in definitions.values()}) == len(definitions), "One timer assigned to multiple costs")
    reports = {}
    for name, (path, expected, kind) in definitions.items():
        require(path.is_file(), "Missing required measured cost: " + name)
        parsed = core.parse_process(inputs.track(path).read_text())
        require(parsed["exit_status"] == expected, "Process status differs from attempt history: " + name)
        reports[name] = {"path": relative(path), "sha256": inputs.hashes[str(path.resolve())], "kind": kind, **parsed}
    test_costs = []
    for label, frozen in (("R1", context["parent_frozen"]), ("R2", context["prior_frozen"]), ("R3", context["frozen"])):
        path = path_of(frozen["test_record"])
        record = inputs.json(path)
        inputs.verify(record["artifacts"])
        wall = record["wrapper_wall_seconds"]
        require(record["status"] == "passed" and record["returncode"] == 0 and np.isfinite(wall) and wall >= 0, "Pre-execution test cost")
        test_costs.append({"generation": label, "path": relative(path), "sha256": inputs.hashes[str(path)],
                           "passed": record["passed"], "wrapper_wall_seconds": wall,
                           "scope": "Separate pre-execution test command wall; CPU/RSS not supplied by this test wrapper record."})
    own_timer = own_output.parent / (own_output.name + "_time.txt")
    own_log = own_output.parent / (own_output.name + ".log")
    known = {p.resolve() for p, _, _ in definitions.values()} | {own_timer.resolve()}
    extra = []
    for path in sorted(parent.parent.glob(parent.name + "*_time.txt")):
        if path.resolve() in known: continue
        inputs.track(path)
        item = {"path": relative(path), "sha256": inputs.hashes[str(path.resolve())]}
        try: item.update(core.parse_process(path.read_text(), require_complete=False))
        except Exception as error: item.update(parse_error=str(error), complete_cpu_wall_rss_exit=False)
        extra.append(item)
    for path in sorted(parent.parent.glob(parent.name + "*.log")):
        if path.resolve() != own_log.resolve(): inputs.track(path)
    failures = {label: inputs.json(folder / "fit_failure.json") for label, folder in (("R1", parent), ("R2", prior))}
    return {"scope": "Three numerical attempts within the fixed-cell study; prior failures, prerequisite audits, fixed synthetic validations and recorded tests remain separate. Not total historical research or deployment inference cost.",
        "required_process_reports": reports, "required_measured_stage_coverage_complete": True,
        "wall_sums_by_scope_seconds": {kind: sum(r["elapsed_seconds"] for r in reports.values() if r["kind"] == kind)
                                      for kind in ("producer", "prerequisite_audit", "fixed_synthetic")},
        "pre_execution_test_costs": test_costs, "pre_execution_test_wrapper_wall_sum_seconds": sum(r["wrapper_wall_seconds"] for r in test_costs),
        "supplementary_process_reports": extra, "wall_sums_are_not_end_to_end_elapsed_time": True,
        "nested_failure_costs": {label: {"internal_seconds": value["elapsed_seconds"], "completed_phases": value["phases_seconds"],
                                         "failing_fit_seconds": value["numerical_report"]["fit_seconds"]} for label, value in failures.items()},
        "nested_R3_costs": {"prepare_seconds_before_freeze": context["frozen"]["prepare_seconds_before_freeze"],
                            "fit_predict": context["prediction"]["costs"], "evaluate": context["evaluation"]["costs"],
                            "sum_fit_seconds": sum(r["fit_seconds_reported"] for r in fits)},
        "own_process_timer_published_after_exit": relative(own_timer),
        "own_process_log_published_after_exit": relative(own_log), "historical_research_cost_complete": False,
        "original_cached_chroma_extraction_included": False, "nonexistent_extraction_or_evaluation_stages_imputed": False,
        "accounting": "Nested fit/phase costs are never added again to their process wall. The original one-evaluation synthetic benchmark can lack CPU fields and remains in the supplementary inventory. Concurrent process walls are not elapsed workflow time. The current audit's complete timer and log are saved and bound externally after its process exits; neither growing file is included in this input ledger."}


def audit(study, observation_audit, output, *, backend="torch"):
    started = time.perf_counter()
    study, observation_audit, output = (Path(p).resolve() for p in (study, observation_audit, output))
    output.mkdir(parents=True, exist_ok=False)
    inputs = core.Inputs()
    paths = [Path(__file__), BASE_PATH, R2_PATH, ROOT / "tests/test_cell_identity_fit_audit_r3.py"]
    sources = {relative(p): core.digest(p) for p in paths}
    for p in paths: shutil.copy2(p, output / p.name)
    phase = "three_generation_provenance"
    try:
        with threadpool_limits(limits=1):
            context = load_completed(inputs, study, observation_audit)
            validation_seconds = time.perf_counter()-started
            phase = "independent_R3_fit_reconstruction"
            data, fits, moments, models, phases = core.audit_fits(inputs, study, context["manifest"], context["ledger"], context["prediction"], backend)
            phase = "independent_R3_outputs_and_metrics"
            rows, predictions, summaries, evaluation_seconds = core.audit_predictions_evaluation(inputs, study, context["manifest"],
                context["parent_frozen"], context["ledger"], context["prediction"], data, models)
            phase = "three_generation_costs"
            costs = cost_inventory(inputs, study, context, fits, output)
        for name, value in (("fits.json", fits), ("group_moments.json", moments), ("predictions.json", predictions),
                            ("per_record.json", rows), ("summaries.json", summaries), ("costs.json", costs), ("input_hashes.json", inputs.hashes)):
            core.save(output / name, value)
        versions = {name: importlib.metadata.version(name) for name in ("numpy", "scipy", "mir_eval", "threadpoolctl")}
        if backend == "torch":
            import torch
            versions.update(torch=torch.__version__, cuda=torch.version.cuda, device=torch.cuda.get_device_name())
        result = {"schema": "cell_identity_fit_audit_r3_v1", "status": "passed", "study_absolute": str(study),
            "study_freeze_sha256": inputs.hashes[str(study / "freeze.json")],
            "prior_freeze_sha256": inputs.hashes[str(context["prior"] / "freeze.json")],
            "original_data_freeze_sha256": inputs.hashes[str(context["parent"] / "freeze.json")],
            "observation_audit": context["observation_audit"], "history": context["history"], "sources": sources, "versions": versions,
            "independent_gradient_backend": backend, "numerical_options": core.OPTIONS,
            "counts": {"records": len(context["manifest"]["records"]), "groups": len(context["manifest"]["groups"]),
                "events": len(data["targets"]), "fits": len(fits), "learned_prediction_rows": len(context["prediction"]["records"]),
                "metric_rows": len(rows), "zero_full_support_records": sum(r["metrics"]["scoreable_seconds"] == 0 for r in rows if r["method"] == "joint_model")},
            "maxima": {key: max(r[key] for r in fits) for key in ("objective_abs_difference", "gradient_max_abs_difference",
                "independent_gradient_inf", "saved_cpu_gradient_inf", "independent_whitened_covariance_max_abs_error", "eigen_residual_max_abs", "orthogonality_max_abs")},
            "candidate_contrasts": summaries["predeclared_candidate_contrasts"],
            "tolerances": {"general_atol": core.RECALC_ATOL, "general_rtol": core.RECALC_RTOL,
                "objective_gradient_atol": core.OBJECTIVE_GRADIENT_ATOL, "model_gate": 1e-6, "model_gate_not_relaxed": True},
            "costs": {"validation_seconds": validation_seconds, **phases, "evaluation_reconstruction_seconds": evaluation_seconds,
                "input_hashing_seconds_nested": inputs.hash_seconds, "input_bytes_hashed": inputs.bytes_hashed,
                "internal_seconds_before_run_write": time.perf_counter()-started, "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss},
            "artifacts": {p.name: core.digest(p) for p in output.iterdir() if p.is_file()},
            "scope": "Independent verification of completed R3 fits and metrics. No training or neural forward; no old partial result is promoted or pooled. Passing the audit does not imply passing the scientific criteria."}
        require({relative(p): core.digest(p) for p in paths} == sources, "Audit sources changed during execution")
        core.save(output / "run.json", result)
        return result
    except Exception as error:
        if not (output / "input_hashes.json").exists(): core.save(output / "input_hashes.json", inputs.hashes)
        core.save(output / "run.json", {"schema": "cell_identity_fit_audit_r3_v1", "status": "failed", "phase": phase,
            "study_absolute": str(study), "sources": sources, "error_type": type(error).__name__, "error": str(error),
            "traceback": traceback.format_exc(), "internal_seconds": time.perf_counter()-started,
            "input_hashes_sha256": core.digest(output / "input_hashes.json"), "prior_attempt_overwritten": False})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=DEFAULT)
    parser.add_argument("--observation-audit", type=Path, default=ROOT / "results/whole_change/cell_identity_observation_audit")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--gradient-backend", choices=("numpy", "torch"), default="torch")
    args = parser.parse_args()
    result = audit(args.study, args.observation_audit, args.output, backend=args.gradient_backend)
    print(json.dumps({k: result[k] for k in ("status", "counts", "maxima", "candidate_contrasts")}, indent=2))


if __name__ == "__main__":
    main()
