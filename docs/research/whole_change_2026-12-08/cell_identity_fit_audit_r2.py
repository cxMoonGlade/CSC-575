"""Audit completed R2 fits while preserving the distinct R1 provenance and costs."""
from __future__ import annotations

import argparse
from collections import Counter
import importlib.metadata
import importlib.util
from pathlib import Path
import json
import resource
import shutil
import sys
import time
import traceback

import numpy as np
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASE_PATH = HERE / "cell_identity_fit_audit.py"
SPEC = importlib.util.spec_from_file_location("_cell_identity_fit_audit_r2_kernels", BASE_PATH)
core = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(core)
# Isolated module globals: neither the old source nor other importers change.
core.OPTIONS = {"ftol": 0.0, "gtol": 1e-8, "maxiter": 1000}
DEFAULT = ROOT / "results/whole_change/cell_identity_r2"
PARENT = ROOT / "results/whole_change/cell_identity"
DEFAULT_AUDIT = ROOT / "results/whole_change/cell_identity_fit_audit_r2"
require, relative, path_of = core.require, core.relative, core.path_of


def require_bound(inputs, frozen, paths):
    for path in paths:
        path = Path(path).resolve()
        require(relative(path) in frozen["bindings"], "Missing required R2 input binding: " + relative(path))
        inputs.track(path, frozen["bindings"][relative(path)])


def verify_reuse(study, parent, frozen, parent_frozen, inputs):
    """Bind two generations without relabelling old completion markers."""
    require(frozen["schema"] == "cell_identity_numerical_r2_v1", "R2 freeze schema")
    require(parent == PARENT.resolve() and path_of(frozen["parent_study"]) == parent, "R2 parent identity")
    require(frozen["parent_freeze_sha256"] == inputs.hashes[str(parent / "freeze.json")], "R2 parent freeze binding")
    require(frozen["numerical_change"] == {"ftol_before": 1e-12, "ftol_after": 0.0}
            and frozen["partial_fit_warm_start"] is False and frozen["fresh_data_used"] is False
            and frozen["candidate"] == "cell_FC", "R2 fixed numerical scope")
    require(frozen["reused_directories"] == ["training", "observations"], "R2 reused-directory declaration")
    require(all(frozen["sources"].get(name) == sha for name, sha in parent_frozen["sources"].items()), "Changed or omitted original source")
    for name in ("manifest.json", "training.json", "target_complete.json"):
        parent_path = inputs.track(parent / name)
        inputs.track(study / name, inputs.hashes[str(parent_path)])
        require((study / name).read_bytes() == parent_path.read_bytes(), "R2 copied ledger differs: " + name)
    for name in ("training", "observations"):
        require((study / name).is_symlink() and (study / name).resolve() == (parent / name).resolve(), "R2 redirected reused arrays: " + name)
    require(frozen["manifest_sha256"] == inputs.hashes[str(study / "manifest.json")], "R2 manifest binding")
    base = ROOT / "docs/research/whole_change_2026-12-08/cell_identity_head.py"
    changed = ROOT / "docs/research/whole_change_2026-12-08/cell_identity_head_r2.py"
    before, after = inputs.track(base).read_bytes(), inputs.track(changed).read_bytes()
    needle = b'"ftol": 1e-12'
    require(before.count(needle) == 1 and after == before.replace(needle, b'"ftol": 0.0'), "R2 changed more than ftol")


def failure_and_synthetic_links(inputs, study, parent, frozen):
    failure_path = parent / "fit_failure.json"
    failure = inputs.json(failure_path)
    require(failure["status"] == "failed" and failure["error"] == "gradient_gate"
            and failure["completed_fits"] == failure["partial_predictions"] == []
            and failure["heldout_metrics_evaluated"] is False, "Original unevaluated failure changed")
    require(not (parent / "prediction_complete.json").exists() and not (parent / "evaluation_complete.json").exists()
            and not (parent / "evaluation").exists(), "R1 acquired forbidden completion or evaluation")
    require(not any(p.is_file() for p in (parent / "fits").rglob("*")), "R1 has a completed learned fit")
    inputs.verify(failure["artifacts"])
    actual = {relative(p) for name in ("fits", "group_moments", "predictions") for p in (parent / name).rglob("*") if p.is_file()}
    require(actual == set(failure["artifacts"]), "R1 partial-artifact inventory changed")
    run_path = path_of(frozen["failure_audit"])
    audited = inputs.json(run_path)
    require(audited["status"] == "passed" and Path(audited["study_absolute"]).resolve() == parent
            and audited["study_freeze_sha256"] == inputs.hashes[str(parent / "freeze.json")]
            and audited["failure_sha256"] == inputs.hashes[str(failure_path)]
            and audited["failure_independently_reproduced"] is True
            and audited["optimization_calls"] == 0 and audited["candidate_predictions_generated"] is False,
            "Original numerical failure lacks its bound independent PASS")
    require(all(audited["counts"][k] == 0 for k in ("completed_fits", "learned_prediction_paths", "heldout_metrics")), "Original failure was evaluated")
    for name, sha in audited["artifacts"].items():
        inputs.track(run_path.parent / name, sha)
    require_bound(inputs, frozen, [run_path.parent / name for name in audited["artifacts"]])
    synthetic_path = path_of(frozen["synthetic_fit"])
    synthetic = inputs.json(synthetic_path)
    require(synthetic["status"] == "passed" and synthetic["actual_data_read"] is False
            and synthetic["candidate_predictions_evaluated"] is False
            and synthetic["options"] == core.OPTIONS
            and [synthetic[k] for k in ("N", "d", "classes", "groups")] == [38567, 780, 24, 145]
            and np.isfinite(synthetic["grad_inf"]) and 0 <= synthetic["grad_inf"] <= 1e-6,
            "Fixed full-size synthetic validation")
    inputs.verify(synthetic["sources"])
    required_sources = [HERE / name for name in ("cell_identity_head.py", "cell_identity_head_r2.py",
                       "cell_identity_head_r2_synthetic_fit.py", "cell_identity_head_r2_synthetic_recipe.json")]
    require(all(synthetic["sources"].get(relative(p)) == core.digest(p) for p in required_sources), "Synthetic source coverage")
    inputs.track(HERE / "cell_identity_head_r2_synthetic_recipe.json", synthetic["recipe_sha256"])
    report = inputs.json(synthetic_path.parent / "fit.json", synthetic["fit_report_sha256"])["report"]
    arrays = inputs.archive(synthetic_path.parent / "fit_arrays.npz", synthetic["fit_arrays_sha256"])
    inputs.track(synthetic_path.parent / "generated_inputs.json", synthetic["generated_inputs_sha256"])
    require_bound(inputs, frozen, [synthetic_path.parent / name for name in ("fit.json", "fit_arrays.npz", "generated_inputs.json")])
    theta, gradient = arrays["theta"], np.asarray(report["gradient"], float)
    require(report["accepted"] is True and report["optimizer_success"] is True and report["initialization"] == "zeros"
            and report["options"] == core.OPTIONS and report["backend"] == "torch"
            and report["accept_grad_inf"] == 1e-6 and theta.shape == gradient.shape == (synthetic["rank"] + 1, 24)
            and np.isfinite(theta).all() and np.isfinite(gradient).all() and np.isfinite(report["objective"])
            and np.array_equal(theta, np.asarray(report["candidate_theta"], float))
            and report["grad_inf"] == synthetic["grad_inf"] == float(np.max(np.abs(gradient))), "Synthetic fit report does not verify")
    return {"failure_audit": {"path": relative(run_path), "sha256": inputs.hashes[str(run_path)],
                               "failure_sha256": audited["failure_sha256"], "optimization_calls": 0,
                               "learned_predictions": 0, "heldout_metrics": 0},
            "synthetic_validation": {"path": relative(synthetic_path), "sha256": inputs.hashes[str(synthetic_path)],
                                     "recipe_sha256": synthetic["recipe_sha256"], "grad_inf": synthetic["grad_inf"]},
            "R1_failure_is_not_a_recognition_result": True}


def exact_output_inventory(study, manifest, ledger, prediction, evaluation):
    records = manifest["records"]
    by_id = {r["id"]: r for r in records}
    groups = sorted({r["fit_group"] for r in records})
    require(len(records) == len(by_id) == 418 and len(groups) == 145
            and sum(r["event_count"] for r in records) == 38567, "Natural fixed inventory")
    require(Counter(r["dataset"] for r in records) == {"klangio": 162, "idmt": 256}, "Natural dataset inventory")
    for group in groups:
        members = [r for r in records if r["fit_group"] == group]
        require(all(group == r["dataset"] + ":" + r["source_group"] for r in members), "Canonical group")
        if group.startswith("klangio:"):
            require(len(members) == 2 and {r["channel"] for r in members} == {"line", "phone"}, "Klangio pair exclusion")
        else:
            require(len(members) == 4 and {(r["channel"], r["tempo"]) for r in members}
                    == {(c, t) for c in ("acoustic_mic", "ibanez") for t in ("slow", "fast")}, "IDMT complete piece exclusion")
    require(ledger["methods"] == list(core.METHODS) and ledger["candidate"] == "cell_FC" and ledger["expected_fits"] == 870, "Same six-head design")
    require({g["group"]: g["members"] for g in ledger["groups"]}
            == {g: sorted(r["id"] for r in records if r["fit_group"] == g) for g in groups}, "Prepared source groups")
    fits = prediction["fits"]
    require(len(fits) == 870 and {(r["heldout_group"], r["method"]) for r in fits} == {(g, m) for g in groups for m in core.METHODS}, "All distinct R2 fits")
    learned = prediction["records"]
    require(len(learned) == 2508 and {(r["id"], r["method"]) for r in learned} == {(i, m) for i in by_id for m in core.METHODS}, "All distinct R2 predictions")
    for key, expected in {"record_count": 418, "method_rows": 2508, "fit_count": 870, "baseline_rows": 836}.items():
        require(prediction[key] == expected, "R2 prediction count " + key)
    require(evaluation["records"] == 418 and evaluation["method_rows"] == 3344, "All eight R2 outputs evaluated")
    files = {relative(study / "group_moments" / (v + ".npz")) for v in core.VIEWS}
    for n, _ in enumerate(groups):
        for method in core.METHODS:
            files.update(relative(study / "fits" / f"group_{n:03d}" / method / f) for f in ("fit.json", "arrays.npz"))
    for identifier in by_id:
        files.update(relative(study / "predictions" / identifier / (m + suffix))
                     for m in core.METHODS for suffix in (".csv", ".npz"))
        files.update(relative(study / "predictions" / identifier / (m + ".csv")) for m in core.BASELINES)
    actual = {relative(p) for folder in ("fits", "group_moments", "predictions") for p in (study / folder).rglob("*") if p.is_file()}
    require(files == set(prediction["artifacts"]) == actual, "R2-only complete prediction artifact inventory")
    eval_files = {relative(study / "evaluation" / "records" / (i + ".json")) for i in by_id}
    eval_files.update(relative(study / "evaluation" / f) for f in ("per_record.json", "summaries.json"))
    require(eval_files == set(evaluation["artifacts"]) == {relative(p) for p in (study / "evaluation").rglob("*") if p.is_file()}, "R2-only evaluation inventory")


def load_completed(inputs, study, observation_audit):
    frozen = inputs.json(study / "freeze.json")
    require(frozen["schema"] == "cell_identity_numerical_r2_v1", "Wrong numerical generation")
    parent = path_of(frozen["parent_study"])
    parent_frozen = inputs.json(parent / "freeze.json", frozen["parent_freeze_sha256"])
    inputs.verify(frozen["sources"])
    inputs.verify(frozen["bindings"])
    for name, sha in frozen["sources"].items():
        inputs.track(study / "source_snapshot" / name, sha)
    inputs.track(path_of(frozen["protocol"]), frozen["protocol_sha256"])
    verify_reuse(study, parent, frozen, parent_frozen, inputs)
    manifest = inputs.json(study / "manifest.json", frozen["manifest_sha256"])
    ledger = inputs.json(study / "training.json")
    target = inputs.json(study / "target_complete.json")
    parent_target = inputs.json(parent / "target_complete.json")
    require(target["status"] == "complete" and target["freeze_sha256"] == inputs.hashes[str(parent / "freeze.json")], "Reused target marker must remain R1-bound")
    require(frozen["fits_expected"] == ledger["expected_fits"], "Frozen fit count")
    require(path_of(frozen["observation_audit"]) == observation_audit / "run.json", "Observation audit identity")
    upstream = core.upstream_pass(inputs, observation_audit, parent, parent_frozen, parent_target)
    inputs.verify(target["artifacts"])
    inputs.verify(target["inputs"])
    observations = inputs.json(parent / "observations_complete.json")
    required = [parent / name for name in ("freeze.json", "manifest.json", "target_complete.json", "training.json",
                                           "observations_complete.json", "fit_failure.json")]
    required += [path_of(frozen[key]) for key in ("failure_audit", "observation_audit", "synthetic_fit", "test_record")]
    require_bound(inputs, frozen, required)
    for marker in (target, observations):
        require(all(frozen["bindings"].get(name) == sha for name, sha in marker["artifacts"].items()), "R2 omitted a reused artifact binding")
    history = failure_and_synthetic_links(inputs, study, parent, frozen)
    tests = inputs.json(path_of(frozen["test_record"]))
    require(tests["status"] == "passed" and tests["sources"] == frozen["sources"] and tests["sources_unchanged"] is True
            and tests["passed"] > 0 and tests["failures"] == tests["errors"] == 0, "R2 pre-execution tests")
    prediction = inputs.json(study / "prediction_complete.json")
    evaluation = inputs.json(study / "evaluation_complete.json")
    own_sha = inputs.hashes[str(study / "freeze.json")]
    require(not (study / "fit_failure.json").exists(), "Failed R2 cannot pass the complete-result audit")
    for marker in (prediction, evaluation):
        require(marker["status"] == "complete" and marker["freeze_sha256"] == own_sha, "New outputs must be R2-bound")
        inputs.verify(marker["artifacts"])
    require(prediction["target_complete_sha256"] == inputs.hashes[str(study / "target_complete.json")]
            and evaluation["prediction_complete_sha256"] == inputs.hashes[str(study / "prediction_complete.json")], "Cross-stage R2 marker bindings")
    require(prediction["heldout_metrics_evaluated"] is False and prediction["backend"] == "torch"
            and prediction["candidate"] == evaluation["candidate"] == "cell_FC" and evaluation["new_method_promoted"] is False,
            "All-output barrier/fixed candidate")
    exact_output_inventory(study, manifest, ledger, prediction, evaluation)
    return {"parent": parent, "frozen": frozen, "parent_frozen": parent_frozen, "manifest": manifest,
            "ledger": ledger, "target": target, "prediction": prediction, "evaluation": evaluation,
            "observation_audit": upstream, "history": history}


def cost_inventory(inputs, study, parent, context, fit_checks, own_output):
    phases = {"R1_" + name: (parent.parent / (parent.name + "_" + name + "_time.txt"), 0)
              for name in ("prepare", "extract", "observe", "attach_targets")}
    phases["R1_failed_fit_predict"] = (parent.parent / (parent.name + "_fit_predict_time.txt"), 1)
    phases.update({"R2_" + name: (study.parent / (study.name + "_" + name + "_time.txt"), 0)
                   for name in ("prepare", "fit_predict", "evaluate")})
    for name in ("observation_audit", "failure_audit"):
        phases["R1_" + name] = (parent.parent / (parent.name + "_" + name + "_time.txt"), 0)
    require(len({p.resolve() for p, _ in phases.values()}) == len(phases), "One process timer assigned to multiple stages")
    reports = {}
    for name, (path, status) in phases.items():
        require(path.is_file(), "Missing required two-generation process cost: " + name)
        parsed = core.parse_process(inputs.track(path).read_text())
        require(parsed["exit_status"] == status, "Wrong process exit status: " + name)
        reports[name] = {"path": relative(path), "sha256": inputs.hashes[str(path.resolve())], **parsed}
    extra = []
    own_timer = own_output.parent / (own_output.name + "_time.txt")
    known = {p.resolve() for p, _ in phases.values()} | {own_timer.resolve()}
    for path in sorted(parent.parent.glob(parent.name + "*_time.txt")):
        if path.resolve() in known:
            continue
        inputs.track(path)
        row = {"path": relative(path), "sha256": inputs.hashes[str(path.resolve())]}
        try:
            row.update(core.parse_process(path.read_text(), require_complete=False))
        except Exception as error:
            row.update(parse_error=str(error), complete_cpu_wall_rss_exit=False)
        extra.append(row)
    for path in sorted(parent.parent.glob(parent.name + "*.log")):
        inputs.track(path)
    failure = inputs.json(parent / "fit_failure.json")
    prior = {name: inputs.json(parent / filename).get("costs", {}) for name, filename in
             (("extract", "extraction_complete.json"), ("observe", "observations_complete.json"), ("attach_targets", "target_complete.json"))}
    return {"scope": "This two-attempt fixed-cell workflow and recorded same-prefix preparation/audit costs; not total historical research or deployed audio-to-interval cost.",
        "required_process_reports": reports, "required_two_generation_process_coverage_complete": True,
        "reported_required_process_wall_sum_seconds": sum(r["elapsed_seconds"] for r in reports.values()),
        "sum_is_not_end_to_end_elapsed_time": True, "supplementary_process_reports": extra,
        "R1_reused_stage_internal_costs": prior,
        "R1_failure_internal_costs": {"wall_seconds": failure["elapsed_seconds"], "completed_phases": failure["phases_seconds"],
                                      "solver_seconds": failure["numerical_report"]["fit_seconds"]},
        "R2_internal_costs": {"prepare_seconds_before_freeze": context["frozen"]["prepare_seconds_before_freeze"],
                              "fit_predict": context["prediction"]["costs"], "evaluate": context["evaluation"]["costs"]},
        "nested_R2_fit_seconds_sum": sum(r["fit_seconds_reported"] for r in fit_checks),
        "own_process_timer_published_after_exit": relative(own_timer),
        "R1_evaluation_or_R2_feature_extraction_imputed": False, "historical_research_cost_complete": False,
        "original_cached_chroma_extraction_included": False,
        "accounting": "The eight producer stages and two prerequisite audits have distinct complete timers. Nested phase costs are not added again; process wall sums can include overlapping tasks. Earlier synthetic records can lack CPU fields and remain explicitly partial. The current audit's outer timer is available only after exit. R1's numerical failure produced no recognition result."}


def audit(study, observation_audit, output, *, backend="torch"):
    started = time.perf_counter()
    study, observation_audit, output = (Path(p).resolve() for p in (study, observation_audit, output))
    output.mkdir(parents=True, exist_ok=False)
    inputs = core.Inputs()
    source_files = [Path(__file__), BASE_PATH, ROOT / "tests/test_cell_identity_fit_audit_r2.py"]
    sources = {relative(p): core.digest(p) for p in source_files}
    for path in source_files:
        shutil.copy2(path, output / path.name)
    phase = "two_generation_binding"
    try:
        with threadpool_limits(limits=1):
            context = load_completed(inputs, study, observation_audit)
            validation_seconds = time.perf_counter() - started
            phase = "independent_R2_fits"
            data, fits, moments, models, phases = core.audit_fits(inputs, study, context["manifest"], context["ledger"], context["prediction"], backend)
            phase = "independent_R2_predictions_and_metrics"
            rows, predictions, summaries, evaluation_seconds = core.audit_predictions_evaluation(
                inputs, study, context["manifest"], context["parent_frozen"], context["ledger"], context["prediction"], data, models)
            phase = "complete_two_generation_costs"
            costs = cost_inventory(inputs, study, context["parent"], context, fits, output)
        for name, value in (("fits.json", fits), ("group_moments.json", moments), ("predictions.json", predictions),
                            ("per_record.json", rows), ("summaries.json", summaries), ("costs.json", costs), ("input_hashes.json", inputs.hashes)):
            core.save(output / name, value)
        versions = {name: importlib.metadata.version(name) for name in ("numpy", "scipy", "mir_eval", "threadpoolctl")}
        if backend == "torch":
            import torch
            versions.update(torch=torch.__version__, cuda=torch.version.cuda, device=torch.cuda.get_device_name())
        result = {"schema": "cell_identity_fit_audit_r2_v1", "status": "passed", "study_absolute": str(study),
            "study_freeze_sha256": inputs.hashes[str(study / "freeze.json")],
            "parent_freeze_sha256": inputs.hashes[str(context["parent"] / "freeze.json")],
            "observation_audit": context["observation_audit"], "history": context["history"],
            "sources": sources, "versions": versions, "independent_gradient_backend": backend,
            "numerical_options": core.OPTIONS, "model_gradient_gate": core.MODEL_GRADIENT_GATE,
            "counts": {"records": len(context["manifest"]["records"]), "groups": len(context["manifest"]["groups"]),
                       "events": len(data["targets"]), "fits": len(fits), "learned_prediction_rows": len(context["prediction"]["records"]),
                       "metric_rows": len(rows), "zero_full_support_records": sum(r["metrics"]["scoreable_seconds"] == 0 for r in rows if r["method"] == "joint_model")},
            "maxima": {key: max(r[key] for r in fits) for key in ("objective_abs_difference", "gradient_max_abs_difference",
                "independent_gradient_inf", "saved_cpu_gradient_inf", "independent_whitened_covariance_max_abs_error",
                "eigen_residual_max_abs", "orthogonality_max_abs")},
            "candidate_contrasts": summaries["predeclared_candidate_contrasts"],
            "tolerances": {"general_atol": core.RECALC_ATOL, "general_rtol": core.RECALC_RTOL,
                           "objective_gradient_atol": core.OBJECTIVE_GRADIENT_ATOL, "model_gate_not_relaxed": True},
            "costs": {"validation_seconds": validation_seconds, **phases, "evaluation_reconstruction_seconds": evaluation_seconds,
                      "input_hashing_seconds_nested": inputs.hash_seconds, "input_bytes_hashed": inputs.bytes_hashed,
                      "internal_seconds_before_run_write": time.perf_counter()-started,
                      "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss},
            "artifacts": {p.name: core.digest(p) for p in output.iterdir() if p.is_file()},
            "scope": "Completed R2 numerical and output verification, not a scientific-success claim. Independent fit kernels do not call the producer objective, optimizer or summarizer. R1 feature validation and failure remain separately identified; no new fit or neural forward is run."}
        require({relative(p): core.digest(p) for p in source_files} == sources, "Auditor sources changed during execution")
        core.save(output / "run.json", result)
        return result
    except Exception as error:
        if not (output / "input_hashes.json").exists():
            core.save(output / "input_hashes.json", inputs.hashes)
        core.save(output / "run.json", {"schema": "cell_identity_fit_audit_r2_v1", "status": "failed", "phase": phase,
            "study_absolute": str(study), "sources": sources, "error_type": type(error).__name__, "error": str(error),
            "traceback": traceback.format_exc(), "internal_seconds": time.perf_counter()-started,
            "input_hashes_sha256": core.digest(output / "input_hashes.json"), "prior_attempt_overwritten": False})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=DEFAULT)
    parser.add_argument("--observation-audit", type=Path, default=ROOT / "results/whole_change/cell_identity_observation_audit")
    parser.add_argument("--output", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--gradient-backend", choices=("numpy", "torch"), default="torch")
    args = parser.parse_args()
    result = audit(args.study, args.observation_audit, args.output, backend=args.gradient_backend)
    print(json.dumps({key: result[key] for key in ("status", "counts", "maxima", "candidate_contrasts")}, indent=2))


if __name__ == "__main__":
    main()
