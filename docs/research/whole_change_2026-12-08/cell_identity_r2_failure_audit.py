"""Audit a rejected R2 numerical candidate; never inspect learned predictions."""
from __future__ import annotations

import argparse
from collections import Counter
import importlib.metadata
import json
from pathlib import Path
import resource
import shutil
import sys
import time
import traceback

import numpy as np
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT), str(HERE)]
import cell_identity_fit_audit_r2 as provenance
import cell_identity_head_r2 as frozen_head

core = provenance.core
DEFAULT = ROOT / "results/whole_change/cell_identity_r2"
DEFAULT_OUTPUT = ROOT / "results/whole_change/cell_identity_r2_failure_audit"


def check_partial_inventory(study, failure, records):
    require = core.require
    groups = sorted({r["fit_group"] for r in records})
    require(len(groups) >= 2, "Missing source groups")
    require(failure["status"] == "failed" and failure["error_type"] == "NumericalFitError"
            and failure["error"] == "optimizer_failure" and failure["heldout_metrics_evaluated"] is False,
            "Different or evaluated failure")
    current = {"fit_id": "group_001/point_FC", "heldout_group": groups[1], "method": "point_FC"}
    require(failure["current"] == current, "Unexpected failed fit identity")
    sequence = [(group, method) for group in groups for method in core.METHODS]
    prefix = sequence[:sequence.index((groups[1], "point_FC"))]
    completed = failure["completed_fits"]
    require([(row["heldout_group"], row["method"]) for row in completed] == prefix, "Accepted fit prefix is incomplete or reordered")
    require(not any((study / name).exists() for name in ("prediction_complete.json", "evaluation_complete.json", "evaluation")),
            "Partial failure must not have completed predictions or evaluation")
    expected = {core.relative(study / "group_moments" / (view + ".npz")) for view in core.VIEWS}
    expected.update(core.relative(study / "predictions" / record["id"] / (method + ".csv"))
                    for record in records for method in core.BASELINES)
    by_fit = {}
    for row in completed:
        fid = f"group_{groups.index(row['heldout_group']):03d}/{row['method']}"
        report = study / "fits" / fid / "fit.json"
        require(row["fit_id"] == fid and row["report"] == core.relative(report), "Accepted report ownership")
        expected.update(core.relative(report.parent / name) for name in ("fit.json", "arrays.npz"))
        by_fit[row["heldout_group"], row["method"]] = row
    predicted = failure["partial_predictions"]
    expected_pairs = {(record["id"], method) for group, method in prefix for record in records if record["fit_group"] == group}
    require(len(predicted) == len(expected_pairs) and {(r["id"], r["method"]) for r in predicted} == expected_pairs,
            "Partial prediction inventory does not match the accepted prefix")
    record_groups = {r["id"]: r["fit_group"] for r in records}
    for row in predicted:
        group = record_groups[row["id"]]
        fit = by_fit[group, row["method"]]
        folder = study / "predictions" / row["id"]
        require(row["heldout_group"] == group and row["fit_id"] == fit["fit_id"] and row["fit_report"] == fit["report"],
                "Partial prediction group or model ownership")
        require(row["archive"] == core.relative(folder / (row["method"] + ".npz"))
                and row["intervals"] == core.relative(folder / (row["method"] + ".csv")), "Partial prediction file ownership")
        expected.update((row["archive"], row["intervals"]))
    actual_paths = [p for folder in ("fits", "group_moments", "predictions") for p in (study / folder).rglob("*") if p.is_file()]
    require(all(p.resolve().is_relative_to(study) for p in actual_paths), "Partial outputs redirected outside R2")
    require(expected == set(failure["artifacts"]) == {core.relative(p) for p in actual_paths}, "Partial artifact directory/ledger mismatch")
    return groups, prefix


def restore_basis(moment, training, columns):
    """Restore actual producer coordinates; covariance verification is separate."""
    statistics = {str(group): {"mean": moment["mean"][i], "cov": moment["cov"][i],
        "T": float(moment["T"][i]), "rows": int(moment["rows"][i])} for i, group in enumerate(moment["group_names"])}
    block = frozen_head.subset_group_statistics(statistics, np.arange(780)[columns])
    return frozen_head.prepare_whitener(block, training)


def diagnose_candidate(x, targets, group_ids, training, basis, report):
    require = core.require
    require(report["accepted"] is False and report["optimizer_success"] is False
            and report["optimizer_status"] == 2 and report["failure_kind"] == "optimizer_failure"
            and report["message"].startswith("ABNORMAL"), "Failure flag/status does not match the preserved rejection")
    require(report["training_groups"] == basis["training_groups"] == training, "Failed fit contains a wrong or held-out group")
    require(report["backend"] == "torch" and report["initialization"] == "zeros"
            and report["options"] == core.OPTIONS and report["accept_grad_inf"] == 1e-6, "Frozen R2 numerical rule changed")
    theta, saved_gradient = np.asarray(report["candidate_theta"], float), np.asarray(report["gradient"], float)
    require(theta.shape == saved_gradient.shape == (basis["rank"] + 1, 24) and report["shape"] == list(theta.shape)
            and np.isfinite(theta).all() and np.isfinite(saved_gradient).all(), "Failed candidate shape/finiteness")
    weights, support = core.independent_targets(targets, group_ids, training)
    core.same(report["group_support_seconds"], support, "Independent failed-fit denominators")
    require(report["positive_support_groups"] == sum(v > 0 for v in support.values())
            and report["zero_support_groups"] == sum(v == 0 for v in support.values()), "Zero-reference group accounting")
    loss, gradient = core.independent_loss_gradient(x, basis["mean"], basis["U"], basis["eigenvalues"], theta, weights, "numpy")
    loss_delta = core.close(loss, report["objective"], "Failed objective", atol=1e-9, rtol=0.)
    gradient_delta = core.close(gradient, saved_gradient, "Failed full gradient", atol=1e-9, rtol=0.)
    residual = float(np.max(np.abs(gradient)))
    require(report["grad_inf"] == float(np.max(np.abs(saved_gradient))) <= 1e-6 and residual <= 1e-6,
            "The reported sub-gate gradient does not independently reproduce")
    core.close(report["initial_objective"], sum(v > 0 for v in support.values()) * np.log(24), "Zero-start objective", atol=1e-9, rtol=0.)
    core.close(report["parameter_error_l2_bound"], np.linalg.norm(saved_gradient), "Reported gradient bound", atol=1e-15, rtol=1e-10)
    core.close(report["objective_gap_bound"], .5*np.sum(saved_gradient**2), "Reported objective bound", atol=1e-20, rtol=1e-10)
    require(np.isfinite([report["optimizer_objective"], report["backend_objective_abs_difference"],
                         report["backend_gradient_max_abs_difference"]]).all(), "Backend/optimizer finite values")
    coverage = []
    for c, label in enumerate(core.LABELS[:24]):
        positive = [g for g in training if targets[np.asarray(group_ids) == g, c].sum() > 0]
        coverage.append({"label": label, "training_support_seconds": float(targets[:, c].sum()),
                         "positive_training_groups": len(positive), "supporting_groups": positive})
    require(all(row["training_support_seconds"] > 0 for row in coverage), "A training class is absent")
    return {"independent_objective": loss, "saved_cpu_objective": report["objective"], "objective_abs_difference": loss_delta,
        "independent_gradient_inf": residual, "saved_cpu_gradient_inf": report["grad_inf"], "gradient_max_abs_difference": gradient_delta,
        "gradient_condition_passes": True, "optimizer_success_condition_passes": False, "combined_acceptance_passes": False,
        "unchanged_gradient_gate": 1e-6, "iterations": report["iterations"], "evaluations": report["evaluations"],
        "optimizer_status": report["optimizer_status"], "optimizer_message": report["message"],
        "saved_gpu_cpu_gradient_max_abs_difference": report["backend_gradient_max_abs_difference"],
        "saved_gpu_cpu_objective_abs_difference": report["backend_objective_abs_difference"],
        "original_gpu_vector_not_saved": True, "gpu_recomputation_performed": False,
        "training_class_coverage": coverage,
        "interpretation": "The candidate independently satisfies the gradient part of the fixed gate but is rejected because optimizer success is also required. The ABNORMAL status does not identify the underlying line-search cause; no iteration/line-search trace was saved, and no optimization was repeated."}


def accepted_numerical_summaries(inputs, study, failure, groups, records, targets, group_ids):
    result = []
    for row in failure["completed_fits"]:
        report = inputs.json(core.path_of(row["report"]), row["report_sha256"])
        n = report["fit_report"]
        heldout = row["heldout_group"]
        training = [g for g in groups if g != heldout]
        require = core.require
        require(report["training_groups"] == n["training_groups"] == report["whitener_metadata"]["training_groups"] == training,
                "Accepted fit group exclusion")
        require(report["training_record_ids"] == sorted(r["id"] for r in records if r["fit_group"] != heldout)
                and sorted(report["heldout_record_ids"]) == sorted(r["id"] for r in records if r["fit_group"] == heldout), "Accepted fit file exclusion")
        require(report["method"] == row["method"] and report["fit_id"] == row["fit_id"] and report["heldout_group"] == heldout,
                "Accepted fit identity")
        theta, gradient = np.asarray(n["candidate_theta"], float), np.asarray(n["gradient"], float)
        require(theta.shape == gradient.shape == tuple(n["shape"]) == (report["whitener_metadata"]["rank"] + 1, 24)
                and np.isfinite(theta).all() and np.isfinite(gradient).all()
                and np.isfinite([n["objective"], n["fit_seconds"], n["backend_gradient_max_abs_difference"]]).all()
                and n["fit_seconds"] >= 0, "Accepted numerical arrays")
        require(n["accepted"] is True and n["optimizer_success"] is True and n["options"] == core.OPTIONS
                and n["initialization"] == "zeros" and n["backend"] == report["fixed_backend"] == "torch"
                and n["accept_grad_inf"] == 1e-6 and n["grad_inf"] == float(np.max(np.abs(gradient))) <= 1e-6,
                "Accepted fit does not satisfy fixed numerical gates")
        support = {g: float(targets[group_ids == g].sum()) for g in training}
        core.same(n["group_support_seconds"], support, "Accepted target denominators")
        require(report["training_rows"] == int(np.count_nonzero(group_ids != heldout))
                and report["heldout_rows"] == int(np.count_nonzero(group_ids == heldout)), "Accepted row exclusion")
        expected_array = study / "fits" / row["fit_id"] / "arrays.npz"
        require(report["arrays"] == core.relative(expected_array), "Accepted array ownership")
        inputs.track(expected_array, report["arrays_sha256"])
        require(report["target_complete_sha256"] == inputs.hashes[str(study / "target_complete.json")], "Accepted target marker binding")
        result.append({"fit_id": row["fit_id"], "heldout_group": heldout, "method": row["method"],
            "rank": report["whitener_metadata"]["rank"], "optimizer_success": True, "accepted": True,
            "objective_reported": n["objective"], "saved_gradient_inf_rechecked": n["grad_inf"],
            "iterations": n["iterations"], "evaluations": n["evaluations"], "optimizer_message": n["message"],
            "backend_gradient_max_abs_difference_reported": n["backend_gradient_max_abs_difference"],
            "fit_seconds_reported": n["fit_seconds"], "scope": "Accepted numerical report and group exclusion checked; no held-out prediction content or quality read."})
    return result


def audit(study, observation_audit, output):
    started = time.perf_counter()
    study, observation_audit, output = (Path(p).resolve() for p in (study, observation_audit, output))
    output.mkdir(parents=True, exist_ok=False)
    inputs = core.Inputs()
    source_files = [Path(__file__), HERE / "cell_identity_fit_audit.py", HERE / "cell_identity_fit_audit_r2.py",
                    ROOT / "tests/test_cell_identity_r2_failure_audit.py"]
    sources = {core.relative(p): core.digest(p) for p in source_files}
    for p in source_files:
        shutil.copy2(p, output / p.name)
    phase = "binding"
    try:
        with threadpool_limits(limits=1):
            frozen = inputs.json(study / "freeze.json")
            parent = core.path_of(frozen["parent_study"])
            parent_frozen = inputs.json(parent / "freeze.json", frozen["parent_freeze_sha256"])
            inputs.verify(frozen["sources"]); inputs.verify(frozen["bindings"])
            inputs.verify(parent_frozen["inputs"])
            for name, sha in frozen["sources"].items(): inputs.track(study / "source_snapshot" / name, sha)
            provenance.verify_reuse(study, parent, frozen, parent_frozen, inputs)
            manifest = inputs.json(study / "manifest.json", frozen["manifest_sha256"])
            target_marker = inputs.json(study / "target_complete.json")
            parent_target = inputs.json(parent / "target_complete.json")
            upstream = core.upstream_pass(inputs, observation_audit, parent, parent_frozen, parent_target)
            history = provenance.failure_and_synthetic_links(inputs, study, parent, frozen)
            core.require(target_marker["status"] == "complete" and target_marker["freeze_sha256"] == frozen["parent_freeze_sha256"], "Reused target generation")
            inputs.verify(target_marker["artifacts"]); inputs.verify(target_marker["inputs"])
            core.require(np.__version__ == frozen["versions"]["numpy"], "Use the original NumPy version to restore the actual basis")
            failure = inputs.json(study / "fit_failure.json")
            records = manifest["records"]
            core.require(len(records) == 418 and len({r["id"] for r in records}) == 418
                         and Counter(r["dataset"] for r in records) == {"klangio": 162, "idmt": 256}, "Full natural inventory")
            groups, prefix = check_partial_inventory(study, failure, records)
            core.require(len(groups) == 145 and len(prefix) == 8 and len(failure["partial_predictions"]) == 32, "Exact R2 stopping inventory")
            inputs.verify(failure["artifacts"])
            # Hash-equality to the unevaluated R1 baselines, without reading CSV contents.
            old_failure = inputs.json(parent / "fit_failure.json")
            for r in records:
                for m in core.BASELINES:
                    old_path = parent / "predictions" / r["id"] / (m + ".csv")
                    inputs.track(study / "predictions" / r["id"] / (m + ".csv"), old_failure["artifacts"][core.relative(old_path)])
            phase = "training_moments"
            data = {name: np.load(inputs.track(study / "training" / (name + ".npy")), allow_pickle=False)
                    for name in ("point", "cell", "targets", "cell_seconds", "group_ids")}
            core.require(data["targets"].shape == (38567, 24) and data["group_ids"].shape == data["cell_seconds"].shape == (38567,), "Training dimensions")
            ledger = inputs.json(study / "training.json")
            cursor = 0; by_id = {r["id"]: r for r in records}
            for r in ledger["records"]:
                record = by_id[r["id"]]
                core.require(r["lo"] == cursor and r["hi"] == cursor + record["event_count"]
                             and np.all(data["group_ids"][r["lo"]:r["hi"]] == record["fit_group"]), "Training row/group ownership")
                cursor = r["hi"]
            core.require(cursor == 38567 and set(data["group_ids"]) == set(groups), "All training rows/source groups")
            saved_moments, statistics, checks = {}, {}, []
            for view in core.VIEWS:
                core.require(data[view].shape == (38567, 780), "Fixed point/cell input columns")
                statistics[view] = core.independent_group_moments(data[view], data["cell_seconds"], data["group_ids"])
                saved_moments[view] = inputs.archive(study / "group_moments" / (view + ".npz"))
                saved = saved_moments[view]
                core.require(list(saved["group_names"]) == groups, "Group moment order")
                for i, group in enumerate(groups):
                    fresh = statistics[view][group]
                    core.require(int(saved["rows"][i]) == fresh["rows"], "Moment row count")
                    checks.append({"view": view, "group": group,
                        "mean_max_abs_difference": core.close(saved["mean"][i], fresh["mean"], "Independent group mean"),
                        "covariance_max_abs_difference": core.close(saved["cov"][i], fresh["cov"], "Independent group covariance"),
                        "time_max_abs_difference": core.close(saved["T"][i], fresh["T"], "Independent group time")})
            phase = "failed_candidate_reconstruction"
            heldout = failure["current"]["heldout_group"]
            training = [g for g in groups if g != heldout]
            mask = data["group_ids"] != heldout
            basis = restore_basis(saved_moments["point"], training, slice(0, 780))
            mean, covariance, spectrum, tolerance = core.independent_training_geometry(statistics["point"], training, slice(0, 780))
            geometry = core.verify_geometry(basis, mean, covariance, spectrum, tolerance)
            numbers = diagnose_candidate(data["point"][mask], data["targets"][mask], data["group_ids"][mask], training, basis, failure["numerical_report"])
            phase = "accepted_numerical_reports_only"
            accepted = accepted_numerical_summaries(inputs, study, failure, groups, records, data["targets"], data["group_ids"])
            phase = "costs"
            times = {}
            for label, folder, name, expected_exit in (("R1_failed_fit", parent, "fit_predict", 1),
                    ("R2_prepare", study, "prepare", 0), ("R2_failed_fit", study, "fit_predict", 1)):
                path = folder.parent / (folder.name + "_" + name + "_time.txt")
                report = core.parse_process(inputs.track(path).read_text())
                core.require(report["exit_status"] == expected_exit, "Process status differs from failed-attempt history")
                times[label] = {"path": core.relative(path), **report}
            console = study.parent / (study.name + "_fit_predict.log")
            if console.exists(): inputs.track(console)
            costs = {"processes": times, "R2_failed_internal_seconds": failure["elapsed_seconds"],
                     "R2_completed_phases_seconds": failure["phases_seconds"],
                     "R2_failing_fit_seconds": failure["numerical_report"]["fit_seconds"],
                     "accepted_fit_seconds_sum_nested": sum(r["fit_seconds_reported"] for r in accepted),
                     "scope": "R1 and R2 failed fit attempts plus R2 preparation; nested phases are not added to process wall. Prior extraction and observation/target audit remain linked separately. This audit's outer timer is published after exit; no total historical or deployment-cost completeness claim.",
                     "global_research_cost_complete": False}
        for name, value in (("numbers.json", {**numbers, "geometry": geometry}), ("accepted_fits.json", accepted),
                            ("group_moments.json", checks), ("costs.json", costs), ("input_hashes.json", inputs.hashes)):
            core.save(output / name, value)
        result = {"schema": "cell_identity_r2_failure_audit_v1", "status": "passed", "study_absolute": str(study),
            "study_freeze_sha256": inputs.hashes[str(study / "freeze.json")], "failure_sha256": inputs.hashes[str(study / "fit_failure.json")],
            "observation_audit": upstream, "history": history, "sources": sources,
            "versions": {name: importlib.metadata.version(name) for name in ("numpy", "scipy", "threadpoolctl")},
            "counts": {"records": 418, "groups": 145, "events": 38567, "training_groups": len(training),
                       "training_records": sum(r["fit_group"] != heldout for r in records), "heldout_records": sum(r["fit_group"] == heldout for r in records),
                       "accepted_fits": len(accepted), "completed_fits": len(accepted),
                       "learned_prediction_paths": len(failure["partial_predictions"]), "heldout_metrics": 0,
                       "partial_record_predictions_hashed_only": len(failure["partial_predictions"]),
                       "baselines_hash_equal_to_R1": 836, "partial_artifacts": len(failure["artifacts"]), "verified_hashes": len(inputs.hashes)},
            "heldout_group": heldout, "independent_gradient_inf": numbers["independent_gradient_inf"],
            "gradient_max_abs_difference": numbers["gradient_max_abs_difference"],
            "gradient_condition_passes": True, "optimizer_success_condition_passes": False, "combined_acceptance_passes": False,
            "optimization_calls": 0, "neural_forward_calls": 0, "heldout_prediction_contents_read": False,
            "heldout_metrics_computed": False, "candidate_predictions_generated": False,
            "basis_restoration": "Exact frozen R2 subset_group_statistics/prepare_whitener procedure on saved point group moments, not an independent alternative basis. Moments, weights, objective and complete final gradient are independently rebuilt.",
            "cause_scope": "ABNORMAL optimizer status is preserved. Its underlying cause is not identified by this audit; small final gradient does not retroactively satisfy the separately required optimizer-success flag.",
            "artifacts": {p.name: core.digest(p) for p in output.iterdir() if p.is_file()},
            "costs": {"internal_seconds_before_run_write": time.perf_counter()-started, "input_hashing_seconds_nested": inputs.hash_seconds,
                      "bytes_hashed": inputs.bytes_hashed, "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}}
        core.require({core.relative(p): core.digest(p) for p in source_files} == sources, "Audit source changed during execution")
        core.save(output / "run.json", result)
        return result
    except Exception as error:
        if not (output / "input_hashes.json").exists(): core.save(output / "input_hashes.json", inputs.hashes)
        core.save(output / "run.json", {"schema": "cell_identity_r2_failure_audit_v1", "status": "failed", "phase": phase,
            "study_absolute": str(study), "sources": sources, "error_type": type(error).__name__, "error": str(error),
            "traceback": traceback.format_exc(), "internal_seconds": time.perf_counter()-started, "prior_attempt_overwritten": False})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=DEFAULT)
    parser.add_argument("--observation-audit", type=Path, default=ROOT / "results/whole_change/cell_identity_observation_audit")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    result = audit(args.study, args.observation_audit, args.output)
    print(json.dumps({key: result[key] for key in ("status", "counts", "independent_gradient_inf", "gradient_max_abs_difference",
                                                   "gradient_condition_passes", "optimizer_success_condition_passes")}, indent=2))


if __name__ == "__main__":
    main()
