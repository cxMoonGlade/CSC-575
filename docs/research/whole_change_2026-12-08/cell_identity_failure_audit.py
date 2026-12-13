"""Audit the preserved first-fit numerical failure without optimizing or predicting."""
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
import cell_identity_fit_audit as independent
import cell_identity_head as frozen_head
from chordrec.model import LABELS
from chordrec.run import read_intervals

DEFAULT = ROOT / "results/whole_change/cell_identity"


def check_failure_inventory(study, failure, records):
    require = independent.require
    require(failure["status"] == "failed" and failure["error_type"] == "NumericalFitError"
            and failure["error"] == "gradient_gate", "Different failure than the preserved numerical rejection")
    require(failure["completed_fits"] == failure["partial_predictions"] == []
            and failure["heldout_metrics_evaluated"] is False, "Failure contains learned outputs or evaluated metrics")
    groups = sorted({r["fit_group"] for r in records})
    require(failure["current"] == {"fit_id": "group_000/point_F", "heldout_group": groups[0], "method": "point_F"}, "Not the first prescribed fit")
    forbidden = ("prediction_complete.json", "evaluation_complete.json", "evaluation")
    require(not any((study / name).exists() for name in forbidden), "Completed or partial held-out evaluation is present")
    require(not any(p.is_file() for p in (study / "fits").rglob("*")), "A saved learned fit exists")
    expected = {independent.relative(study / "group_moments" / (v + ".npz")) for v in ("point", "cell")}
    expected.update(independent.relative(study / "predictions" / r["id"] / (m + ".csv"))
                    for r in records for m in ("joint_model", "raw_projection"))
    require(set(failure["artifacts"]) == expected, "Failure artifact ledger is not exactly moments and baselines")
    actual = {independent.relative(p) for folder in ("fits", "group_moments", "predictions")
              for p in (study / folder).rglob("*") if p.is_file()}
    require(actual == expected, "Unexpected or missing files after failure")
    return groups


def restore_exact_basis(moment_archive, training):
    """Reproduce the frozen producer's basis; not an independent second basis."""
    statistics = {str(g): {"mean": moment_archive["mean"][i], "cov": moment_archive["cov"][i],
                           "T": float(moment_archive["T"][i]), "rows": int(moment_archive["rows"][i])}
                  for i, g in enumerate(moment_archive["group_names"])}
    chosen = frozen_head.subset_group_statistics(statistics, np.arange(768))
    return frozen_head.prepare_whitener(chosen, training)


def verify_failure_numbers(x, target, groups, training, basis, report):
    require = independent.require
    require(report["accepted"] is False and report["optimizer_success"] is True
            and report["failure_kind"] == "gradient_gate", "Not success-with-rejected-gradient")
    require(report["training_groups"] == training == basis["training_groups"], "Failure training-group exclusion")
    require(report["backend"] == "torch" and report["initialization"] == "zeros"
            and report["options"] == independent.OPTIONS and report["accept_grad_inf"] == 1e-6, "Frozen numerical definition changed")
    theta = np.asarray(report["candidate_theta"], float)
    saved_gradient = np.asarray(report["gradient"], float)
    require(theta.shape == saved_gradient.shape == (basis["rank"] + 1, 24)
            and report["shape"] == list(theta.shape), "Failed coefficient shape")
    require(np.isfinite(theta).all() and np.isfinite(saved_gradient).all(), "Nonfinite failed candidate")
    weights, support = independent.independent_targets(target, groups, training)
    independent.same(report["group_support_seconds"], support, "Independent reference denominators")
    positive, zero = sum(d > 0 for d in support.values()), sum(d == 0 for d in support.values())
    require(report["positive_support_groups"] == positive and report["zero_support_groups"] == zero, "Zero-reference training groups")
    loss, gradient = independent.independent_loss_gradient(x, basis["mean"], basis["U"], basis["eigenvalues"], theta, weights, "numpy")
    loss_delta = independent.close(loss, report["objective"], "Failed loss", atol=1e-9, rtol=0.)
    gradient_delta = independent.close(gradient, saved_gradient, "Failed CPU gradient", atol=1e-9, rtol=0.)
    residual = float(np.max(np.abs(gradient)))
    saved_residual = float(np.max(np.abs(saved_gradient)))
    require(report["grad_inf"] == saved_residual > report["accept_grad_inf"] and residual > report["accept_grad_inf"], "Failure gate does not independently reproduce")
    require(np.isfinite(report["optimizer_objective"]) and np.isfinite(report["backend_objective_abs_difference"])
            and np.isfinite(report["backend_gradient_max_abs_difference"]), "Reported optimizer/backend values")
    independent.close(report["initial_objective"], positive*np.log(24), "Zero initialization objective", atol=1e-9, rtol=0.)
    independent.close(report["objective_gap_bound"], .5*np.sum(saved_gradient**2), "Saved objective gap bound", atol=1e-20, rtol=1e-10)
    independent.close(report["parameter_error_l2_bound"], np.linalg.norm(saved_gradient), "Saved parameter bound", atol=1e-15, rtol=1e-10)
    coverage = []
    for c, label in enumerate(LABELS[:24]):
        per_group = {g: float(target[np.asarray(groups) == g, c].sum()) for g in training}
        coverage.append({"label": label, "training_support_seconds": float(target[:, c].sum()),
                         "positive_training_groups": sum(value > 0 for value in per_group.values()),
                         "supporting_groups": [g for g, value in per_group.items() if value > 0]})
    require(all(row["training_support_seconds"] > 0 for row in coverage), "A training class is absent")
    return {"independent_objective": loss, "saved_cpu_objective": report["objective"], "objective_abs_difference": loss_delta,
        "independent_gradient_inf": residual, "saved_cpu_gradient_inf": saved_residual,
        "gradient_max_abs_difference": gradient_delta, "unchanged_gradient_gate": report["accept_grad_inf"],
        "gate_excess": residual-report["accept_grad_inf"], "saved_gpu_cpu_gradient_max_abs_difference": report["backend_gradient_max_abs_difference"],
        "saved_gpu_cpu_objective_abs_difference": report["backend_objective_abs_difference"],
        "gpu_vector_not_saved": True, "gpu_recomputation_performed": False,
        "positive_reference_training_groups": positive, "zero_reference_training_groups": zero,
        "iterations": report["iterations"], "evaluations": report["evaluations"], "optimizer_message": report["message"],
        "candidate_shape": list(theta.shape), "training_class_coverage": coverage,
        "conclusion": "The preserved candidate independently fails the frozen CPU gradient gate despite optimizer success; no retry or held-out result is involved."}


def audit(study, observation_audit, output):
    started = time.perf_counter()
    study, observation_audit, output = (Path(p).resolve() for p in (study, observation_audit, output))
    output.mkdir(parents=True, exist_ok=False)
    inputs = independent.Inputs()
    phase = "binding"
    sources = [Path(__file__), HERE / "cell_identity_fit_audit.py", ROOT / "tests/test_cell_identity_failure_audit.py"]
    source_hashes = {independent.relative(p): independent.digest(p) for p in sources}
    for path in sources:
        shutil.copy2(path, output / path.name)
    try:
        with threadpool_limits(limits=1):
            frozen = inputs.json(study / "freeze.json")
            manifest = inputs.json(study / "manifest.json", frozen["manifest_sha256"])
            target_marker = inputs.json(study / "target_complete.json")
            upstream = independent.upstream_pass(inputs, observation_audit, study, frozen, target_marker)
            inputs.verify(frozen["sources"])
            inputs.verify(frozen["inputs"])
            for name, expected in frozen["sources"].items():
                inputs.track(study / "source_snapshot" / name, expected)
            inputs.verify(target_marker["artifacts"]); inputs.verify(target_marker["inputs"])
            require = independent.require
            require(np.__version__ == frozen["versions"]["numpy"], "Restore the producer basis using its frozen NumPy version")
            require(independent.relative(Path(frozen_head.__file__)) in frozen["sources"], "Frozen head dependency")
            require(target_marker["status"] == "complete" and target_marker["freeze_sha256"] == independent.digest(study / "freeze.json"), "Target barrier")
            failure = inputs.json(study / "fit_failure.json")
            records = manifest["records"]
            require(len(records) == 418 and len({r["id"] for r in records}) == 418
                    and Counter(r["dataset"] for r in records) == {"klangio": 162, "idmt": 256}, "Complete natural scope")
            groups = check_failure_inventory(study, failure, records)
            require(len(groups) == 145, "Complete source groups")
            inputs.verify(failure["artifacts"])
            phase = "training_and_moments"
            ledger = inputs.json(study / "training.json")
            data = {name: np.load(inputs.track(study / "training" / (name + ".npy")), allow_pickle=False)
                    for name in ("point", "cell", "targets", "cell_seconds", "group_ids")}
            require(data["targets"].shape == (38567, 24) and data["cell_seconds"].shape == data["group_ids"].shape == (38567,), "Training dimensions")
            require(set(data["group_ids"]) == set(groups), "Training group coverage")
            by_id = {r["id"]: r for r in records}
            cursor = 0
            for row in ledger["records"]:
                r = by_id[row["id"]]
                require(row["lo"] == cursor and row["hi"] == cursor+r["event_count"], "Training row ownership")
                require(r["fit_group"] == r["dataset"]+":"+r["source_group"] == row["fit_group"]
                        and np.all(data["group_ids"][row["lo"]:row["hi"]] == r["fit_group"]), "Training group identity")
                cursor = row["hi"]
            require(cursor == 38567, "All native events retained")
            moment_rows, saved_moments, raw_statistics = [], {}, {}
            for view in ("point", "cell"):
                require(data[view].shape == (38567, 780), "Fixed feature columns")
                saved_moments[view] = inputs.archive(study / "group_moments" / (view + ".npz"))
                saved = saved_moments[view]
                require(list(saved["group_names"]) == groups, "Saved group moment ordering")
                raw_statistics[view] = independent.independent_group_moments(data[view], data["cell_seconds"], data["group_ids"])
                for index, group in enumerate(groups):
                    rebuilt = raw_statistics[view][group]
                    require(saved["rows"][index] == rebuilt["rows"], "Moment row count")
                    moment_rows.append({"view": view, "group": group,
                        "mean_max_abs_difference": independent.close(saved["mean"][index], rebuilt["mean"], "Rebuilt mean"),
                        "covariance_max_abs_difference": independent.close(saved["cov"][index], rebuilt["cov"], "Rebuilt covariance"),
                        "time_max_abs_difference": independent.close(saved["T"][index], rebuilt["T"], "Rebuilt time")})
            heldout = groups[0]
            training = groups[1:]
            mask = data["group_ids"] != heldout
            require(failure["numerical_report"]["training_groups"] == training and heldout not in training, "Prescribed first whole-group exclusion")
            phase = "restore_basis_and_independent_gradient"
            basis = restore_exact_basis(saved_moments["point"], training)
            mean, cov, spectrum, tolerance = independent.independent_training_geometry(raw_statistics["point"], training, slice(0, 768))
            geometry = independent.verify_geometry(basis, mean, cov, spectrum, tolerance)
            numbers = verify_failure_numbers(data["point"][mask, :768], data["targets"][mask], data["group_ids"][mask],
                                             training, basis, failure["numerical_report"])
            phase = "baseline_preservation"
            baseline_count = 0
            for record in records:
                evidence = inputs.archive(independent.path_of(record["evidence"]), frozen["inputs"][record["evidence"]])
                for method, source in (("joint_model", "neural"), ("raw_projection", "projection")):
                    path = study / "predictions" / record["id"] / (method + ".csv")
                    expected = independent.intervals_from_path(evidence["times"], np.argmax(evidence[source], axis=1), record["duration"])
                    require(read_intervals(inputs.track(path)) == expected, "Original baseline interval changed")
                    baseline_count += 1
            phase = "costs"
            process_path = study.parent / (study.name + "_fit_predict_time.txt")
            process = independent.parse_process(inputs.track(process_path).read_text())
            require(process["exit_status"] != 0, "Failed fit must retain failed process status")
            console = study.parent / (study.name + "_fit_predict.log")
            if console.is_file():
                inputs.track(console)
            for name in ("elapsed_seconds",):
                require(failure[name] >= 0 and np.isfinite(failure[name]), "Internal failed cost")
            cost = {"failed_fit_process": {"path": independent.relative(process_path), **process},
                    "failed_fit_internal_seconds": failure["elapsed_seconds"],
                    "failing_solver_internal_seconds": failure["numerical_report"]["fit_seconds"],
                    "completed_phase_seconds": failure["phases_seconds"],
                    "observation_audit_run": upstream["run"],
                    "scope": "Failed first fit and its existing moments/baseline preparation; nested times are not added to process wall. Prior extraction/observation/target stages are linked via the observation audit. The outer failure-audit timer is published after exit. No total historical or deployment-cost completeness claim.",
                    "global_research_cost_complete": False}
        save = independent.save
        save(output / "numbers.json", {**numbers, "geometry": geometry})
        save(output / "group_moments.json", moment_rows)
        save(output / "costs.json", cost)
        save(output / "input_hashes.json", inputs.hashes)
        versions = {name: importlib.metadata.version(name) for name in ("numpy", "scipy", "threadpoolctl")}
        result = {"schema": "cell_identity_failure_audit_v1", "status": "passed", "study_absolute": str(study),
            "study_freeze_sha256": inputs.hashes[str(study / "freeze.json")], "failure_sha256": inputs.hashes[str(study / "fit_failure.json")],
            "observation_audit": upstream, "sources": source_hashes, "versions": versions,
            "counts": {"records": len(records), "events": len(data["targets"]), "groups": len(groups),
                       "training_groups": len(training), "training_records": sum(r["fit_group"] != heldout for r in records),
                       "heldout_records": sum(r["fit_group"] == heldout for r in records), "baselines": baseline_count,
                       "completed_fits": 0, "learned_prediction_paths": 0, "heldout_metrics": 0, "verified_hashes": len(inputs.hashes)},
            "heldout_group": heldout, "failure_independently_reproduced": True,
            "independent_gradient_inf": numbers["independent_gradient_inf"], "gradient_max_abs_difference": numbers["gradient_max_abs_difference"],
            "basis_restoration": "Frozen head subset_group_statistics/prepare_whitener applied to saved moments, with original NumPy and one CPU thread. This restores the producer basis; covariance validation and target/loss/gradient calculations are independently implemented.",
            "optimization_calls": 0, "neural_forward_calls": 0, "candidate_predictions_generated": False,
            "artifacts": {p.name: independent.digest(p) for p in output.iterdir() if p.is_file()},
            "costs": {"internal_seconds_before_run_write": time.perf_counter()-started,
                      "input_hashing_seconds_nested": inputs.hash_seconds, "bytes_hashed": inputs.bytes_hashed,
                      "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}}
        independent.require({independent.relative(p): independent.digest(p) for p in sources} == source_hashes, "Auditor source changed")
        save(output / "run.json", result)
        return result
    except Exception as error:
        independent.save(output / "input_hashes.json", inputs.hashes) if not (output / "input_hashes.json").exists() else None
        independent.save(output / "run.json", {"schema": "cell_identity_failure_audit_v1", "status": "failed", "phase": phase,
            "error_type": type(error).__name__, "error": str(error), "traceback": traceback.format_exc(), "sources": source_hashes,
            "internal_seconds": time.perf_counter()-started, "study_absolute": str(study), "prior_attempt_overwritten": False})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=DEFAULT)
    parser.add_argument("--observation-audit", type=Path, default=ROOT / "results/whole_change/cell_identity_observation_audit")
    parser.add_argument("--output", type=Path, default=ROOT / "results/whole_change/cell_identity_failure_audit")
    args = parser.parse_args()
    result = audit(args.study, args.observation_audit, args.output)
    print(json.dumps({k: result[k] for k in ("status", "counts", "independent_gradient_inf", "gradient_max_abs_difference")}, indent=2))


if __name__ == "__main__":
    main()
