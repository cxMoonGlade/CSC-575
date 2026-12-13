"""Run the same cell-identity study with a separately frozen stopping rule."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT), str(HERE)]
import cell_identity_study as original
import cell_identity_head_r3 as revised_head

DEFAULT = ROOT / "results/whole_change/cell_identity_r3"
PARENT = ROOT / "results/whole_change/cell_identity"
PRIOR = ROOT / "results/whole_change/cell_identity_r2"
FAILURE_AUDIT = ROOT / "results/whole_change/cell_identity_r2_failure_audit"
OBSERVATION_AUDIT = ROOT / "results/whole_change/cell_identity_observation_audit"
PROTOCOL = HERE / "cell_identity_r3_protocol.md"
SYNTHETIC = ROOT / "results/whole_change/cell_identity_r3_synthetic_fit"
PRIOR_SYNTHETIC_INPUTS = ROOT / "results/whole_change/cell_identity_r2_synthetic_fit/generated_inputs.json"
PARENT_COMPLETED_TARGETS = original.completed_targets
relative, digest, read, save, verify = (original.relative, original.digest, original.read_json,
                                      original.save, original.verify)


def source_paths(parent=PARENT):
    old = read(PRIOR / "freeze.json")
    return sorted({*(ROOT / name for name in old["sources"]), Path(__file__), PROTOCOL,
                   HERE / "cell_identity_head_r3.py", ROOT / "tests/test_cell_identity_head_r3.py",
                   ROOT / "tests/test_cell_identity_study_r3.py",
                   ROOT / "tests/test_cell_identity_study_r3_independent.py",
                   HERE / "cell_identity_head_r3_synthetic_fit.py",
                   HERE / "cell_identity_head_r2_synthetic_recipe.json"})


def verify_numerical_delta():
    before = (HERE / "cell_identity_head_r2.py").read_bytes()
    after = (HERE / "cell_identity_head_r3.py").read_bytes()
    needle = b'"gtol": 1e-8'
    if before.count(needle) != 1 or after != before.replace(needle, b'"gtol": 1e-6'):
        raise ValueError("R3 must change only the internal gradient tolerance to the existing gate")
    if revised_head.OPTIONS != {"ftol": 0.0, "gtol": 1e-6, "maxiter": 1000} or revised_head.ACCEPT_GRAD_INF != 1e-6:
        raise ValueError("R3 changes more than the prescribed numerical stopping rule")


def prepare(study=DEFAULT, *, test_record, failure_audit=FAILURE_AUDIT):
    started = time.perf_counter()
    study, parent, failure_audit = Path(study).resolve(), PARENT.resolve(), Path(failure_audit).resolve()
    if study.exists():
        raise FileExistsError("Preserve all previous attempts")
    verify_numerical_delta()
    prior_freeze = read(PRIOR / "freeze.json")
    verify(prior_freeze["sources"])
    verify(prior_freeze["bindings"])
    manifest, target_marker, ledger = PARENT_COMPLETED_TARGETS(parent)
    failure = read(PRIOR / "fit_failure.json")
    if (failure["error"] != "optimizer_failure" or len(failure["completed_fits"]) != 8
            or len(failure["partial_predictions"]) != 32 or failure["heldout_metrics_evaluated"]
            or (PRIOR / "prediction_complete.json").exists() or (PRIOR / "evaluation").exists()
            or (PRIOR / "evaluation_complete.json").exists()):
        raise ValueError("R3 requires the retained unevaluated ninth-fit R2 failure")
    audit = read(failure_audit / "run.json")
    if (audit["status"] != "passed" or audit["study_freeze_sha256"] != digest(PRIOR / "freeze.json")
            or audit["failure_sha256"] != digest(PRIOR / "fit_failure.json")
            or audit["gradient_condition_passes"] is not True
            or audit["optimizer_success_condition_passes"] is not False
            or audit["combined_acceptance_passes"] is not False
            or audit["heldout_metrics_computed"] is not False
            or audit["heldout_prediction_contents_read"] is not False
            or audit["candidate_predictions_generated"] or audit["optimization_calls"] != 0
            or audit["counts"]["completed_fits"] != 8 or audit["counts"]["learned_prediction_paths"] != 32
            or audit["counts"]["heldout_metrics"] != 0):
        raise ValueError("The R2 numerical failure must be independently audited")
    observed_audit = read(OBSERVATION_AUDIT / "run.json")
    if (observed_audit["status"] != "passed"
            or observed_audit["study_freeze_sha256"] != digest(parent / "freeze.json")
            or observed_audit["target_complete_sha256"] != digest(parent / "target_complete.json")):
        raise ValueError("Reused observations lack their independent audit binding")
    synthetic = read(SYNTHETIC / "run.json")
    if (synthetic["status"] != "passed" or synthetic["actual_data_read"]
            or synthetic["candidate_predictions_evaluated"]
            or synthetic.get("construction_arrays_exact_R2") is not True
            or read(SYNTHETIC / "generated_inputs.json") != read(PRIOR_SYNTHETIC_INPUTS)
            or synthetic["options"] != revised_head.OPTIONS
            or not np.isfinite(synthetic["grad_inf"])
            or not 0 <= synthetic["grad_inf"] <= revised_head.ACCEPT_GRAD_INF
            or [synthetic[k] for k in ("N", "d", "classes", "groups")] != [38567, 780, 24, 145]
            or synthetic["recipe_sha256"] != digest(HERE / "cell_identity_head_r2_synthetic_recipe.json")):
        raise ValueError("The fixed full-size synthetic fit has not passed")
    verify(synthetic["sources"])
    sources = {relative(path): digest(path) for path in source_paths(parent)}
    tests = read(test_record)
    if (tests.get("status") != "passed" or tests.get("sources") != sources
            or tests.get("passed", 0) <= 0 or tests.get("failures") != 0 or tests.get("errors") != 0
            or tests.get("sources_unchanged") is not True):
        raise ValueError("Require passed R3 tests bound to every current source")
    bindings = {relative(path): digest(path) for path in (
        parent / "freeze.json", parent / "manifest.json", parent / "target_complete.json",
        parent / "training.json", parent / "observations_complete.json", parent / "fit_failure.json",
        PRIOR / "freeze.json", PRIOR / "fit_failure.json",
        failure_audit / "run.json", OBSERVATION_AUDIT / "run.json", SYNTHETIC / "run.json",
        PRIOR_SYNTHETIC_INPUTS, Path(test_record))}
    bindings.update(target_marker["artifacts"])
    bindings.update(read(parent / "observations_complete.json")["artifacts"])
    for name, expected in audit["artifacts"].items():
        if digest(failure_audit / name) != expected:
            raise ValueError("Failure-audit artifact changed: " + name)
        bindings[relative(failure_audit / name)] = expected
    for name, key in (("fit.json", "fit_report_sha256"), ("fit_arrays.npz", "fit_arrays_sha256"),
                      ("generated_inputs.json", "generated_inputs_sha256")):
        if digest(SYNTHETIC / name) != synthetic[key]:
            raise ValueError("Fixed synthetic validation artifact changed: " + name)
        bindings[relative(SYNTHETIC / name)] = synthetic[key]
    numerical = read(SYNTHETIC / "fit.json")["report"]
    with np.load(SYNTHETIC / "fit_arrays.npz", allow_pickle=False) as values:
        theta = values["theta"]
    gradient = np.asarray(numerical["gradient"], dtype=np.float64)
    if (numerical.get("accepted") is not True or numerical.get("optimizer_success") is not True
            or numerical["options"] != revised_head.OPTIONS or numerical["initialization"] != "zeros"
            or numerical["backend"] != "torch" or numerical["grad_inf"] != synthetic["grad_inf"]
            or numerical["accept_grad_inf"] != revised_head.ACCEPT_GRAD_INF
            or theta.shape != (synthetic["rank"] + 1, 24) or gradient.shape != theta.shape
            or not np.isfinite(theta).all() or not np.isfinite(gradient).all()
            or not np.isfinite(numerical["objective"])
            or not np.isfinite(numerical["optimizer_objective"])
            or not np.isfinite(numerical["backend_objective_abs_difference"])
            or not np.isfinite(numerical["backend_gradient_max_abs_difference"])
            or numerical["grad_inf"] != float(np.max(np.abs(gradient)))
            or not np.array_equal(theta, np.asarray(numerical["candidate_theta"], dtype=np.float64))):
        raise ValueError("Fixed synthetic fit report does not satisfy the original numerical gate")
    study.mkdir(parents=True)
    for name in ("manifest.json", "training.json", "target_complete.json"):
        shutil.copy2(parent / name, study / name)
    for name in ("training", "observations"):
        (study / name).symlink_to(parent / name, target_is_directory=True)
    for name in sources:
        destination = study / "source_snapshot" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, destination)
    frozen = {"schema": "cell_identity_numerical_r3_v1", "parent_study": relative(parent),
              "parent_freeze_sha256": digest(parent / "freeze.json"),
              "prior_attempt": relative(PRIOR), "prior_freeze_sha256": digest(PRIOR / "freeze.json"),
              "manifest_sha256": digest(study / "manifest.json"), "sources": sources, "bindings": bindings,
              "protocol": relative(PROTOCOL), "protocol_sha256": digest(PROTOCOL),
              "failure_audit": relative(failure_audit / "run.json"),
              "observation_audit": relative(OBSERVATION_AUDIT / "run.json"),
              "test_record": relative(test_record), "synthetic_fit": relative(SYNTHETIC / "run.json"),
              "reused_directories": ["training", "observations"],
              "numerical_change": {"gtol_before": 1e-8, "gtol_after": 1e-6, "matched_existing_CPU_gate": True},
              "unchanged": ["features", "targets", "LOGO_groups", "six_readouts", "functional_penalty",
                            "zero_initialization", "ftol", "maxiter", "optimizer_success_gate", "CPU_gradient_gate", "fixed_GPU_backend"],
              "candidate": original.CANDIDATE, "fits_expected": ledger["expected_fits"],
              "partial_fit_warm_start": False, "fresh_data_used": False,
              "versions": {name: importlib.metadata.version(name) for name in ("numpy", "scipy", "torch", "mir_eval", "threadpoolctl")},
              "python": sys.version, "prepare_seconds_before_freeze": time.perf_counter() - started,
              "scope": "Read-only reuse of audited R1 observations and targets; all 870 R3 fits start from zero. R1 and R2 outputs are not used for fitting or evaluation."}
    save(study / "freeze.json", frozen)
    return {"status": "prepared", "freeze_sha256": digest(study / "freeze.json"),
            "records": len(manifest["records"]), "fits_expected": ledger["expected_fits"]}


def completed_targets(study=DEFAULT):
    study = Path(study).resolve()
    frozen = read(study / "freeze.json")
    if (frozen["schema"] != "cell_identity_numerical_r3_v1" or frozen["partial_fit_warm_start"]
            or frozen["fresh_data_used"] or frozen["numerical_change"] != {"gtol_before": 1e-8, "gtol_after": 1e-6, "matched_existing_CPU_gate": True}
            or frozen["candidate"] != original.CANDIDATE):
        raise ValueError("R3 numerical-recovery scope changed")
    if (frozen["prior_attempt"] != relative(PRIOR)
            or frozen["prior_freeze_sha256"] != digest(PRIOR / "freeze.json")
            or (PRIOR / "prediction_complete.json").exists() or (PRIOR / "evaluation").exists()
            or (PRIOR / "evaluation_complete.json").exists()):
        raise ValueError("R3 prior numerical attempt changed")
    verify_numerical_delta()
    verify(frozen["sources"])
    verify(frozen["bindings"])
    for name, expected in frozen["sources"].items():
        if digest(study / "source_snapshot" / name) != expected:
            raise ValueError("R3 source snapshot changed")
    parent = (ROOT / frozen["parent_study"]).resolve()
    if parent != PARENT.resolve() or digest(parent / "freeze.json") != frozen["parent_freeze_sha256"]:
        raise ValueError("R3 reused a different original study")
    manifest, marker, ledger = PARENT_COMPLETED_TARGETS(parent)
    for name in ("manifest.json", "training.json", "target_complete.json"):
        if digest(study / name) != digest(parent / name):
            raise ValueError("R3 changed a reused manifest or target ledger")
    for name in ("training", "observations"):
        if not (study / name).is_symlink() or (study / name).resolve() != (parent / name).resolve():
            raise ValueError("R3 must reuse the exact audited arrays without overwriting them")
    if ledger["expected_fits"] != frozen["fits_expected"]:
        raise ValueError("R3 changed the complete fixed fit inventory")
    return manifest, marker, ledger


def activate():
    """Route only the declared numerical kernel and reused-input verifier."""
    original.head = revised_head
    original.completed_targets = completed_targets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "check", "fit_predict", "evaluate"))
    parser.add_argument("--study", type=Path, default=DEFAULT)
    parser.add_argument("--test-record", type=Path)
    parser.add_argument("--failure-audit", type=Path, default=FAILURE_AUDIT)
    args = parser.parse_args()
    if args.stage == "prepare":
        result = prepare(args.study, test_record=args.test_record, failure_audit=args.failure_audit)
    elif args.stage == "check":
        result = {"status": "valid", "records": len(completed_targets(args.study)[0]["records"])}
    else:
        activate()
        result = getattr(original, args.stage)(args.study.resolve())
    print(json.dumps(original.clean(result), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
