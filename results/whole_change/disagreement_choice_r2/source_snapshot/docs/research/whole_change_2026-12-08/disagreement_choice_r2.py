"""Isolated coordinate-root numerical recovery of the frozen disagreement study."""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import shutil
import sys
import time

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASE_PATH = HERE / "disagreement_choice.py"
PROTOCOL = HERE / "disagreement_choice_r2_protocol.md"
DEFAULT = ROOT / "results/whole_change/disagreement_choice_r2"
FAILURE_AUDIT = ROOT / "results/whole_change/disagreement_choice_failure_audit"
SOLVER = {"method": "cyclic_coordinate_brentq", "initial_stationarity_check": True,
    "coordinate_order": "intercept_then_active_E_then_P", "max_cycles": 1000,
    "root_xtol": 1e-12, "root_rtol": float(8 * np.finfo(float).eps), "root_maxiter": 256,
    "stationarity_tolerance": 1e-8, "intercept_bracket_padding": 1., "weight_bracket_padding": 1.}


def load_base():
    """Load a private module instance without mutating an ordinary base import."""
    saved_path = sys.path.copy()
    try:
        spec = importlib.util.spec_from_file_location("_disagreement_choice_r2_private_base", BASE_PATH)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path[:] = saved_path
    return module


BASE = load_base()
inherited = BASE.inherited


def fit_model(margins, weights, model):
    """One prescribed coordinate solve from the original initialization; no fallback."""
    margins, weights = np.asarray(margins, np.float64), np.asarray(weights, np.float64)
    if (model not in BASE.ACTIVE or margins.ndim != 2 or margins.shape[1:] != (2,) or weights.shape != margins.shape
            or not np.isfinite(margins).all() or not np.isfinite(weights).all() or np.any(margins < 0) or np.any(weights < 0)):
        raise ValueError("Invalid fixed model, margins or binary target weights")
    active = BASE.ACTIVE[model]
    mass_e, mass_p = map(float, weights.sum(axis=0))
    common = {"model": model, "active_margins": list(active), "weighted_target_E": mass_e, "weighted_target_P": mass_p,
        "solver_options": SOLVER, "kkt_acceptance_tolerance": BASE.KKT_TOL,
        "penalty_definition": "0.5 * sum(active_nonnegative_margin_weights)**2; intercept unpenalized"}
    if not np.isfinite([mass_e, mass_p]).all() or mass_e <= 0 or mass_p <= 0:
        kind = "nonfinite_candidate_mass" if not np.isfinite([mass_e, mass_p]).all() else "uninformative_candidate_targets" if mass_e == mass_p == 0 else "one_sided_candidate_targets"
        return {**common, "accepted": False, "optimizer_called": False, "coefficients": None,
            "failure_kind": kind, "failure": "Both weighted target classes must have strictly positive support", "fit_seconds": 0.}
    started = time.perf_counter()
    initial = np.r_[np.log(mass_p) - np.log(mass_e), np.zeros(len(active))]
    theta = initial.copy()
    mask = weights.sum(axis=1) > 0
    x = (margins[mask] * np.array([-1., 1.]))[:, list(active)]
    target_p = weights[mask, 1]
    total = weights[mask].sum(axis=1)
    counts = {"root_calls": 0, "root_iterations": 0, "root_function_calls": 0,
              "coordinate_derivative_evaluations": 0, "full_objective_gradient_evaluations": 0,
              "weight_boundary_updates": 0}
    history, root_log = [], []
    cycles, completed_cycles, success, error = 0, 0, False, None
    value = gradient = rho = None

    def inspect(cycle, phase):
        nonlocal value, gradient, rho
        counts["full_objective_gradient_evaluations"] += 1
        value, gradient = BASE.objective(theta, margins, weights, active)
        rho = BASE.projected_residual(theta, gradient)
        history.append({"cycle": cycle, "active_parameters": theta.tolist(), "objective": value,
                        "projected_gradient_unit_step_inf": rho, "phase": phase,
                        "completed_cycle": phase == "full_cycle"})

    def derivative(score, feature=None, penalty=0.):
        counts["coordinate_derivative_evaluations"] += 1
        residual = total * expit(score) - target_p
        result = float(residual.sum() if feature is None else feature @ residual + penalty)
        if not np.isfinite(result):
            raise ValueError("Nonfinite coordinate derivative")
        return result

    def root(function, lower, upper, coordinate):
        record = {"cycle": cycles, "coordinate": coordinate, "lower": float(lower), "upper": float(upper)}
        root_log.append(record)
        if not np.isfinite([lower, upper]).all() or not lower < upper:
            raise ValueError("Invalid prescribed root bracket")
        low_value, high_value = function(lower), function(upper)
        record.update(lower_derivative=low_value, upper_derivative=high_value)
        if not low_value < 0 < high_value:
            raise ValueError("Prescribed root bracket does not have strict derivative signs")
        counts["root_calls"] += 1
        result, info = brentq(function, lower, upper, xtol=SOLVER["root_xtol"], rtol=SOLVER["root_rtol"],
                             maxiter=SOLVER["root_maxiter"], full_output=True, disp=False)
        counts["root_iterations"] += int(info.iterations)
        counts["root_function_calls"] += int(info.function_calls)
        record.update(root=float(result), converged=bool(info.converged), iterations=int(info.iterations),
                      function_calls=int(info.function_calls))
        if not info.converged or not np.isfinite(result):
            raise RuntimeError("Prescribed scalar root solve failed")
        return float(result)

    try:
        inspect(0, "initial")
        success = rho <= SOLVER["stationarity_tolerance"]
        while not success and cycles < SOLVER["max_cycles"]:
            cycles += 1
            offset = x @ theta[1:]
            center = initial[0]
            lower = center - float(offset.max()) - SOLVER["intercept_bracket_padding"]
            upper = center - float(offset.min()) + SOLVER["intercept_bracket_padding"]
            theta[0] = root(lambda b: derivative(b + offset), lower, upper, "intercept")
            for k, original_index in enumerate(active):
                feature = x[:, k]
                others = [j for j in range(len(active)) if j != k]
                offset = theta[0] + x[:, others] @ theta[1:][others]
                other_scale = float(theta[1:][others].sum())
                function = lambda w, feature=feature, offset=offset, other_scale=other_scale: derivative(offset + w * feature, feature, w + other_scale)
                at_zero = function(0.)
                if at_zero >= 0:
                    theta[k + 1] = 0.
                    counts["weight_boundary_updates"] += 1
                else:
                    upper = float(np.sum(total * np.abs(feature))) + SOLVER["weight_bracket_padding"]
                    theta[k + 1] = root(function, 0., upper, "E_margin" if original_index == 0 else "P_margin")
            inspect(cycles, "full_cycle")
            completed_cycles = cycles
            success = rho <= SOLVER["stationarity_tolerance"]
        if not success:
            error = "Prescribed cycle limit reached without solver stationarity"
    except Exception as failure:
        error = f"{type(failure).__name__}: {failure}"
        success = False
        try:
            inspect(cycles, "failed_partial_cycle")
        except Exception:
            value = gradient = rho = None
    coefficients = np.zeros(3)
    coefficients[0] = theta[0]
    coefficients[np.asarray(active, int) + 1] = theta[1:]
    finite = (np.isfinite(coefficients).all() and value is not None and np.isfinite(value)
              and gradient is not None and np.isfinite(gradient).all() and rho is not None and np.isfinite(rho))
    accepted = bool(success and finite and np.all(coefficients[1:] >= 0) and rho <= BASE.KKT_TOL)
    penalty = .5 * float(theta[1:].sum() ** 2)
    return {**common, "optimizer_called": True, "optimizer_success": bool(success), "accepted": accepted,
        "coefficients": coefficients.tolist(), "initial_active_parameters": initial.tolist(), "objective": value,
        "data_loss_sum_groups": value - penalty if value is not None else None, "penalty": penalty,
        "gradient_active": gradient.tolist() if gradient is not None else None, "projected_gradient_unit_step_inf": rho,
        "kkt_at_gtol": bool(rho is not None and rho <= SOLVER["stationarity_tolerance"]),
        "status": 0 if success else 1, "message": "Initial or full-cycle KKT stationarity reached" if success else error,
        "iterations": completed_cycles, "cycles": completed_cycles, "cycles_attempted": cycles,
        "function_evaluations": counts["coordinate_derivative_evaluations"] + counts["full_objective_gradient_evaluations"],
        **counts, "root_bracket_attempts": len(root_log), "cycle_history": history, "root_log": root_log,
        "evaluation_count_scope": "root_calls counts actual Brent invocations; root_bracket_attempts also includes rejected brackets. Scalar derivative counts include explicit bracket/boundary checks and Brent callbacks; full objective/gradient checks are counted separately.",
        "fit_seconds": time.perf_counter() - started}


def recovery_inputs(failure_audit):
    run_path, ledger_path = failure_audit / "run.json", failure_audit / "inputs.json"
    report, ledger = inherited.read_json(run_path), inherited.read_json(ledger_path)
    if (report.get("status") != "failure_confirmed" or report.get("partial_outputs_scored") != 0
            or not report.get("evaluation_absent") or not report.get("prediction_completion_absent")):
        raise ValueError("An independently confirmed, unevaluated R1 failure is required")
    failed_fit = ROOT / report["failed_fit"]
    old_study = failed_fit.parent.parent
    if inherited.digest(old_study / "freeze.json") != report["freeze_sha256"]:
        raise ValueError("R1 audit is not bound to the retained original freeze")
    if (old_study / "prediction_complete.json").exists() or (old_study / "evaluation").exists() or (old_study / "evaluation_complete.json").exists():
        raise ValueError("R1 must remain incomplete and unevaluated")
    inherited.verify(ledger)
    inputs = {**ledger, inherited.relative(run_path): inherited.digest(run_path), inherited.relative(ledger_path): inherited.digest(ledger_path)}
    for name in ("freeze.json", "fit_failure.json"):
        inputs[inherited.relative(old_study / name)] = inherited.digest(old_study / name)
    inputs[inherited.relative(failed_fit)] = inherited.digest(failed_fit)
    for suffix in ("_process_time.txt", "_console.log"):
        log = Path(str(failure_audit) + suffix)
        if log.exists():
            inputs[inherited.relative(log)] = inherited.digest(log)
    return inputs, {"audit": inherited.relative(failure_audit), "old_study": inherited.relative(old_study),
                    "failed_fit": inherited.relative(failed_fit), "status": "failure_confirmed"}


def prepare(study, previous=inherited.DEFAULT, failure_audit=FAILURE_AUDIT, *, production=True):
    started = time.perf_counter()
    failure_inputs, failure_binding = recovery_inputs(failure_audit)
    counts = BASE.prepare(study, previous, production=production)
    preparation = study / "preparation_base_freeze.json"
    (study / "freeze.json").rename(preparation)
    frozen = inherited.read_json(preparation)
    for name, expected in failure_inputs.items():
        if name in frozen["inputs"] and frozen["inputs"][name] != expected:
            raise ValueError("R1 failure ledger conflicts with the unchanged experiment inputs")
        frozen["inputs"][name] = expected
    frozen["inputs"][inherited.relative(preparation)] = inherited.digest(preparation)
    for path in (Path(__file__), ROOT / "tests/test_disagreement_choice_r2.py", HERE / "disagreement_choice_protocol.md"):
        name = inherited.relative(path)
        frozen["sources"][name] = inherited.digest(path)
        destination = study / "source_snapshot" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            if inherited.digest(destination) != frozen["sources"][name]:
                raise ValueError("Conflicting source snapshot")
        else:
            shutil.copyfile(path, destination)
    frozen.update(schema="disagreement_choice_r2_freeze_v1", numerical_solver=SOLVER,
        recovery=failure_binding, superseded_numerical_protocol=inherited.relative(HERE / "disagreement_choice_protocol.md"),
        numerical_protocol=inherited.relative(PROTOCOL), base_source=inherited.relative(BASE_PATH),
        internal_seconds_before_freeze_write=time.perf_counter() - started)
    inherited.verify(frozen["sources"])
    inherited.verify(frozen["inputs"])
    inherited.save(study / "freeze.json", frozen)
    return counts


def check(study):
    frozen = inherited.read_json(study / "freeze.json")
    if (frozen.get("schema") != "disagreement_choice_r2_freeze_v1" or frozen.get("numerical_solver") != SOLVER
            or frozen.get("numerical_protocol") != inherited.relative(PROTOCOL)
            or frozen.get("base_source") != inherited.relative(BASE_PATH)
            or inherited.relative(Path(__file__)) not in frozen["sources"]
            or inherited.relative(ROOT / "tests/test_disagreement_choice_r2.py") not in frozen["sources"]):
        raise ValueError("This invocation requires its own R2 numerical freeze")
    inherited.verify(frozen["sources"])
    inherited.verify(frozen["inputs"])
    for name, expected in frozen["sources"].items():
        if inherited.digest(study / "source_snapshot" / name) != expected:
            raise ValueError("Frozen R2 source snapshot changed")
    for package, version in frozen["versions"].items():
        if inherited.importlib.metadata.version(package) != version:
            raise ValueError("Numerical package version changed")
    old = ROOT / frozen["recovery"]["old_study"]
    if (old / "prediction_complete.json").exists() or (old / "evaluation").exists() or (old / "evaluation_complete.json").exists():
        raise ValueError("The superseded R1 attempt was resumed or evaluated")
    return inherited.read_json(study / "manifest.json"), frozen


BASE.DEFAULT, BASE.PROTOCOL, BASE.OPTIONS = DEFAULT, PROTOCOL, SOLVER
BASE.fit_model, BASE.check = fit_model, check
BASE_COMPLETED = BASE.completed_predictions


def completed_predictions(study):
    manifest, marker, fits = BASE_COMPLETED(study)
    for report in fits.values():
        initial = [float(np.log(report["weighted_target_P"]) - np.log(report["weighted_target_E"])),
                   *([0.] * len(report["active_margins"]))]
        if (report["initial_active_parameters"] != initial or not report["cycle_history"]
                or report["cycle_history"][0]["active_parameters"] != initial
                or report["cycle_history"][0]["cycle"] != 0
                or report["cycles"] != report["iterations"] or not 0 <= report["cycles"] <= SOLVER["max_cycles"]
                or report["cycle_history"][-1]["cycle"] != report["cycles"]
                or report["projected_gradient_unit_step_inf"] > SOLVER["stationarity_tolerance"]
                or report["cycle_history"][-1]["projected_gradient_unit_step_inf"] != report["projected_gradient_unit_step_inf"]):
            raise ValueError("R2 initialization, cycle completion or solver stationarity is inconsistent")
    return manifest, marker, fits


BASE.completed_predictions = completed_predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "check", "fit_predict", "evaluate"))
    parser.add_argument("--study", type=Path, default=DEFAULT)
    parser.add_argument("--previous", type=Path, default=inherited.DEFAULT)
    parser.add_argument("--failure-audit", type=Path, default=FAILURE_AUDIT)
    args = parser.parse_args()
    study = args.study.resolve()
    if args.stage == "prepare":
        result = prepare(study, args.previous.resolve(), args.failure_audit.resolve())
    elif args.stage == "check":
        result = check(study)[0]["counts"]
    else:
        result = getattr(BASE, args.stage)(study)
    print(inherited.json.dumps(inherited.clean(result), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
