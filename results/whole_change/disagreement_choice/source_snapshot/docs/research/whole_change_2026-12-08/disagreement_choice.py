"""Fixed relative-correctness learners on original E/P disagreements.

Prepare frozen inputs, fit the prescribed models, then evaluate saved outputs.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import resource
import shutil
import sys
import time

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import grouped_identity as inherited

ROOT = inherited.ROOT
DEFAULT = ROOT / "results/whole_change/disagreement_choice"
PROTOCOL = HERE / "disagreement_choice_protocol.md"
LEARNERS = ("intercept_only", "E_margin", "P_margin", "both")
ACTIVE = {"intercept_only": (), "E_margin": (0,), "P_margin": (1,), "both": (0, 1)}
CONTROLS = ("n13_restricted", "n13_full", "raw_E", "raw_P")
METHODS = LEARNERS + CONTROLS
OPTIONS = dict(inherited.OPTIONS)
KKT_TOL = inherited.KKT_TOL


def candidate_evidence(neural, projection):
    """Original candidates and nonnegative pair margins, with no label input."""
    e, p = np.asarray(neural, np.float64), np.asarray(projection, np.float64)
    if e.ndim != 2 or e.shape[1:] != (24,) or p.shape != e.shape or not np.isfinite(e).all() or not np.isfinite(p).all():
        raise ValueError("Expected finite original 24-class E and P scores")
    a, b = np.argmax(e, axis=1), np.argmax(p, axis=1)
    index = np.arange(len(e))
    margins = np.column_stack((e[index, a] - e[index, b], p[index, b] - p[index, a]))
    if not np.isfinite(margins).all() or np.any(margins < 0):
        raise ValueError("Nonfinite or negative argmax margins")
    return {"a": a, "b": b, "margins": margins, "disagreement": a != b}


def choose(neural, projection, coefficients):
    """s>0 selects P's original candidate; s<=0 retains E's candidate."""
    candidates = candidate_evidence(neural, projection)
    coefficients = np.asarray(coefficients, np.float64)
    if coefficients.shape != (3,) or not np.isfinite(coefficients).all() or np.any(coefficients[1:] < 0):
        raise ValueError("Expected finite [intercept, nonnegative wE, nonnegative wP]")
    score = coefficients[0] - coefficients[1] * candidates["margins"][:, 0] + coefficients[2] * candidates["margins"][:, 1]
    if not np.isfinite(score).all():
        raise ValueError("Nonfinite choice score")
    select_p = candidates["disagreement"] & (score > 0)
    path = np.where(select_p, candidates["b"], candidates["a"])
    return {**candidates, "path": path, "score": score, "selected_projection": select_p,
        "score_exact_tie": score == 0, "disagreement_exact_tie": candidates["disagreement"] & (score == 0),
        "log_choose_E": -np.logaddexp(0., score), "log_choose_P": -np.logaddexp(0., -score)}


def restricted_n13(neural, projection, beta):
    """Restrict original n13 logits to {a,b}, retaining its class-index tie rule."""
    beta = np.asarray(beta, np.float64)
    if beta.shape != (2,) or not np.isfinite(beta).all() or np.any(beta < 0):
        raise ValueError("Invalid existing n13 coefficients")
    candidates = candidate_evidence(neural, projection)
    logits = beta[0] * np.asarray(neural, np.float64) + beta[1] * np.asarray(projection, np.float64)
    if not np.isfinite(logits).all():
        raise ValueError("Nonfinite original n13 logits")
    index = np.arange(len(logits))
    score = logits[index, candidates["b"]] - logits[index, candidates["a"]]
    if not np.isfinite(score).all():
        raise ValueError("Nonfinite restricted log odds")
    pair_tie = candidates["disagreement"] & (score == 0)
    select_p = candidates["disagreement"] & ((score > 0) | (pair_tie & (candidates["b"] < candidates["a"])))
    return {**candidates, "path": np.where(select_p, candidates["b"], candidates["a"]),
        "full_path": np.argmax(logits, axis=1), "score": score, "selected_projection": select_p,
        "score_exact_tie": score == 0, "disagreement_exact_tie": pair_tie,
        "pair_exact_tie": pair_tie, "pair_tie_differs_from_E_priority": pair_tie & (candidates["b"] < candidates["a"]),
        "log_choose_E": -np.logaddexp(0., score), "log_choose_P": -np.logaddexp(0., -score)}


def binary_targets(neural, projection, full_target_weights):
    """Keep both mixed-target contributions; agreement and both-wrong have zero loss."""
    candidates = candidate_evidence(neural, projection)
    target = np.asarray(full_target_weights, np.float64)
    if target.shape != np.shape(neural) or not np.isfinite(target).all() or np.any(target < 0):
        raise ValueError("Invalid full 24-class targets or group-normalized weights")
    index = np.arange(len(target))
    weights = np.column_stack((target[index, candidates["a"]], target[index, candidates["b"]]))
    weights[~candidates["disagreement"]] = 0.
    return candidates, weights


def objective(parameters, margins, weights, active):
    """Group-normalized binary CE with an unpenalized intercept and total-scale penalty."""
    parameters = np.asarray(parameters, np.float64)
    if parameters.shape != (1 + len(active),) or not np.isfinite(parameters).all():
        raise ValueError("Invalid active optimization parameters")
    signed = margins * np.array([-1., 1.])
    x = signed[:, list(active)]
    score = parameters[0] + x @ parameters[1:]
    value = float(np.sum(weights[:, 0] * np.logaddexp(0., score)
                         + weights[:, 1] * np.logaddexp(0., -score)))
    residual = weights.sum(axis=1) * expit(score) - weights[:, 1]
    total_scale = float(parameters[1:].sum())
    gradient = np.r_[residual.sum(), x.T @ residual + total_scale]
    value += .5 * total_scale ** 2
    if not np.isfinite(value) or not np.isfinite(gradient).all():
        raise ValueError("Nonfinite binary objective")
    return value, gradient


def projected_residual(parameters, gradient):
    """Unit-step bound projection leaves the intercept unconstrained."""
    weights, weight_grad = np.asarray(parameters)[1:], np.asarray(gradient)[1:]
    weight_residual = np.max(np.abs(weights - np.maximum(0., weights - weight_grad))) if len(weights) else 0.
    return float(max(abs(gradient[0]), weight_residual))


def fit_model(margins, weights, model):
    """One fixed solver call; failed class support or convergence is reported, never retried."""
    margins, weights = np.asarray(margins, np.float64), np.asarray(weights, np.float64)
    if (model not in ACTIVE or margins.ndim != 2 or margins.shape[1:] != (2,) or weights.shape != margins.shape
            or not np.isfinite(margins).all() or not np.isfinite(weights).all() or np.any(margins < 0) or np.any(weights < 0)):
        raise ValueError("Invalid fixed model, margins or binary target weights")
    active = ACTIVE[model]
    mass_e, mass_p = (float(v) for v in weights.sum(axis=0))
    common = {"model": model, "active_margins": list(active), "weighted_target_E": mass_e, "weighted_target_P": mass_p,
        "solver_options": OPTIONS, "kkt_acceptance_tolerance": KKT_TOL,
        "penalty_definition": "0.5 * sum(active_nonnegative_margin_weights)**2; intercept unpenalized"}
    if not np.isfinite([mass_e, mass_p]).all() or mass_e <= 0 or mass_p <= 0:
        failure_kind = ("nonfinite_candidate_mass" if not np.isfinite([mass_e, mass_p]).all()
                        else "uninformative_candidate_targets" if mass_e == mass_p == 0 else "one_sided_candidate_targets")
        return {**common, "accepted": False, "failure": "Both weighted target classes must have strictly positive training support",
            "failure_kind": failure_kind, "optimizer_called": False, "coefficients": None, "fit_seconds": 0.}
    initial = np.r_[np.log(mass_p) - np.log(mass_e), np.zeros(len(active))]
    started = time.perf_counter()
    try:
        result = minimize(objective, initial, args=(margins, weights, active), jac=True, method="L-BFGS-B",
                          bounds=[(None, None), *[(0., None) for _ in active]], options=OPTIONS)
        theta = np.asarray(result.x, np.float64)
        value, gradient = objective(theta, margins, weights, active)
        rho = projected_residual(theta, gradient)
        coefficients = np.zeros(3)
        coefficients[0] = theta[0]
        coefficients[np.array(active, int) + 1] = theta[1:]
        accepted = bool(result.success and np.isfinite(theta).all() and np.all(theta[1:] >= 0)
                        and np.isfinite(value) and np.isfinite(gradient).all() and np.isfinite(rho) and rho <= KKT_TOL)
        penalty = .5 * float(theta[1:].sum() ** 2)
        return {**common, "optimizer_called": True, "accepted": accepted, "optimizer_success": bool(result.success),
            "coefficients": coefficients.tolist(), "initial_active_parameters": initial.tolist(),
            "objective": value, "data_loss_sum_groups": value - penalty, "penalty": penalty,
            "gradient_active": gradient.tolist(), "projected_gradient_unit_step_inf": rho,
            "kkt_at_gtol": rho <= OPTIONS["gtol"], "status": int(result.status), "message": str(result.message),
            "iterations": int(result.nit), "function_evaluations": int(result.nfev), "fit_seconds": time.perf_counter() - started}
    except Exception as error:
        return {**common, "accepted": False, "optimizer_called": True, "coefficients": None,
            "initial_active_parameters": initial.tolist(), "failure": str(error), "exception_type": type(error).__name__,
            "fit_seconds": time.perf_counter() - started}


def training_arrays(records, groups, train_groups, heldout_groups, *, loader=None):
    """Reuse n13 target loading and its original full-event group denominators."""
    features, full_weights, loaded = inherited.training_arrays(records, groups, train_groups, heldout_groups, loader=loader)
    candidates, weights = binary_targets(features[:, :, 0], features[:, :, 1], full_weights)
    return candidates["margins"], weights, {"training_record_ids": loaded, "all_cells": len(features),
        "disagreement_cells": int(np.count_nonzero(candidates["disagreement"])),
        "candidate_supported_cells": int(np.count_nonzero(weights.sum(axis=1) > 0)),
        "training_full_group_denominators": {group: groups[group]["event_support_seconds"] for group in sorted(train_groups)}}


def conditional_metrics(neural, projection, target_seconds, choice):
    """Descriptive conditional CE, with the full cell target distribution intact."""
    candidates, targets = binary_targets(neural, projection, target_seconds)
    if not np.array_equal(choice["a"], candidates["a"]) or not np.array_equal(choice["b"], candidates["b"]):
        raise ValueError("Choice output has different candidate identities")
    denominator = float(targets.sum())
    numerator = (-float(np.sum(targets[:, 0] * choice["log_choose_E"] + targets[:, 1] * choice["log_choose_P"]))
                 if "log_choose_E" in choice and "log_choose_P" in choice else None)
    target = np.asarray(target_seconds)
    disagreement = candidates["disagreement"]
    index = np.arange(len(target))
    correct = target[index, choice["path"]]
    outside = target.copy()
    outside[index, candidates["a"]] = 0.
    outside[index, candidates["b"]] = 0.
    return {"disagreement_cells": int(np.count_nonzero(disagreement)),
        "disagreement_full_support_seconds": float(target[disagreement].sum()),
        "disagreement_candidate_support_seconds": denominator,
        "disagreement_both_wrong_support_seconds": float(outside[disagreement].sum()),
        "disagreement_correct_seconds": float(correct[disagreement].sum()),
        "conditional_binary_ce_numerator": numerator,
        "conditional_binary_ce": inherited.ratio(numerator, denominator) if numerator is not None else None}


def prepare(study, previous=inherited.DEFAULT, *, production=True):
    started = time.perf_counter()
    if study.exists():
        raise FileExistsError("Preserve earlier attempts")
    manifest, marker, _ = inherited.completed_predictions(previous)
    completion = inherited.read_json(previous / "evaluation_complete.json")
    if completion["status"] != "complete" or completion["prediction_complete_sha256"] != inherited.digest(previous / "prediction_complete.json"):
        raise ValueError("Complete n13 outputs and evaluation are required")
    inherited.verify(completion["artifacts"])
    if production and (len(manifest["records"]) != 1122 or completion["zero_full_support_records"] != 26):
        raise ValueError("Expected the complete fixed real/constructed inventory")
    old_freeze = inherited.read_json(previous / "freeze.json")
    old_index = {(r["id"], r["method"]): r for r in marker["records"]}
    inputs = {inherited.relative(previous / name): inherited.digest(previous / name) for name in
              ("manifest.json", "freeze.json", "prediction_complete.json", "evaluation_complete.json")}
    records = []
    for record in manifest["records"]:
        old_rows = {m: old_index[record["id"], m] for m in inherited.METHODS}
        old_metrics = inherited.relative(previous / "evaluation/records" / f"{record['id']}.json")
        for name in (record["evidence"], record["target"], record["reference"]):
            inputs[name] = old_freeze["inputs"][name]
        inputs[old_metrics] = completion["artifacts"][old_metrics]
        for row in old_rows.values():
            for key in ("archive", "intervals", "fit"):
                inputs[row[key]] = marker["artifacts"][row[key]]
        records.append({**record, "previous_predictions": old_rows, "previous_metrics": old_metrics})
    inherited.verify(inputs)
    sources = dict(old_freeze["sources"])
    sources.update({inherited.relative(path): inherited.digest(path) for path in
                    (Path(__file__), PROTOCOL, ROOT / "tests/test_disagreement_choice.py")})
    inherited.verify(sources)
    study.mkdir(parents=True)
    counts = {**manifest["counts"], "fits": 24, "methods": len(METHODS)}
    new_manifest = {"schema": "disagreement_choice_manifest_v1", "records": records, "groups": manifest["groups"],
        "counts": counts, "methods": list(METHODS), "primary": "both", "previous_study": inherited.relative(previous),
        "interpretation": "Previously exposed development material; fixed group OOF learners and all-real construction checks, not fresh confirmation."}
    inherited.save(study / "manifest.json", new_manifest)
    inputs[inherited.relative(study / "manifest.json")] = inherited.digest(study / "manifest.json")
    for name, expected in sources.items():
        destination = study / "source_snapshot" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, destination)
        if inherited.digest(destination) != expected:
            raise ValueError("Source changed during preparation")
    inherited.save(study / "freeze.json", {"schema": "disagreement_choice_freeze_v1", "sources": sources, "inputs": inputs,
        "versions": old_freeze["versions"], "python": sys.version,
        "internal_seconds_before_freeze_write": time.perf_counter() - started})
    return counts


def check(study):
    frozen = inherited.read_json(study / "freeze.json")
    if frozen["schema"] != "disagreement_choice_freeze_v1":
        raise ValueError("Unknown study freeze")
    inherited.verify(frozen["sources"])
    inherited.verify(frozen["inputs"])
    for name, expected in frozen["sources"].items():
        if inherited.digest(study / "source_snapshot" / name) != expected:
            raise ValueError("Frozen source snapshot changed")
    for package, version in frozen["versions"].items():
        if inherited.importlib.metadata.version(package) != version:
            raise ValueError("Numerical package version changed")
    return inherited.read_json(study / "manifest.json"), frozen


def fold_members(manifest, fold):
    groups = {g["group"]: g for g in manifest["groups"]}
    heldout = {name for name, group in groups.items() if group["fold"] == fold} if fold != "all_real" else set()
    training = set(groups) - heldout
    selected = [r for r in manifest["records"] if (r["role"] == "constructed_mechanism" if fold == "all_real" else r["fit_group"] in heldout)]
    return groups, training, heldout, selected


def save_prediction(study, record, method, times, output, fit, artifacts):
    started = time.perf_counter()
    folder = study / "predictions" / record["id"]
    folder.mkdir(parents=True, exist_ok=True)
    archive, intervals = folder / f"{method}.npz", folder / f"{method}.csv"
    names = ("path", "score", "log_choose_E", "log_choose_P", "score_exact_tie", "disagreement_exact_tie",
             "pair_tie_differs_from_E_priority")
    np.savez_compressed(archive, times=times, **{k: output[k] for k in names if k in output})
    inherited.save_intervals(intervals, inherited.path_intervals(times, output["path"], record["duration"]))
    write_seconds = time.perf_counter() - started
    tick = time.perf_counter()
    for file in (archive, intervals):
        artifacts[inherited.relative(file)] = inherited.digest(file)
    return {"id": record["id"], "method": method, "fold": "all_real" if record["role"] == "constructed_mechanism" else record["fold"],
        "fit": fit, "archive": inherited.relative(archive), "intervals": inherited.relative(intervals),
        "event_count": len(times), "all_exact_score_ties": int(np.count_nonzero(output["score_exact_tie"])) if "score_exact_tie" in output else None,
        "disagreement_exact_ties": int(np.count_nonzero(output["disagreement_exact_tie"])) if "disagreement_exact_tie" in output else None,
        "restricted_ties_differing_from_E_priority": int(np.count_nonzero(output["pair_tie_differs_from_E_priority"])) if "pair_tie_differs_from_E_priority" in output else None,
        "write_seconds": write_seconds, "hash_seconds": time.perf_counter() - tick}


def fit_predict(study):
    from threadpoolctl import threadpool_limits
    started = time.perf_counter()
    manifest, frozen = check(study)
    precheck = time.perf_counter() - started
    (study / "predictions").mkdir(exist_ok=False)
    rows, artifacts, fit_paths, shared_costs = [], {}, [], []
    fit_write_seconds = fit_hash_seconds = input_seconds = prediction_seconds = 0.
    real = [r for r in manifest["records"] if r["role"] == "real_oof"]
    with threadpool_limits(limits=1):
        for fold in [*range(manifest["counts"]["folds"]), "all_real"]:
            groups, training, heldout, selected = fold_members(manifest, fold)
            tick = time.perf_counter()
            margins, weights, trace = training_arrays(real, groups, training, heldout)
            shared_costs.append({"fold": fold, "shared_training_load_seconds": time.perf_counter() - tick})
            for model in LEARNERS:
                report = fit_model(margins, weights, model)
                report.update(trace, fold=fold, training_groups=sorted(training), heldout_groups=sorted(heldout),
                    prediction_record_ids=[r["id"] for r in selected],
                    training_target_hashes={r["target"]: frozen["inputs"][r["target"]] for r in real if r["fit_group"] in training})
                path = study / "fits" / f"{fold}_{model}.json"
                tick = time.perf_counter()
                inherited.save(path, report)
                fit_write_seconds += time.perf_counter() - tick
                tick = time.perf_counter()
                artifacts[inherited.relative(path)] = inherited.digest(path)
                fit_hash_seconds += time.perf_counter() - tick
                fit_paths.append(inherited.relative(path))
                if not report["accepted"]:
                    inherited.save(study / "fit_failure.json", {"fit": inherited.relative(path), "report": report,
                        "reason": "Preserved fixed-fit failure; no retry, replacement or changed acceptance."})
                    raise RuntimeError("A fixed disagreement fit failed")
                for record in selected:
                    tick = time.perf_counter()
                    arrays = inherited.read_evidence(ROOT / record["evidence"], record["duration"])
                    input_seconds += time.perf_counter() - tick
                    tick = time.perf_counter()
                    output = choose(arrays["neural"], arrays["projection"], report["coefficients"])
                    prediction_seconds += time.perf_counter() - tick
                    rows.append(save_prediction(study, record, model, arrays["times"], output, inherited.relative(path), artifacts))
        for record in manifest["records"]:
            tick = time.perf_counter()
            arrays = inherited.read_evidence(ROOT / record["evidence"], record["duration"])
            old = {}
            for method, metadata in record["previous_predictions"].items():
                with np.load(ROOT / metadata["archive"], allow_pickle=False) as archive:
                    if not np.array_equal(archive["times"], arrays["times"]):
                        raise ValueError("Existing prediction event times changed")
                    old[method] = archive["path"].copy()
            fit_path = record["previous_predictions"]["E_plus_P"]["fit"]
            beta = inherited.read_json(ROOT / fit_path)["beta"]
            input_seconds += time.perf_counter() - tick
            tick = time.perf_counter()
            restricted = restricted_n13(arrays["neural"], arrays["projection"], beta)
            if (not np.array_equal(restricted["full_path"], old["E_plus_P"])
                    or not np.array_equal(restricted["a"], old["E_only"])
                    or not np.array_equal(restricted["b"], old["P_only"])):
                raise ValueError("Recomputed raw/n13 control paths differ from the fixed existing predictions")
            outputs = {"n13_restricted": restricted, "n13_full": {"path": old["E_plus_P"]},
                       "raw_E": {"path": restricted["a"]}, "raw_P": {"path": restricted["b"]}}
            prediction_seconds += time.perf_counter() - tick
            for method, output in outputs.items():
                rows.append(save_prediction(study, record, method, arrays["times"], output,
                    fit_path if method in ("n13_restricted", "n13_full") else None, artifacts))
    tick = time.perf_counter()
    check(study)
    postcheck = time.perf_counter() - tick
    expected = {(r["id"], method) for r in manifest["records"] for method in METHODS}
    if len(rows) != len(expected) or {(r["id"], r["method"]) for r in rows} != expected or len(fit_paths) != 24:
        raise ValueError("Incomplete fixed fit/output coverage")
    inherited.save(study / "prediction_complete.json", {"status": "complete", "records": rows, "fits": fit_paths,
        "artifacts": artifacts, "freeze_sha256": inherited.digest(study / "freeze.json"), "heldout_evaluation_performed": False,
        "costs": {"precheck_seconds": precheck, "postcheck_seconds": postcheck, "shared_fold_loads": shared_costs,
            "prediction_input_read_seconds": input_seconds, "prediction_seconds": prediction_seconds,
            "fit_report_write_seconds": fit_write_seconds, "fit_report_hash_seconds": fit_hash_seconds,
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "internal_seconds_before_marker_write": time.perf_counter() - started},
        "cost_scope": "All eight outputs published before heldout evaluation. Shared fold load is counted once, not per learner. All phase/optimizer timers are nested in GNU whole-process time; cached extraction is excluded."})
    return {"records": len(manifest["records"]), "fits": len(fit_paths), "prediction_rows": len(rows)}


def completed_predictions(study):
    marker = inherited.read_json(study / "prediction_complete.json")
    if marker.get("status") != "complete" or marker.get("heldout_evaluation_performed") is not False or marker["freeze_sha256"] != inherited.digest(study / "freeze.json"):
        raise ValueError("The complete fixed prediction barrier is absent")
    manifest, frozen = check(study)
    records = {r["id"]: r for r in manifest["records"]}
    expected = {(ident, method) for ident in records for method in METHODS}
    if len(records) != manifest["counts"]["records"] or len(marker["records"]) != len(expected) or {(r["id"], r["method"]) for r in marker["records"]} != expected:
        raise ValueError("Duplicate or missing prediction rows")
    expected_fits = {inherited.relative(study / "fits" / f"{fold}_{model}.json")
        for fold in [*range(manifest["counts"]["folds"]), "all_real"] for model in LEARNERS}
    if len(marker["fits"]) != len(expected_fits) or set(marker["fits"]) != expected_fits:
        raise ValueError("Duplicate or missing fit reports")
    expected_files = expected_fits | {inherited.relative(study / "predictions" / i / f"{m}.{suffix}")
        for i, m in expected for suffix in ("npz", "csv")}
    actual = {inherited.relative(p) for folder in (study / "fits", study / "predictions") for p in folder.rglob("*") if p.is_file()}
    if actual != expected_files or set(marker["artifacts"]) != expected_files:
        raise ValueError("Unbound, missing or unexpected prediction artifact")
    inherited.verify(marker["artifacts"])
    fits = {}
    for name in marker["fits"]:
        report = inherited.read_json(ROOT / name)
        model, fold = report["model"], report["fold"]
        groups, training, heldout, selected = fold_members(manifest, fold)
        train_ids = {r["id"] for r in records.values() if r["fit_group"] in training}
        if (name != inherited.relative(study / "fits" / f"{fold}_{model}.json")
                or set(report["training_groups"]) != training or set(report["heldout_groups"]) != heldout
                or len(report["training_record_ids"]) != len(train_ids) or set(report["training_record_ids"]) != train_ids
                or report["prediction_record_ids"] != [r["id"] for r in selected]
                or report["training_full_group_denominators"] != {g: groups[g]["event_support_seconds"] for g in training}
                or report["training_target_hashes"] != {r["target"]: frozen["inputs"][r["target"]] for r in records.values() if r["id"] in train_ids}):
            raise ValueError("Fit target provenance or group exclusion differs from the fixed folds")
        coefficients = np.asarray(report["coefficients"], float)
        if (coefficients.shape != (3,) or not np.isfinite(coefficients).all() or np.any(coefficients[1:] < 0)
                or any(coefficients[k + 1] != 0 for k in set((0, 1)) - set(ACTIVE[model]))
                or not report["accepted"] or not report["optimizer_success"] or not report["optimizer_called"]
                or report["weighted_target_E"] <= 0 or report["weighted_target_P"] <= 0
                or report["solver_options"] != OPTIONS or report["active_margins"] != list(ACTIVE[model])
                or not np.isfinite([report["objective"], *report["gradient_active"], report["projected_gradient_unit_step_inf"]]).all()
                or not 0 <= report["projected_gradient_unit_step_inf"] <= KKT_TOL):
            raise ValueError("Fit does not satisfy the fixed numerical acceptance")
        fits[name] = report
    for row in marker["records"]:
        record, method = records[row["id"]], row["method"]
        fold = "all_real" if record["role"] == "constructed_mechanism" else record["fold"]
        expected_fit = (inherited.relative(study / "fits" / f"{fold}_{method}.json") if method in LEARNERS else
                        record["previous_predictions"]["E_plus_P"]["fit"] if method in ("n13_full", "n13_restricted") else None)
        if (row["fold"] != fold or row["fit"] != expected_fit or row["event_count"] != record["event_count"]
                or row["archive"] != inherited.relative(study / "predictions" / record["id"] / f"{method}.npz")
                or row["intervals"] != inherited.relative(study / "predictions" / record["id"] / f"{method}.csv")):
            raise ValueError("Prediction owner, event count, fold or source fit is inconsistent")
    return manifest, marker, fits


def summarize(rows):
    """Reuse complete-output scoring, while giving the two binary denominators distinct names."""
    result = inherited.summarize(rows)
    for key in ("ce_numerator", "group_mean_ce", "duration_ce", "defined_ce_groups"):
        result.pop(key)
    by_group = defaultdict(list)
    for row in rows:
        by_group[row["evaluation_group"]].append(row)
    for group in result["group_rows"]:
        group.pop("ce_numerator")
        group.pop("ce")
        members = by_group[group["group"]]
        candidate_support = sum(r["disagreement_candidate_support_seconds"] for r in members)
        nll = (sum(r["conditional_binary_ce_numerator"] for r in members)
               if members[0]["conditional_binary_ce_numerator"] is not None else None)
        group.update(candidate_support_seconds=candidate_support, binary_nll_seconds=nll,
            full_support_choice_risk=inherited.ratio(nll, group["event_support_seconds"]) if nll is not None else None,
            conditional_binary_ce=inherited.ratio(nll, candidate_support) if nll is not None else None)
    full_risks = [g["full_support_choice_risk"] for g in result["group_rows"] if g["full_support_choice_risk"] is not None]
    conditional = [g["conditional_binary_ce"] for g in result["group_rows"] if g["conditional_binary_ce"] is not None]
    available = bool(rows and rows[0]["conditional_binary_ce_numerator"] is not None)
    nll = sum(r["conditional_binary_ce_numerator"] for r in rows) if available else None
    for key in ("disagreement_cells", "disagreement_full_support_seconds", "disagreement_candidate_support_seconds",
                "disagreement_both_wrong_support_seconds", "disagreement_correct_seconds"):
        result[key] = sum(r[key] for r in rows)
    result.update(binary_probabilities_defined=available, binary_nll_seconds=nll,
        group_mean_full_support_choice_risk=float(np.mean(full_risks)) if full_risks else None,
        defined_full_support_risk_groups=len(full_risks),
        duration_full_support_choice_risk=inherited.ratio(nll, result["event_support_seconds"]) if available else None,
        group_mean_conditional_binary_ce=float(np.mean(conditional)) if conditional else None,
        defined_conditional_ce_groups=len(conditional),
        pooled_conditional_binary_ce=inherited.ratio(nll, result["disagreement_candidate_support_seconds"]) if available else None,
        event_supported_groups_without_candidate_support=sum(g["event_support_seconds"] > 0 and g["candidate_support_seconds"] == 0 for g in result["group_rows"]),
        disagreement_duration_accuracy=inherited.ratio(result["disagreement_correct_seconds"], result["disagreement_full_support_seconds"]))
    return result


def summaries(rows):
    groups = defaultdict(list)
    for row in rows:
        groups["population", row["population"], row["method"]].append(row)
        groups["source_group", row["evaluation_group"], row["method"]].append(row)
        level, name = ("dataset", row["dataset"]) if row["role"] == "real_oof" else ("constructed", "all")
        groups[level, name, row["method"]].append(row)
    output = [{"level": level, "name": name, "method": method, **summarize(members)}
        for (level, name, method), members in sorted(groups.items())]
    return {"rows": output, "primary": "both", "model_selection_performed": False,
        "scope": "All eight fixed outputs are retained. The two real datasets are reported separately; constructions do not enter real pools. Primary full-output correctness includes prefix support. Secondary full-support choice risk and candidate-conditional CE have different denominators."}


def assert_existing_metrics(expected, actual):
    for key in ("correct_seconds", "scoreable_seconds", "stable_seconds", "stable_switches", "change_matches", "change_reference_count", "boundary_matches", "boundary_reference_count"):
        if not np.isclose(expected[key], actual[key], rtol=0, atol=1e-9):
            raise ValueError(f"Fixed existing-control metric changed: {key}")
    for kind in ("labelled_trace", "timing_trace"):
        if inherited.compare_metrics(expected, actual)[kind]["lost"] or inherited.compare_metrics(actual, expected)[kind]["lost"]:
            raise ValueError("Fixed existing-control reference identities changed")


def evaluate(study):
    started = time.perf_counter()
    manifest, marker, fits = completed_predictions(study)
    precheck = time.perf_counter() - started
    destination = study / "evaluation"
    destination.mkdir(exist_ok=False)
    index = {(r["id"], r["method"]): r for r in marker["records"]}
    rows, artifacts = [], {}
    read_seconds = evaluation_seconds = write_seconds = hash_seconds = 0.
    for record in manifest["records"]:
        tick = time.perf_counter()
        arrays = inherited.read_evidence(ROOT / record["evidence"], record["duration"])
        reference_file = inherited.read_json(ROOT / record["reference"])
        if reference_file["id"] != record["id"]:
            raise ValueError("Reference identity mismatch")
        reference = reference_file["reference"]
        with np.load(ROOT / record["target"], allow_pickle=False) as archive:
            target = archive["target_seconds"].copy()
        expected_target, support = inherited.cell_targets(arrays["times"], reference, record["duration"])
        if not np.array_equal(target, expected_target) or any(record[k] != v for k, v in support.items()):
            raise ValueError("Fixed soft targets or original support geometry changed")
        prior = {r["method"]: r["metrics"] for r in inherited.read_json(ROOT / record["previous_metrics"])}
        original = inherited.evaluate_intervals(reference, inherited.path_intervals(arrays["times"], arrays["path"], record["duration"]), record["duration"], tolerance=.1, stable_margin=.1)
        assert_existing_metrics(prior["joint_model"], original)
        beta = inherited.read_json(ROOT / record["previous_predictions"]["E_plus_P"]["fit"])["beta"]
        restricted = restricted_n13(arrays["neural"], arrays["projection"], beta)
        candidates = candidate_evidence(arrays["neural"], arrays["projection"])
        read_seconds += time.perf_counter() - tick
        local = []
        for method in METHODS:
            tick = time.perf_counter()
            row_index = index[record["id"], method]
            if method in LEARNERS:
                expected = choose(arrays["neural"], arrays["projection"], fits[row_index["fit"]]["coefficients"])
            elif method == "n13_restricted":
                expected = restricted
            else:
                expected = {**candidates, "path": restricted["full_path"] if method == "n13_full" else candidates["a"] if method == "raw_E" else candidates["b"]}
            with np.load(ROOT / row_index["archive"], allow_pickle=False) as archive:
                if not np.array_equal(archive["times"], arrays["times"]) or not np.array_equal(archive["path"], expected["path"]):
                    raise ValueError("Saved path does not reproduce the fixed prediction")
                if method in LEARNERS or method == "n13_restricted":
                    for key in ("score", "log_choose_E", "log_choose_P", "score_exact_tie", "disagreement_exact_tie"):
                        if not np.array_equal(archive[key], expected[key]):
                            raise ValueError("Saved binary scores or ties changed")
            intervals = inherited.read_intervals(ROOT / row_index["intervals"])
            if intervals != inherited.path_intervals(arrays["times"], expected["path"], record["duration"]):
                raise ValueError("Saved interval path does not reproduce the original-grid output")
            read_seconds += time.perf_counter() - tick
            tick = time.perf_counter()
            metric = inherited.evaluate_intervals(reference, intervals, record["duration"], tolerance=.1, stable_margin=.1)
            existing = {"raw_E": "joint_model", "raw_P": "P_only", "n13_full": "E_plus_P"}
            if method in existing:
                assert_existing_metrics(prior[existing[method]], metric)
            binary = conditional_metrics(arrays["neural"], arrays["projection"], target, expected)
            correct = float(target[np.arange(len(target)), expected["path"]].sum())
            if not np.isclose(correct, metric["correct_seconds"], atol=1e-9, rtol=0):
                raise ValueError("Full output and event-supported correct seconds disagree")
            identity = {k: record[k] for k in ("id", "dataset", "population", "source_group", "role", "fold", "fit_group", "channel", "piece_id", "tempo")}
            local.append({**identity, "method": method,
                "evaluation_group": record["fit_group"] or "constructed:" + record["fingering_group"],
                "event_count": record["event_count"], "event_support_seconds": record["event_support_seconds"],
                "prefix_seconds": record["prefix_seconds"], "prefix_support_seconds": record["prefix_support_seconds"],
                "event_correct_seconds": correct, "event_supported_accuracy": inherited.ratio(correct, record["event_support_seconds"]),
                "ce_numerator": None, "prediction": row_index, "metrics": metric, "original": original,
                **binary, **inherited.compare_metrics(original, metric)})
            evaluation_seconds += time.perf_counter() - tick
        tick = time.perf_counter()
        path = destination / "records" / f"{record['id']}.json"
        inherited.save(path, local)
        write_seconds += time.perf_counter() - tick
        tick = time.perf_counter()
        artifacts[inherited.relative(path)] = inherited.digest(path)
        hash_seconds += time.perf_counter() - tick
        rows.extend(local)
    tick = time.perf_counter()
    report = summaries(rows)
    summary_seconds = time.perf_counter() - tick
    for name, payload in (("per_record.json", rows), ("summaries.json", report)):
        tick = time.perf_counter()
        path = destination / name
        inherited.save(path, payload)
        write_seconds += time.perf_counter() - tick
        tick = time.perf_counter()
        artifacts[inherited.relative(path)] = inherited.digest(path)
        hash_seconds += time.perf_counter() - tick
    tick = time.perf_counter()
    completed_predictions(study)
    postcheck = time.perf_counter() - tick
    result = {"status": "complete", "records": len(manifest["records"]), "method_rows": len(rows), "primary": "both",
        "zero_full_support_records": sum(r["full_support_seconds"] == 0 for r in manifest["records"]),
        "prediction_complete_sha256": inherited.digest(study / "prediction_complete.json"),
        "freeze_sha256": inherited.digest(study / "freeze.json"), "artifacts": artifacts,
        "costs": {"precheck_seconds": precheck, "postcheck_seconds": postcheck,
            "input_and_reproduction_validation_seconds": read_seconds, "evaluation_seconds": evaluation_seconds,
            "summary_seconds": summary_seconds, "output_write_seconds": write_seconds, "output_hash_seconds": hash_seconds,
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "internal_seconds_before_marker_write": time.perf_counter() - started},
        "scope": "All fixed outputs were completed before this evaluation. Cached stages exclude original acoustic/model extraction. Phase timers are nested within external GNU whole-process time. No model selection or fresh-confirmation claim."}
    inherited.save(study / "evaluation_complete.json", result)
    return {k: result[k] for k in ("status", "records", "method_rows", "zero_full_support_records")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "check", "fit_predict", "evaluate"))
    parser.add_argument("--study", type=Path, default=DEFAULT)
    parser.add_argument("--previous", type=Path, default=inherited.DEFAULT)
    args = parser.parse_args()
    study = args.study.resolve()
    if args.stage == "prepare":
        result = prepare(study, args.previous.resolve())
    elif args.stage == "check":
        result = check(study)[0]["counts"]
    else:
        result = globals()[args.stage](study)
    print(inherited.json.dumps(inherited.clean(result), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
