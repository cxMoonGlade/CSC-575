"""Fixed nonnegative global score fusion with source-group out-of-fold fitting."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import importlib.metadata
import json
from pathlib import Path
import resource
import shutil
import sys
import time

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "whole_change_2026-12-06"
sys.path[:0] = [str(ROOT), str(HERE), str(PRIOR)]
from anchor_temporal import clean, digest, geometry, save
from identity_pair_diagnostic import read_evidence
from third_state_exposed import compare_metrics
from chordrec.complement_decode import path_intervals
from chordrec.model import LABELS
from chordrec.run import read_intervals, save_intervals
from chordrec.strum_metrics import evaluate_intervals

DEFAULT = ROOT / "results/whole_change/grouped_identity"
ANCHOR = ROOT / "results/whole_change/anchor_temporal"
PROTOCOL = HERE / "grouped_identity_protocol.md"
METHODS = ("E_only", "P_only", "E_plus_P")
ACTIVE = {"E_only": [0], "P_only": [1], "E_plus_P": [0, 1]}
OPTIONS = {"ftol": 1e-12, "gtol": 1e-8, "maxiter": 1000}
KKT_TOL = 1e-6


def relative(path):
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def read_json(path):
    return json.loads(Path(path).read_text())


def verify(hashes):
    for name, expected in hashes.items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"Frozen input changed: {name}")


def assign_folds(records, *, production=True):
    """Namespace groups before hashing; targets never enter assignment."""
    groups = defaultdict(list)
    for record in records:
        if record["dataset"] == "constructed":
            record.update(fit_group=None, fold=None, role="constructed_mechanism")
            continue
        if record["dataset"] not in ("klangio", "idmt"):
            raise ValueError("Unknown real dataset")
        group = record["dataset"] + ":" + record["source_group"]
        record.update(fit_group=group, role="real_oof")
        groups[group].append(record)
    if production:
        if Counter(r["dataset"] for r in records) != {"klangio": 162, "idmt": 256, "constructed": 704}:
            raise ValueError("Expected 418 real and 704 constructed records")
        if Counter(g.split(":")[0] for g in groups) != {"klangio": 81, "idmt": 64}:
            raise ValueError("Expected 81 performances and 64 pieces")
        for group, members in groups.items():
            if group.startswith("klangio:"):
                if len(members) != 2 or {r["channel"] for r in members} != {"phone", "line"}:
                    raise ValueError("A Klangio performance must keep both channels")
            elif len(members) != 4 or {(r["channel"], r["tempo"]) for r in members} != {(c, t) for c in ("acoustic_mic", "ibanez") for t in ("slow", "fast")}:
                raise ValueError("An IDMT piece must keep both instruments and tempi")
    output = []
    for dataset in ("klangio", "idmt"):
        ordered = sorted((g for g in groups if g.startswith(dataset + ":")),
                         key=lambda g: (hashlib.sha256(("20261208|" + g).encode("utf-8")).hexdigest(), g))
        for index, group in enumerate(ordered):
            fold = index % 5
            for record in groups[group]:
                record["fold"] = fold
            output.append({"group": group, "dataset": dataset, "fold": fold,
                "assignment_sha256": hashlib.sha256(("20261208|" + group).encode("utf-8")).hexdigest(),
                "members": sorted(r["id"] for r in groups[group])})
    return output


def cell_targets(times, reference, duration):
    """Keep mixed cells and all zero-support cells; prefix has no event loss."""
    times = np.asarray(times, float)
    structure = geometry(times, np.zeros(len(times), int), duration)
    targets = np.zeros((len(times), 24), np.float64)
    previous = 0.0
    for start, end, label in reference:
        if not np.isfinite([start, end]).all() or start < previous or not 0 <= start < end <= duration or label not in LABELS[:24]:
            raise ValueError("Invalid supported reference")
        previous = end
        targets[:, LABELS.index(label)] += np.maximum(0., np.minimum(structure["ends"], end) - np.maximum(times, start))
    prefix = float(times[0]) if len(times) else float(duration)
    prefix_support = sum(max(0., min(b, prefix) - a) for a, b, _ in reference if a < prefix)
    full_support = sum(b - a for a, b, _ in reference)
    if not np.isclose(targets.sum() + prefix_support, full_support, atol=1e-9, rtol=0):
        raise ValueError("Event and prefix support do not partition the reference")
    if len(times) and np.any(targets.sum(axis=1) > structure["ends"] - times + 1e-9):
        raise ValueError("Target overlap exceeds a complete event cell")
    return targets, {"event_support_seconds": float(targets.sum()), "prefix_seconds": prefix,
        "prefix_support_seconds": float(prefix_support), "full_support_seconds": float(full_support),
        "zero_support_cells": int(np.count_nonzero(targets.sum(axis=1) == 0)),
        "mixed_cells": int(np.count_nonzero(np.count_nonzero(targets > 0, axis=1) > 1))}


def predict(neural, projection, beta):
    """Prediction accepts only original scores and two global coefficients."""
    e, p, beta = np.asarray(neural, float), np.asarray(projection, float), np.asarray(beta, float)
    if e.ndim != 2 or e.shape[1:] != (24,) or p.shape != e.shape or beta.shape != (2,) or np.any(beta < 0) or not all(np.isfinite(x).all() for x in (e, p, beta)):
        raise ValueError("Invalid score-fusion inputs")
    logits = beta[0] * e + beta[1] * p
    if not np.isfinite(logits).all():
        raise ValueError("Nonfinite fused logits")
    log_probabilities = logits - logsumexp(logits, axis=1, keepdims=True)
    path = np.argmax(logits, axis=1)
    top_counts = np.count_nonzero(logits == np.max(logits, axis=1, keepdims=True), axis=1) if len(logits) else np.empty(0, int)
    return path, log_probabilities, top_counts


def objective(beta_active, features, weights, active):
    """Group-normalized CE plus half the squared total nonnegative scale."""
    beta = np.asarray(beta_active, float)
    x = features[:, :, active]
    logits = np.einsum("nck,k->nc", x, beta)
    logp = logits - logsumexp(logits, axis=1, keepdims=True)
    data_loss = -float(np.sum(weights * logp))
    residual = np.exp(logp) * weights.sum(axis=1, keepdims=True) - weights
    gradient = np.einsum("nc,nck->k", residual, x) + beta.sum()
    value = data_loss + .5 * float(beta.sum() ** 2)
    if not np.isfinite(value) or not np.isfinite(gradient).all():
        raise ValueError("Nonfinite optimization objective")
    return value, gradient


def fit_model(features, weights, method):
    if method not in ACTIVE or features.ndim != 3 or features.shape[1:] != (24, 2) or weights.shape != features.shape[:2] or not np.isfinite(features).all() or not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError("Invalid training arrays or fixed ablation")
    active = ACTIVE[method]
    started = time.perf_counter()
    result = minimize(objective, np.ones(len(active)), args=(features, weights, active), jac=True,
                      method="L-BFGS-B", bounds=[(0., None)] * len(active), options=OPTIONS)
    beta = np.zeros(2)
    beta[active] = result.x
    finite_beta = bool(np.isfinite(beta).all())
    if finite_beta:
        try:
            value, gradient = objective(result.x, features, weights, active)
            residual = float(np.max(np.abs(result.x - np.maximum(0., result.x - gradient))))
        except ValueError:
            value, gradient, residual = None, None, None
    else:
        value, gradient, residual = None, None, None
    penalty = .5 * float(result.x.sum() ** 2) if finite_beta else None
    accepted = bool(result.success and finite_beta and np.all(beta >= 0) and value is not None
                    and residual is not None and np.isfinite(residual) and residual <= KKT_TOL)
    return {"method": method, "beta": beta.tolist(), "active_features": active,
        "accepted": accepted, "optimizer_success": bool(result.success), "status": int(result.status),
        "message": str(result.message), "iterations": int(result.nit), "function_evaluations": int(result.nfev),
        "objective": value, "data_loss_sum_groups": value - penalty if value is not None else None,
        "penalty": penalty, "gradient_active": gradient.tolist() if gradient is not None else None,
        "finite_numerical_result": value is not None and residual is not None and finite_beta,
        "projected_gradient_unit_step_inf": residual, "kkt_at_gtol": residual is not None and residual <= OPTIONS["gtol"],
        "kkt_acceptance_tolerance": KKT_TOL, "solver_options": OPTIONS,
        "initial_active_coefficients": [1.] * len(active), "penalty_definition": "0.5 * sum(active_beta)**2",
        "fit_seconds": time.perf_counter() - started}


def source_paths():
    return [Path(__file__), PROTOCOL, ROOT / "tests/test_grouped_identity.py",
            HERE / "anchor_temporal.py", HERE / "identity_pair_diagnostic.py", PRIOR / "third_state_exposed.py",
            *sorted((ROOT / "chordrec").glob("*.py"))]


def prepare(study, anchor=ANCHOR):
    started = time.perf_counter()
    if study.exists():
        raise FileExistsError("Use a new study directory; preserve incomplete attempts")
    old = read_json(anchor / "manifest.json")
    old_freeze = read_json(anchor / "freeze.json")
    complete = read_json(anchor / "annotation_complete.json")
    if complete.get("status") != "complete" or digest(anchor / "freeze.json") != complete["freeze_sha256"] or digest(anchor / "manifest.json") != old_freeze["manifest_sha256"]:
        raise ValueError("Invalid inherited temporal-study binding")
    inputs = {relative(anchor / name): digest(anchor / name) for name in ("manifest.json", "freeze.json", "annotation_complete.json")}
    render_path = ROOT / "results/whole_change/controlled/render_manifest.json"
    verify({relative(render_path): old_freeze["acoustic_inputs"][relative(render_path)]})
    render = read_json(render_path)
    protocol_path = ROOT / "docs/research/whole_change_2026-12-06/controlled_protocol.json"
    verify({relative(protocol_path): render["protocol_sha256"]})
    construction = {r["id"]: r for r in read_json(protocol_path)["clips"]}
    inputs.update({relative(render_path): digest(render_path), relative(protocol_path): digest(protocol_path)})
    records = []
    for source in old["records"]:
        record = {key: source[key] for key in ("id", "dataset", "population", "source_group", "channel", "piece_id", "tempo", "duration", "evidence", "evidence_sha256", "audio_sha256")}
        if source["evidence_sha256"] != old_freeze["acoustic_inputs"][source["evidence"]]:
            raise ValueError("Evidence is not bound to the inherited freeze")
        annotation = relative(anchor / "annotations/records" / f"{source['id']}.json")
        inputs[annotation] = complete["artifacts"][annotation]
        inputs[source["evidence"]] = source["evidence_sha256"]
        record.update(annotation=annotation, annotation_sha256=inputs[annotation])
        if source["dataset"] == "constructed":
            clip = construction[source["id"]]
            record.update(construction_pair=clip["pair_id"], fingering_group=clip["cross_instrument_group"],
                          construction_sources=sorted({clip["anchor_source"], clip["other_source"]}))
        records.append(record)
    if len({r["id"] for r in records}) != len(records):
        raise ValueError("Repeated input record")
    groups = assign_folds(records)
    controls = [r for r in records if r["dataset"] == "constructed"]
    if len({r["fingering_group"] for r in controls}) != 22 or len({s for r in controls for s in r["construction_sources"]}) != 88:
        raise ValueError("Constructed source dependencies changed")
    tick = time.perf_counter()
    verify(inputs)
    verify_seconds = time.perf_counter() - tick
    sources = {relative(p): digest(p) for p in source_paths()}
    study.mkdir(parents=True)
    for record in records:
        arrays = read_evidence(ROOT / record["evidence"], record["duration"])
        annotation = read_json(ROOT / record["annotation"])
        if annotation["id"] != record["id"]:
            raise ValueError("Annotation identity mismatch")
        reference = annotation["reference_attachment"]["normalized_reference"]
        target, support = cell_targets(arrays["times"], reference, record["duration"])
        record.update(support, event_count=len(arrays["times"]))
        target_path = study / "targets" / f"{record['id']}.npz"
        target_path.parent.mkdir(exist_ok=True)
        np.savez_compressed(target_path, target_seconds=target)
        reference_path = study / "references" / f"{record['id']}.json"
        old_joint = next(r for r in annotation["old_method_metrics_and_identity_traces"] if r["method"] == "joint_model")
        save(reference_path, {"id": record["id"], "reference": reference, "old_joint_metrics": old_joint})
        record.update(target=relative(target_path), reference=relative(reference_path))
        for path in (target_path, reference_path):
            inputs[relative(path)] = digest(path)
    by_id = {r["id"]: r for r in records}
    for group in groups:
        group["event_support_seconds"] = sum(by_id[i]["event_support_seconds"] for i in group["members"])
        group["prefix_support_seconds"] = sum(by_id[i]["prefix_support_seconds"] for i in group["members"])
    if sum(r["event_count"] for r in records) != 43052 or sum(r["full_support_seconds"] == 0 for r in records) != 26:
        raise ValueError("Event or zero-support inventory changed")
    manifest = {"schema": "grouped_identity_manifest_v1", "records": records, "groups": groups,
        "counts": {"records": 1122, "real_records": 418, "constructed_records": 704, "groups": 145, "folds": 5, "fits": 18,
                   "events": 43052, "zero_full_support_records": 26}, "methods": list(METHODS),
        "interpretation": "Previously exposed material; source-group OOF estimation, not fresh confirmation. Constructed clips never train any model."}
    save(study / "manifest.json", manifest)
    inputs[relative(study / "manifest.json")] = digest(study / "manifest.json")
    for name, expected in sources.items():
        path = study / "source_snapshot" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, path)
        if digest(path) != expected:
            raise ValueError("Source changed during preparation")
    save(study / "freeze.json", {"schema": "grouped_identity_freeze_v1", "sources": sources, "inputs": inputs,
        "versions": {name: importlib.metadata.version(name) for name in ("numpy", "scipy", "threadpoolctl", "mir_eval")},
        "python": sys.version, "input_validation_seconds_nested": verify_seconds,
        "internal_seconds_before_freeze_write": time.perf_counter() - started,
        "scope": "All exposed references construct fixed training targets and group denominators before fitting. No data-dependent fold or model choice."})
    return manifest["counts"]


def check(study):
    frozen = read_json(study / "freeze.json")
    if frozen["schema"] != "grouped_identity_freeze_v1":
        raise ValueError("Unknown grouped study freeze")
    verify(frozen["sources"])
    verify(frozen["inputs"])
    for name, expected in frozen["sources"].items():
        if digest(study / "source_snapshot" / name) != expected:
            raise ValueError("Source snapshot changed")
    for name, version in frozen["versions"].items():
        if importlib.metadata.version(name) != version:
            raise ValueError("Numerical package version changed")
    return read_json(study / "manifest.json"), frozen


def training_arrays(records, groups, train_groups, heldout_groups, *, loader=None):
    """Load targets only for this fit's training groups; retain zero groups."""
    if set(train_groups) & set(heldout_groups) or not set(train_groups) <= set(groups):
        raise ValueError("Training and heldout groups overlap or are unknown")
    selected = [r for r in records if r["fit_group"] in train_groups]
    if any(r["dataset"] == "constructed" for r in selected):
        raise ValueError("Constructed clips cannot enter fitting")
    features, weights, loaded, support = [], [], [], defaultdict(float)
    for record in selected:
        arrays = read_evidence(ROOT / record["evidence"], record["duration"])
        if loader is None:
            with np.load(ROOT / record["target"], allow_pickle=False) as archive:
                target = archive["target_seconds"].copy()
        else:
            target = loader(record)
        target = np.asarray(target, float)
        if target.shape != arrays["neural"].shape or not np.isfinite(target).all() or np.any(target < 0):
            raise ValueError("Invalid fixed training target")
        denominator = groups[record["fit_group"]]["event_support_seconds"]
        if not np.isfinite(denominator) or denominator < 0 or (denominator == 0 and np.any(target)):
            raise ValueError("Nonzero targets in a zero-support training group")
        support[record["fit_group"]] += float(target.sum())
        features.append(np.stack([arrays["neural"], arrays["projection"]], axis=2))
        weights.append(target / denominator if denominator > 0 else np.zeros_like(target))
        loaded.append(record["id"])
    if not features:
        raise ValueError("No training records")
    for group in train_groups:
        if ({r["id"] for r in selected if r["fit_group"] == group} != set(groups[group]["members"])
                or not np.isclose(support[group], groups[group]["event_support_seconds"], atol=1e-9, rtol=0)):
            raise ValueError("Training members or total target support differ from the frozen denominator")
    return np.concatenate(features), np.concatenate(weights), loaded


def fit_predict(study):
    from threadpoolctl import threadpool_limits
    started = time.perf_counter()
    manifest, frozen = check(study)
    validation_seconds = time.perf_counter() - started
    destination = study / "predictions"
    destination.mkdir(exist_ok=False)
    groups = {g["group"]: g for g in manifest["groups"]}
    real = [r for r in manifest["records"] if r["role"] == "real_oof"]
    controls = [r for r in manifest["records"] if r["role"] == "constructed_mechanism"]
    files, fits, rows, fold_costs = {}, [], [], []
    fit_report_write_seconds = fit_report_hash_seconds = 0.
    with threadpool_limits(limits=1):
        for fold in [*range(manifest["counts"]["folds"]), "all_real"]:
            heldout = {g for g, v in groups.items() if v["fold"] == fold} if fold != "all_real" else set()
            train = set(groups) - heldout
            selected = [r for r in real if r["fit_group"] in heldout] if fold != "all_real" else controls
            tick = time.perf_counter()
            features, weights, loaded = training_arrays(real, groups, train, heldout)
            load_seconds = time.perf_counter() - tick
            fold_costs.append({"fold": fold, "shared_training_load_seconds": load_seconds})
            for method in METHODS:
                try:
                    model = fit_model(features, weights, method)
                except Exception as error:
                    save(study / "fit_failure.json", {"method": method, "fold": fold,
                        "training_groups": sorted(train), "heldout_groups": sorted(heldout),
                        "training_record_ids": loaded, "exception_type": type(error).__name__, "exception": str(error),
                        "reason": "Fixed optimization raised an exception; no retry or method revision."})
                    raise
                model.update(fold=fold, training_groups=sorted(train), heldout_groups=sorted(heldout),
                    training_record_ids=loaded, prediction_record_ids=[r["id"] for r in selected],
                    training_target_hashes={r["target"]: frozen["inputs"][r["target"]] for r in real if r["id"] in loaded},
                    group_denominators={g: groups[g]["event_support_seconds"] for g in sorted(train)},
                    positive_support_groups=sum(groups[g]["event_support_seconds"] > 0 for g in train),
                    zero_support_groups=sum(groups[g]["event_support_seconds"] == 0 for g in train),
                    shared_fold_training_load_seconds=load_seconds)
                model_path = study / "fits" / f"{fold}_{method}.json"
                tick = time.perf_counter()
                save(model_path, model)
                fit_report_write_seconds += time.perf_counter() - tick
                tick = time.perf_counter()
                files[relative(model_path)] = digest(model_path)
                fit_report_hash_seconds += time.perf_counter() - tick
                fits.append(relative(model_path))
                if not model["accepted"]:
                    save(study / "fit_failure.json", {"model": relative(model_path), "reason": "Fixed optimizer or independent KKT check failed; no retry or method revision.", "fit": model})
                    raise RuntimeError("Fixed optimization did not satisfy the predeclared checks")
                for record in selected:
                    tick = time.perf_counter()
                    arrays = read_evidence(ROOT / record["evidence"], record["duration"])
                    read_seconds = time.perf_counter() - tick
                    tick = time.perf_counter()
                    path, logp, ties = predict(arrays["neural"], arrays["projection"], model["beta"])
                    if method == "E_only" and model["beta"][0] > 0 and not np.array_equal(path, arrays["path"]):
                        raise ValueError("Positive E-only coefficient changed the original event argmax")
                    intervals = path_intervals(arrays["times"], path, record["duration"])
                    predict_seconds = time.perf_counter() - tick
                    folder = destination / record["id"]
                    folder.mkdir(exist_ok=True)
                    tick = time.perf_counter()
                    archive, csv_path = folder / f"{method}.npz", folder / f"{method}.csv"
                    np.savez_compressed(archive, times=arrays["times"], path=path, log_probabilities=logp, exact_top_counts=ties)
                    save_intervals(csv_path, intervals)
                    if method == METHODS[0]:
                        original = folder / "joint_model.csv"
                        save_intervals(original, path_intervals(arrays["times"], arrays["path"], record["duration"]))
                    write_seconds = time.perf_counter() - tick
                    tick = time.perf_counter()
                    for file in (archive, csv_path):
                        files[relative(file)] = digest(file)
                    if method == METHODS[0]:
                        files[relative(original)] = digest(original)
                    hash_seconds = time.perf_counter() - tick
                    rows.append({"id": record["id"], "method": method, "fold": fold, "fit": relative(model_path),
                        "archive": relative(archive), "intervals": relative(csv_path), "event_count": len(path),
                        "tied_events": int(np.count_nonzero(ties > 1)), "uniform_beta": model["beta"] == [0., 0.],
                        "evidence_read_seconds": read_seconds, "prediction_seconds": predict_seconds,
                        "output_write_seconds": write_seconds, "output_hash_seconds": hash_seconds})
            del features, weights
    expected = {(r["id"], m) for r in manifest["records"] for m in METHODS}
    if len(rows) != len(expected) or {(r["id"], r["method"]) for r in rows} != expected or len(fits) != manifest["counts"]["fits"]:
        raise ValueError("Incomplete fixed fit or prediction coverage")
    tick = time.perf_counter()
    check(study)
    post_validation_seconds = time.perf_counter() - tick
    save(study / "prediction_complete.json", {"status": "complete", "records": rows, "fits": fits, "artifacts": files,
        "freeze_sha256": digest(study / "freeze.json"), "heldout_evaluation_performed": False,
        "pre_validation_seconds": validation_seconds, "post_validation_seconds": post_validation_seconds,
        "shared_fold_costs": fold_costs, "fit_report_write_seconds": fit_report_write_seconds,
        "fit_report_hash_seconds": fit_report_hash_seconds,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "internal_seconds_before_marker_write": time.perf_counter() - started,
        "cost_scope": "Cached evidence. Fit load timing is shared by three ablations and must be counted once per fold; optimizer and prediction times are nested in whole-process wall. GNU time includes startup/final publication."})
    return {"fits": len(fits), "prediction_rows": len(rows), "records": len(manifest["records"])}


def completed_predictions(study):
    """Validate the all-output barrier before decoding any heldout targets."""
    marker = read_json(study / "prediction_complete.json")
    if marker.get("status") != "complete" or marker.get("heldout_evaluation_performed") is not False or marker["freeze_sha256"] != digest(study / "freeze.json"):
        raise ValueError("Predictions are not completely published")
    manifest, frozen = check(study)
    records = {r["id"]: r for r in manifest["records"]}
    expected = {(i, method) for i in records for method in METHODS}
    rows = marker["records"]
    if len(records) != manifest["counts"]["records"] or len(rows) != len(expected) or {(r["id"], r["method"]) for r in rows} != expected:
        raise ValueError("Incomplete or duplicate prediction index")
    groups = {g["group"]: g for g in manifest["groups"]}
    expected_fits = {relative(study / "fits" / f"{fold}_{m}.json") for fold in [*range(manifest["counts"]["folds"]), "all_real"] for m in METHODS}
    if len(marker["fits"]) != manifest["counts"]["fits"] or set(marker["fits"]) != expected_fits:
        raise ValueError("Incomplete or duplicate fit index")
    expected_files = set(expected_fits)
    for record in records.values():
        folder = study / "predictions" / record["id"]
        expected_files.add(relative(folder / "joint_model.csv"))
        for method in METHODS:
            expected_files.update(relative(folder / f"{method}.{suffix}") for suffix in ("csv", "npz"))
    if set(marker["artifacts"]) != expected_files:
        raise ValueError("Prediction artifact inventory differs from the fixed outputs")
    actual_files = {relative(p) for folder in (study / "fits", study / "predictions") for p in folder.rglob("*") if p.is_file()}
    if actual_files != expected_files:
        raise ValueError("Unexpected or missing files in the published prediction inventory")
    verify(marker["artifacts"])
    fits = {}
    for name in marker["fits"]:
        fit = read_json(ROOT / name)
        method, fold = fit["method"], fit["fold"]
        if name != relative(study / "fits" / f"{fold}_{method}.json"):
            raise ValueError("Fit path identity mismatch")
        heldout = {g for g, v in groups.items() if v["fold"] == fold} if fold != "all_real" else set()
        training = set(groups) - heldout
        selected = {r["id"] for r in records.values() if (r["role"] == "constructed_mechanism" if fold == "all_real" else r["fit_group"] in heldout)}
        training_ids = {r["id"] for r in records.values() if r["fit_group"] in training}
        expected_hashes = {r["target"]: frozen["inputs"][r["target"]] for r in records.values() if r["id"] in training_ids}
        if (set(fit["training_groups"]) != training or set(fit["heldout_groups"]) != heldout
                or len(fit["training_record_ids"]) != len(training_ids) or set(fit["training_record_ids"]) != training_ids
                or len(fit["prediction_record_ids"]) != len(selected) or set(fit["prediction_record_ids"]) != selected
                or fit["training_target_hashes"] != expected_hashes
                or fit["group_denominators"] != {g: groups[g]["event_support_seconds"] for g in training}):
            raise ValueError("Fit training/heldout membership differs from the fixed fold")
        beta = np.asarray(fit["beta"], float)
        inactive = sorted(set(range(2)) - set(ACTIVE[method]))
        if (beta.shape != (2,) or not np.isfinite(beta).all() or np.any(beta < 0) or np.any(beta[inactive] != 0)
                or not fit["accepted"] or not fit["optimizer_success"]
                or not np.isfinite([fit["objective"], *fit["gradient_active"], fit["projected_gradient_unit_step_inf"]]).all()
                or not 0 <= fit["projected_gradient_unit_step_inf"] <= KKT_TOL
                or fit["solver_options"] != OPTIONS or fit["active_features"] != ACTIVE[method]):
            raise ValueError("A fit did not satisfy the fixed numerical checks")
        fits[name] = fit
    for row in rows:
        record = records[row["id"]]
        fold = "all_real" if record["role"] == "constructed_mechanism" else record["fold"]
        folder = study / "predictions" / record["id"]
        if (row["fold"] != fold or row["event_count"] != record["event_count"]
                or row["fit"] != relative(study / "fits" / f"{fold}_{row['method']}.json")
                or row["archive"] != relative(folder / f"{row['method']}.npz")
                or row["intervals"] != relative(folder / f"{row['method']}.csv")):
            raise ValueError("Prediction record geometry or ownership mismatch")
    return manifest, marker, fits


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator > 0 else None


def summarize(rows):
    """Aggregate real source groups or dependent construction groups explicitly."""
    totals = {key: sum(r["metrics"][key] for r in rows) for key in (
        "correct_seconds", "scoreable_seconds", "stable_seconds", "stable_switches", "change_matches",
        "change_reference_count", "boundary_matches", "boundary_reference_count")}
    original = {key: sum(r["original"][key] for r in rows) for key in totals}
    groups = defaultdict(list)
    for row in rows:
        groups[row["evaluation_group"]].append(row)
    group_rows = []
    for group, members in sorted(groups.items()):
        denominator = sum(r["event_support_seconds"] for r in members)
        nll = sum(r["ce_numerator"] for r in members) if members[0]["ce_numerator"] is not None else None
        correct = sum(r["event_correct_seconds"] for r in members)
        full_correct = sum(r["metrics"]["correct_seconds"] for r in members)
        full_support = sum(r["metrics"]["scoreable_seconds"] for r in members)
        group_rows.append({"group": group, "members": [r["id"] for r in members],
            "event_support_seconds": denominator, "ce_numerator": nll,
            "ce": ratio(nll, denominator) if nll is not None else None,
            "event_supported_accuracy": ratio(correct, denominator),
            "duration_accuracy": ratio(full_correct, full_support)})
    defined_ce = [g["ce"] for g in group_rows if g["ce"] is not None]
    defined_event = [g["event_supported_accuracy"] for g in group_rows if g["event_supported_accuracy"] is not None]
    defined_full = [g["duration_accuracy"] for g in group_rows if g["duration_accuracy"] is not None]
    event_support = sum(r["event_support_seconds"] for r in rows)
    ce_numerator = sum(r["ce_numerator"] for r in rows) if rows and rows[0]["ce_numerator"] is not None else None
    labelled_lost = sum(len(r["labelled_trace"]["lost"]) for r in rows)
    timing_lost = sum(len(r["timing_trace"]["lost"]) for r in rows)
    return {"records": len(rows), "groups": len(groups), "group_rows": group_rows,
        "zero_full_support_records": sum(r["metrics"]["scoreable_seconds"] == 0 for r in rows),
        "zero_event_support_records": sum(r["event_support_seconds"] == 0 for r in rows),
        "zero_event_support_groups": sum(g["event_support_seconds"] == 0 for g in group_rows),
        "defined_ce_groups": len(defined_ce), "group_mean_ce": float(np.mean(defined_ce)) if defined_ce else None,
        "duration_ce": ratio(ce_numerator, event_support) if ce_numerator is not None else None,
        "event_support_seconds": event_support, "ce_numerator": ce_numerator,
        "event_correct_seconds": sum(r["event_correct_seconds"] for r in rows),
        "event_supported_accuracy": ratio(sum(r["event_correct_seconds"] for r in rows), event_support),
        "group_mean_event_supported_accuracy": float(np.mean(defined_event)) if defined_event else None,
        "group_mean_duration_accuracy": float(np.mean(defined_full)) if defined_full else None,
        "prefix_seconds": sum(r["prefix_seconds"] for r in rows),
        "prefix_support_seconds": sum(r["prefix_support_seconds"] for r in rows),
        "duration_accuracy": ratio(totals["correct_seconds"], totals["scoreable_seconds"]),
        **totals, "original": original,
        "labelled_identity_lost": labelled_lost, "timing_identity_lost": timing_lost,
        **{f"{kind}_identity_{action}": sum(len(r[f"{kind}_trace"][action]) for r in rows)
           for kind in ("labelled", "timing") for action in ("new", "reassigned")},
        "files_losing_labelled_identities": [r["id"] for r in rows if r["labelled_trace"]["lost"]],
        "files_losing_timing_identities": [r["id"] for r in rows if r["timing_trace"]["lost"]],
        "correct_seconds_delta": totals["correct_seconds"] - original["correct_seconds"],
        "stable_switches_delta": totals["stable_switches"] - original["stable_switches"],
        "strong_output_criterion": bool(totals["scoreable_seconds"] > 0
            and totals["stable_switches"] < original["stable_switches"]
            and totals["correct_seconds"] >= original["correct_seconds"] - 1e-9
            and labelled_lost == 0 and timing_lost == 0)}


def summaries(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[("population", row["population"], row["method"])].append(row)
        groups[("source_group", row["evaluation_group"], row["method"])].append(row)
        if row["role"] == "real_oof":
            groups[("dataset", row["dataset"], row["method"])].append(row)
        else:
            groups[("constructed", "all", row["method"])].append(row)
    output = [{"level": level, "name": name, "method": method, **summarize(members)}
              for (level, name, method), members in sorted(groups.items())]
    contrasts = []
    for dataset in ("klangio", "idmt"):
        pool = {r["method"]: r for r in output if r["level"] == "dataset" and r["name"] == dataset}
        if not pool:
            continue
        delta = {m: (pool["E_plus_P"]["group_mean_ce"] - pool[m]["group_mean_ce"]
                     if pool["E_plus_P"]["group_mean_ce"] is not None and pool[m]["group_mean_ce"] is not None else None)
                 for m in ("E_only", "P_only")}
        contrasts.append({"dataset": dataset, "dual_minus_single_group_mean_ce": delta,
            "comparison": {m: ("undefined" if d is None else "lower" if d < -1e-9 else "higher" if d > 1e-9 else "numerically_equal") for m, d in delta.items()},
            "dual_better_than_both": all(d is not None and d < -1e-9 for d in delta.values()),
            "numerical_comparison_tolerance": 1e-9})
    return {"rows": output, "primary_ce_contrasts": contrasts,
        "scope": "Real datasets are reported separately under group OOF. Constructed clips are a dependent all-real-fit mechanism check; they never enter real-data pools. No model is selected from these outcomes."}


def evaluate(study):
    started = time.perf_counter()
    manifest, marker, fits = completed_predictions(study)
    validation_seconds = time.perf_counter() - started
    destination = study / "evaluation"
    destination.mkdir(exist_ok=False)
    index = {(r["id"], r["method"]): r for r in marker["records"]}
    rows, artifacts = [], {}
    read_seconds = scoring_seconds = writing_seconds = hashing_seconds = 0.
    for record in manifest["records"]:
        tick = time.perf_counter()
        reference_file = read_json(ROOT / record["reference"])
        if reference_file["id"] != record["id"]:
            raise ValueError("Reference identity mismatch")
        reference = reference_file["reference"]
        with np.load(ROOT / record["target"], allow_pickle=False) as archive:
            target = archive["target_seconds"]
        arrays = read_evidence(ROOT / record["evidence"], record["duration"])
        expected_target, support = cell_targets(arrays["times"], reference, record["duration"])
        if not np.array_equal(target, expected_target) or any(record[k] != v for k, v in support.items()):
            raise ValueError("Prepared targets or support no longer match reference geometry")
        baseline = read_intervals(study / "predictions" / record["id"] / "joint_model.csv")
        if baseline != path_intervals(arrays["times"], arrays["path"], record["duration"]):
            raise ValueError("Original neural output changed")
        read_seconds += time.perf_counter() - tick
        tick = time.perf_counter()
        original = evaluate_intervals(reference, baseline, record["duration"], tolerance=.1, stable_margin=.1)
        prior = reference_file["old_joint_metrics"]
        for key in ("correct_seconds", "scoreable_seconds", "stable_seconds", "stable_switches", "change_matches", "change_reference_count", "boundary_matches", "boundary_reference_count"):
            if not np.isclose(original[key], prior[key], rtol=0, atol=1e-9):
                raise ValueError(f"Inherited original metric differs: {record['id']}/{key}")
        for kind in ("labelled_trace", "timing_trace"):
            if compare_metrics(prior, original)[kind]["lost"] or compare_metrics(original, prior)[kind]["lost"]:
                raise ValueError("Inherited original reference-match identity differs")
        scoring_seconds += time.perf_counter() - tick
        local = []
        for method in ("joint_model", *METHODS):
            tick = time.perf_counter()
            if method == "joint_model":
                path, logp, metric, row_index = arrays["path"], None, original, None
            else:
                row_index = index[record["id"], method]
                with np.load(ROOT / row_index["archive"], allow_pickle=False) as archive:
                    path, logp = archive["path"], archive["log_probabilities"]
                    expected = predict(arrays["neural"], arrays["projection"], fits[row_index["fit"]]["beta"])
                    if not np.array_equal(archive["times"], arrays["times"]) or not all(np.array_equal(a, b) for a, b in zip((path, logp, archive["exact_top_counts"]), expected)):
                        raise ValueError("Saved prediction does not reproduce its frozen coefficients")
                intervals = read_intervals(ROOT / row_index["intervals"])
                if intervals != path_intervals(arrays["times"], path, record["duration"]):
                    raise ValueError("Saved decoded intervals differ from the complete event path")
            read_seconds += time.perf_counter() - tick
            tick = time.perf_counter()
            if method != "joint_model":
                metric = evaluate_intervals(reference, intervals, record["duration"], tolerance=.1, stable_margin=.1)
            numerator = -float(np.sum(target * logp)) if logp is not None else None
            event_correct = float(target[np.arange(len(path)), path].sum())
            if not np.isclose(event_correct, metric["correct_seconds"], atol=1e-9, rtol=0):
                raise ValueError("Full correctness differs from event correctness despite the fixed N prefix")
            identity = {k: record[k] for k in ("id", "dataset", "population", "source_group", "role", "fold", "fit_group", "channel", "piece_id", "tempo")}
            local.append({**identity, "method": method,
                "evaluation_group": record["fit_group"] or "constructed:" + record["fingering_group"],
                "event_count": record["event_count"], "event_support_seconds": record["event_support_seconds"],
                "prefix_seconds": record["prefix_seconds"], "prefix_support_seconds": record["prefix_support_seconds"],
                "prefix_correct_seconds": 0., "ce_numerator": numerator,
                "ce": ratio(numerator, record["event_support_seconds"]) if numerator is not None else None,
                "event_correct_seconds": event_correct,
                "event_supported_accuracy": ratio(event_correct, record["event_support_seconds"]),
                "prediction": row_index, "metrics": metric, "original": original, **compare_metrics(original, metric)})
            scoring_seconds += time.perf_counter() - tick
        tick = time.perf_counter()
        path = destination / "records" / f"{record['id']}.json"
        save(path, local)
        writing_seconds += time.perf_counter() - tick
        tick = time.perf_counter()
        artifacts[relative(path)] = digest(path)
        hashing_seconds += time.perf_counter() - tick
        rows.extend(local)
    tick = time.perf_counter()
    report = summaries(rows)
    summary_seconds = time.perf_counter() - tick
    for name, payload in (("per_record.json", rows), ("summaries.json", report)):
        tick = time.perf_counter()
        path = destination / name
        save(path, payload)
        writing_seconds += time.perf_counter() - tick
        tick = time.perf_counter()
        artifacts[relative(path)] = digest(path)
        hashing_seconds += time.perf_counter() - tick
    tick = time.perf_counter()
    completed_predictions(study)
    post_validation_seconds = time.perf_counter() - tick
    result = {"status": "complete", "records": len(manifest["records"]), "method_rows": len(rows),
        "zero_full_support_records": sum(r["full_support_seconds"] == 0 for r in manifest["records"]),
        "prediction_complete_sha256": digest(study / "prediction_complete.json"),
        "freeze_sha256": digest(study / "freeze.json"), "artifacts": artifacts,
        "costs": {"pre_validation_seconds": validation_seconds, "post_validation_seconds": post_validation_seconds,
            "reference_and_prediction_read_validation_seconds": read_seconds, "scoring_seconds": scoring_seconds,
            "summary_seconds": summary_seconds, "output_write_seconds": writing_seconds, "output_hash_seconds": hashing_seconds,
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "internal_seconds_before_marker_write": time.perf_counter() - started},
        "cost_scope": "Evaluation on previously exposed labels after all predictions were published. Phase timings are nested in stage wall; GNU time also includes startup and marker write. Historical feature/model extraction is reused and is not included."}
    save(study / "evaluation_complete.json", result)
    return {k: result[k] for k in ("status", "records", "method_rows", "zero_full_support_records")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "check", "fit_predict", "evaluate"))
    parser.add_argument("--study", type=Path, default=DEFAULT)
    parser.add_argument("--anchor", type=Path, default=ANCHOR)
    args = parser.parse_args()
    study = args.study.resolve()
    if args.stage == "prepare":
        result = prepare(study, args.anchor.resolve())
    elif args.stage == "check":
        result = check(study)[0]["counts"]
    else:
        result = globals()[args.stage](study)
    print(json.dumps(clean(result), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
