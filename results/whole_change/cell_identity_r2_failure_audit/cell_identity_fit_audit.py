"""Independently audit completed fixed-cell fits; never train or extract features."""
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
import traceback

import numpy as np
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from chordrec.model import LABELS
from chordrec.run import read_intervals
from chordrec.strum_metrics import evaluate_intervals

DEFAULT = ROOT / "results/whole_change/cell_identity"
VIEWS = ("point", "cell")
BLOCKS = {"F": slice(0, 768), "C": slice(768, 780), "FC": slice(0, 780)}
METHODS = tuple(f"{v}_{b}" for v in VIEWS for b in BLOCKS)
BASELINES = ("joint_model", "raw_projection")
TOTAL_KEYS = ("correct_seconds", "scoreable_seconds", "stable_seconds", "stable_switches",
              "change_matches", "change_reference_count", "boundary_matches", "boundary_reference_count")
RECALC_ATOL = RECALC_RTOL = 1e-10
OBJECTIVE_GRADIENT_ATOL = 1e-9
MODEL_GRADIENT_GATE = 1e-6
OPTIONS = {"ftol": 1e-12, "gtol": 1e-8, "maxiter": 1000}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    state = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            state.update(block)
    return state.hexdigest()


def path_of(name):
    return (ROOT / name).resolve()


def relative(path):
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def clean(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    return value


def save(path, value):
    with Path(path).open("x") as stream:
        json.dump(clean(value), stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


class Inputs:
    def __init__(self):
        self.hashes = {}
        self.hash_seconds = 0.
        self.bytes_hashed = 0

    def track(self, path, expected=None):
        path = Path(path).resolve()
        key = str(path)
        if key not in self.hashes:
            tick = time.perf_counter()
            self.hashes[key] = digest(path)
            self.hash_seconds += time.perf_counter() - tick
            self.bytes_hashed += path.stat().st_size
        require(expected is None or self.hashes[key] == expected, "Hash mismatch: " + key)
        return path

    def json(self, path, expected=None):
        return json.loads(self.track(path, expected).read_text())

    def archive(self, path, expected=None):
        with np.load(self.track(path, expected), allow_pickle=False) as data:
            return {key: data[key] for key in data.files}

    def verify(self, mapping):
        for name, expected in mapping.items():
            self.track(path_of(name), expected)


def close(actual, expected, context, *, atol=RECALC_ATOL, rtol=RECALC_RTOL):
    actual, expected = np.asarray(actual), np.asarray(expected)
    require(actual.shape == expected.shape, context + ": shape")
    require(np.isfinite(actual).all() and np.isfinite(expected).all(), context + ": finite")
    delta = float(np.max(np.abs(actual - expected))) if actual.size else 0.
    require(np.allclose(actual, expected, atol=atol, rtol=rtol), context + ": numerical disagreement")
    return delta


def same(actual, expected, context="value"):
    """Compare full JSON structures, retaining exact discrete values and nulls."""
    if isinstance(expected, dict):
        require(isinstance(actual, dict) and set(actual) == set(expected), context + ": keys")
        for key in expected:
            same(actual[key], expected[key], context + "." + key)
    elif isinstance(expected, (list, tuple)):
        require(isinstance(actual, (list, tuple)) and len(actual) == len(expected), context + ": list")
        for index, (a, b) in enumerate(zip(actual, expected)):
            same(a, b, f"{context}[{index}]")
    elif isinstance(expected, (bool, str, int)) or expected is None:
        require(type(actual) is type(expected) and actual == expected, context + ": discrete")
    else:
        close(actual, expected, context, atol=1e-9, rtol=1e-10)


def independent_group_moments(x, seconds, groups):
    """Rebuild moments using square-root-weighted centred row products."""
    x, seconds, groups = np.asarray(x, float), np.asarray(seconds, float), np.asarray(groups, str)
    require(x.ndim == 2 and seconds.shape == groups.shape == (len(x),), "Moment input shape")
    require(np.isfinite(x).all() and np.isfinite(seconds).all() and np.all(seconds >= 0), "Moment input values")
    result = {}
    for group in sorted(set(groups)):
        take = groups == group
        total = float(np.sum(seconds[take]))
        require(total > 0, "No input-time support in group " + group)
        weight = seconds[take] / total
        values = x[take]
        mean = np.einsum("i,ij->j", weight, values)
        weighted = (values - mean) * np.sqrt(weight[:, None])
        covariance = weighted.T @ weighted
        result[group] = {"T": total, "mean": mean, "cov": covariance, "rows": int(take.sum())}
    return result


def independent_training_geometry(statistics, training, columns):
    """Use only prescribed training groups and the fixed source columns."""
    require(len(training) == len(set(training)) and bool(training), "Training group list")
    indices = np.arange(len(statistics[training[0]]["mean"]))[columns]
    means = np.stack([statistics[g]["mean"][indices] for g in training])
    mean = np.mean(means, axis=0)
    covariance = np.zeros((len(indices), len(indices)))
    for group in training:
        covariance += statistics[group]["cov"][np.ix_(indices, indices)] / len(training)
    centred_means = means - mean
    covariance += centred_means.T @ centred_means / len(training)
    covariance = (covariance + covariance.T) / 2
    spectrum = np.linalg.eigvalsh(covariance)
    tolerance = np.finfo(float).eps * len(indices) * max(1., float(spectrum[-1]))
    require(spectrum[0] >= -tolerance, "Independent covariance has a negative eigenvalue")
    return mean, covariance, spectrum, tolerance


def independent_targets(targets, groups, training):
    targets, groups = np.asarray(targets, float), np.asarray(groups, str)
    require(targets.ndim == 2 and targets.shape[1] == 24 and len(targets) == len(groups), "Target shape")
    require(np.isfinite(targets).all() and np.all(targets >= 0), "Target values")
    require(set(groups) == set(training), "Targets include omitted or held-out groups")
    denominators = {g: float(np.sum(targets[groups == g])) for g in training}
    weights = np.zeros_like(targets)
    for group, total in denominators.items():
        if total > 0:
            weights[groups == group] = targets[groups == group] / total
    return weights, denominators


def transform(x, mean, vectors, eigenvalues):
    return np.column_stack([np.ones(len(x)), ((x - mean) @ vectors) / np.sqrt(eigenvalues)])


def independent_loss_gradient(x, mean, vectors, eigenvalues, theta, targets, backend="torch"):
    """Recompute the retained-coordinate objective; never invoke an optimizer."""
    if backend == "numpy":
        h = transform(x, mean, vectors, eigenvalues)
        logits = h @ theta
        logp = logits - logsumexp(logits, axis=1)[:, None]
        residual = np.exp(logp) * targets.sum(axis=1, keepdims=True) - targets
        gradient = h.T @ residual + theta
        loss = -float(np.sum(targets * logp)) + .5 * float(np.sum(theta ** 2))
        return loss, gradient
    require(backend == "torch", "Unknown independent audit backend")
    import torch
    require(torch.cuda.is_available(), "Independent torch audit requires CUDA; no automatic fallback")
    torch.set_num_threads(1)
    with torch.inference_mode():
        tensor = lambda value: torch.as_tensor(np.asarray(value), dtype=torch.float64, device="cuda")
        xg, mug, ug, vg, tg, wg = map(tensor, (x, mean, vectors, eigenvalues, theta, targets))
        transformed = (xg - mug) @ ug / torch.sqrt(vg)
        h = torch.cat((torch.ones((len(x), 1), dtype=torch.float64, device="cuda"), transformed), dim=1)
        logp = torch.log_softmax(h @ tg, dim=1)
        loss = -torch.sum(wg * logp) + .5 * torch.sum(tg.square())
        gradient = h.T @ (logp.exp() * wg.sum(dim=1, keepdim=True) - wg) + tg
        return float(loss.cpu()), gradient.cpu().numpy().copy()


def verify_geometry(saved, mean, covariance, spectrum, tolerance):
    vectors, values = saved["U"], saved["eigenvalues"]
    d, rank = len(mean), int(np.count_nonzero(spectrum > tolerance))
    require(saved["feature_dim"] == d and saved["rank"] == rank, "Independent retained rank differs")
    require(vectors.shape == (d, rank) and values.shape == (rank,), "Whitening shape")
    close(saved["mean"], mean, "Whitening mean")
    close(saved["all_eigenvalues"], spectrum, "Whitening spectrum")
    close(saved["tol"], tolerance, "Whitening tolerance", atol=0., rtol=RECALC_RTOL)
    # The producer's exact numerical policy must also hold on its own spectrum.
    declared = np.asarray(saved["all_eigenvalues"])
    require(np.all(np.diff(declared) >= 0), "Saved spectrum ordering")
    require(saved["tol"] == np.finfo(float).eps * d * max(1., float(declared[-1])), "Saved tolerance policy")
    require(declared[0] >= -saved["tol"], "Saved materially negative eigenvalue")
    require(np.array_equal(values, declared[declared > saved["tol"]]), "Saved retained spectrum")
    orthogonal_error = close(vectors.T @ vectors, np.eye(rank), "Whitening orthogonality")
    residual = covariance @ vectors - vectors * values
    scale = max(1., float(np.max(np.abs(covariance))))
    close(residual / scale, np.zeros_like(residual), "Whitening eigen residual")
    normalized = (vectors.T @ covariance @ vectors) / np.sqrt(values[:, None] * values[None, :]) if rank else np.empty((0, 0))
    moment_error = float(np.max(np.abs(normalized - np.eye(rank)))) if rank else 0.
    # A diagnostic, not an adaptive acceptance tolerance or a model change.
    return {"rank": rank, "tol": tolerance, "eigen_residual_max_abs": float(np.max(np.abs(residual))) if residual.size else 0.,
            "orthogonality_max_abs": orthogonal_error, "independent_whitened_covariance_max_abs_error": moment_error}


def intervals_from_path(times, path, duration):
    require(len(times) == len(path), "Event path length")
    if not len(times):
        return [(0., float(duration), "N")]
    rows = [(0., float(times[0]), "N")] if times[0] > 0 else []
    edges = np.r_[times, duration]
    for index, state in enumerate(path):
        require(0 <= int(state) < 24 and edges[index + 1] > edges[index], "Invalid event cell or class")
        item = (float(edges[index]), float(edges[index + 1]), LABELS[int(state)])
        if rows and rows[-1][1] == item[0] and rows[-1][2] == item[2]:
            rows[-1] = (rows[-1][0], item[1], item[2])
        else:
            rows.append(item)
    return rows


def reference_identity_trace(original, edited, prefix):
    def key(pair):
        return ((pair["reference_time"], pair["before"], pair["after"])
                if prefix == "change" else (pair["reference_time"],))
    before = {key(p): p for p in original[prefix + "_pairs"]}
    after = {key(p): p for p in edited[prefix + "_pairs"]}
    require(len(before) == len(original[prefix + "_pairs"]) and len(after) == len(edited[prefix + "_pairs"]), "Duplicate matched reference ID")
    previous = []
    for identity in sorted(before):
        previous.append({**before[identity], "reference_still_matched": identity in after,
                         "new_prediction_time": after[identity]["prediction_time"] if identity in after else None})
    return {"original_count": len(before), "retained_count": len(before.keys() & after.keys()),
            "lost": [before[k] for k in sorted(before.keys() - after.keys())],
            "new": [after[k] for k in sorted(after.keys() - before.keys())],
            "reassigned": [{"original": before[k], "edited": after[k]} for k in sorted(before.keys() & after.keys())
                           if before[k]["prediction_time"] != after[k]["prediction_time"]],
            "previous_matches": previous}


def changes(original, edited):
    labelled = reference_identity_trace(original, edited, "change")
    timing = reference_identity_trace(original, edited, "boundary")
    return {"correct_seconds_delta": edited["correct_seconds"] - original["correct_seconds"],
            "stable_switches_delta": edited["stable_switches"] - original["stable_switches"],
            "labelled_matches_delta": edited["change_matches"] - original["change_matches"],
            "timing_matches_delta": edited["boundary_matches"] - original["boundary_matches"],
            "labelled_trace": labelled, "timing_trace": timing,
            "duration_preserved": bool(edited["correct_seconds"] >= original["correct_seconds"] - 1e-9),
            "labelled_identities_preserved": not labelled["lost"], "timing_identities_preserved": not timing["lost"]}


def quotient(numerator, denominator):
    return float(numerator / denominator) if numerator is not None and denominator > 0 else None


def aggregate(members):
    """Independent aggregation of fully reconstructed per-record metrics."""
    sums = {k: sum(r["metrics"][k] for r in members) for k in TOTAL_KEYS}
    original = {k: sum(r["original"][k] for r in members) for k in TOTAL_KEYS}
    has_ce = all(r["ce_numerator"] is not None for r in members)
    require(has_ce or all(r["ce_numerator"] is None for r in members), "Mixed CE availability")
    grouped = defaultdict(list)
    for row in members:
        grouped[row["evaluation_group"]].append(row)
    group_rows = []
    for group, rows in sorted(grouped.items()):
        supported = sum(r["event_support_seconds"] for r in rows)
        nll = sum(r["ce_numerator"] for r in rows) if has_ce else None
        group_rows.append({"group": group, "members": [r["id"] for r in rows],
            "event_support_seconds": supported, "ce_numerator": nll, "ce": quotient(nll, supported),
            "event_supported_accuracy": quotient(sum(r["event_correct_seconds"] for r in rows), supported),
            "duration_accuracy": quotient(sum(r["metrics"]["correct_seconds"] for r in rows), sum(r["metrics"]["scoreable_seconds"] for r in rows))})
    def defined_mean(key):
        values = [r[key] for r in group_rows if r[key] is not None]
        return (float(np.mean(values)) if values else None), len(values)
    ce, ce_groups = defined_mean("ce")
    event_total = sum(r["event_support_seconds"] for r in members)
    nll = sum(r["ce_numerator"] for r in members) if has_ce else None
    correct = sum(r["event_correct_seconds"] for r in members)
    losses = {kind: sum(len(r[kind + "_trace"]["lost"]) for r in members) for kind in ("labelled", "timing")}
    result = {**sums, "original": original, "records": len(members), "groups": len(group_rows), "group_rows": group_rows,
        "zero_full_support_records": sum(r["metrics"]["scoreable_seconds"] == 0 for r in members),
        "zero_event_support_records": sum(r["event_support_seconds"] == 0 for r in members),
        "zero_event_support_groups": sum(r["event_support_seconds"] == 0 for r in group_rows),
        "defined_ce_groups": ce_groups, "group_mean_ce": ce, "duration_ce": quotient(nll, event_total),
        "event_support_seconds": event_total, "ce_numerator": nll, "event_correct_seconds": correct,
        "event_supported_accuracy": quotient(correct, event_total),
        "group_mean_event_supported_accuracy": defined_mean("event_supported_accuracy")[0],
        "group_mean_duration_accuracy": defined_mean("duration_accuracy")[0],
        "prefix_seconds": sum(r["prefix_seconds"] for r in members),
        "prefix_support_seconds": sum(r["prefix_support_seconds"] for r in members),
        "duration_accuracy": quotient(sums["correct_seconds"], sums["scoreable_seconds"]),
        "correct_seconds_delta": sums["correct_seconds"] - original["correct_seconds"],
        "stable_switches_delta": sums["stable_switches"] - original["stable_switches"],
        "strong_output_criterion": bool(sums["scoreable_seconds"] > 0 and sums["stable_switches"] < original["stable_switches"]
            and sums["correct_seconds"] >= original["correct_seconds"] - 1e-9 and losses["labelled"] == losses["timing"] == 0)}
    for kind in ("labelled", "timing"):
        for action in ("lost", "new", "reassigned"):
            result[f"{kind}_identity_{action}"] = sum(len(r[kind + "_trace"][action]) for r in members)
        result[f"files_losing_{kind}_identities"] = [r["id"] for r in members if r[kind + "_trace"]["lost"]]
    return result


def independent_summaries(rows):
    groups = defaultdict(list)
    for row in rows:
        for level, name in (("dataset", row["dataset"]), ("population", row["population"]), ("source_group", row["evaluation_group"])):
            groups[level, name, row["method"]].append(row)
    result = [{"level": level, "name": name, "method": method, **aggregate(members)}
              for (level, name, method), members in sorted(groups.items())]
    contrasts = []
    for dataset in ("klangio", "idmt"):
        pool = {r["method"]: r for r in result if r["level"] == "dataset" and r["name"] == dataset}
        if not pool:
            continue
        candidate = pool["cell_FC"]
        delta = {m: (candidate["group_mean_ce"] - pool[m]["group_mean_ce"]
                     if candidate["group_mean_ce"] is not None and pool[m]["group_mean_ce"] is not None else None)
                 for m in ("cell_F", "cell_C", "point_FC")}
        contrasts.append({"dataset": dataset, "candidate": "cell_FC", "candidate_minus_control_group_mean_ce": delta,
            "combined_better_than_both_cell_sources": all(delta[m] is not None and delta[m] < -1e-9 for m in ("cell_F", "cell_C")),
            "cell_better_than_combined_point": delta["point_FC"] is not None and delta["point_FC"] < -1e-9,
            "complete_output_criterion": candidate["strong_output_criterion"], "numerical_comparison_tolerance": 1e-9})
    return {"rows": result, "predeclared_candidate_contrasts": contrasts, "candidate": "cell_FC", "any_ablation_promoted": False,
        "scope": "All exposed natural groups are each held out once. Differences concern usable linear readouts with fixed event timing; no causal attribution to original pulse supervision."}


def upstream_pass(inputs, directory, study, frozen, target_marker):
    run = inputs.json(directory / "run.json")
    require(run.get("status") == "passed" and Path(run["study_absolute"]).resolve() == study, "Observation audit is not a PASS for this study")
    for key, file in (("study_freeze_sha256", "freeze.json"), ("manifest_sha256", "manifest.json"),
                      ("target_complete_sha256", "target_complete.json")):
        inputs.track(study / file, run[key])
    verified = inputs.json(directory / "verified_hashes.json", run["verified_hashes_sha256"])
    for name, expected in target_marker["artifacts"].items():
        require(verified.get(str(path_of(name))) == expected, "Observation audit did not bind training artifact: " + name)
    for name, expected in frozen["sources"].items():
        require(verified.get(str(path_of(name))) == expected, "Observation audit did not bind producer source: " + name)
    return {"run": relative(directory / "run.json"), "run_sha256": inputs.hashes[str((directory / "run.json").resolve())],
            "verified_hashes": relative(directory / "verified_hashes.json"), "verified_hashes_sha256": run["verified_hashes_sha256"],
            "counts": {key: run.get(key) for key in ("record_count", "groups", "events", "zero_full_support_records")},
            "large_feature_payload_rehashed": False,
            "scope": "Relies on the completed observation/target audit for raw feature payloads; current training, fit, prediction, reference and evaluation bytes are verified again here."}


def load_completed(inputs, study, observation_audit):
    frozen = inputs.json(study / "freeze.json")
    manifest = inputs.json(study / "manifest.json", frozen["manifest_sha256"])
    require(frozen["schema"] == "cell_identity_freeze_v1" and manifest["schema"] == "cell_identity_manifest_v1", "Study schema")
    for name, expected in frozen["sources"].items():
        inputs.track(path_of(name), expected)
        inputs.track(study / "source_snapshot" / name, expected)
    target = inputs.json(study / "target_complete.json")
    link = upstream_pass(inputs, observation_audit, study, frozen, target)
    prediction = inputs.json(study / "prediction_complete.json")
    evaluation = inputs.json(study / "evaluation_complete.json")
    freeze_sha = inputs.hashes[str((study / "freeze.json").resolve())]
    require(not (study / "fit_failure.json").exists(), "Failed producer fit cannot be audited as complete")
    for marker in (target, prediction, evaluation):
        require(marker["status"] == "complete" and marker["freeze_sha256"] == freeze_sha, "Incomplete or wrong-freeze stage")
    require(prediction["target_complete_sha256"] == inputs.hashes[str((study / "target_complete.json").resolve())], "Prediction target binding")
    require(evaluation["prediction_complete_sha256"] == inputs.hashes[str((study / "prediction_complete.json").resolve())], "Evaluation prediction binding")
    require(prediction["heldout_metrics_evaluated"] is False, "All-output-before-evaluation declaration")
    require(prediction["candidate"] == evaluation["candidate"] == "cell_FC" and evaluation["new_method_promoted"] is False, "Fixed candidate")
    require(prediction["backend"] == "torch", "Fixed producer backend")
    for marker in (target, prediction, evaluation):
        inputs.verify(marker["artifacts"])
    inputs.verify(target["inputs"])
    ledger = inputs.json(study / "training.json")
    records = manifest["records"]
    by_id = {r["id"]: r for r in records}
    groups = sorted({r["fit_group"] for r in records})
    require(len(records) == len(by_id) == 418 and len(groups) == 145, "Natural record/group coverage")
    require(Counter(r["dataset"] for r in records) == {"klangio": 162, "idmt": 256}, "Natural datasets")
    require(sum(r["event_count"] for r in records) == 38567, "Native event coverage")
    for group in groups:
        members = [r for r in records if r["fit_group"] == group]
        require(all(r["fit_group"] == r["dataset"] + ":" + r["source_group"] for r in members), "Canonical group")
        if group.startswith("klangio:"):
            require(len(members) == 2 and {r["channel"] for r in members} == {"line", "phone"}, "Klangio paired group")
        else:
            require(len(members) == 4 and {(r["channel"], r["tempo"]) for r in members}
                    == {(c, t) for c in ("acoustic_mic", "ibanez") for t in ("slow", "fast")}, "IDMT full piece group")
    require(ledger["methods"] == list(METHODS) and ledger["candidate"] == "cell_FC" and ledger["expected_fits"] == 870, "Fixed six heads")
    require({g["group"]: g["members"] for g in ledger["groups"]}
            == {g: sorted(r["id"] for r in records if r["fit_group"] == g) for g in groups}, "Training group ledger")
    expected_fits = {(g, m) for g in groups for m in METHODS}
    expected_predictions = {(i, m) for i in by_id for m in METHODS}
    require(len(prediction["fits"]) == 870 and {(r["heldout_group"], r["method"]) for r in prediction["fits"]} == expected_fits, "All 870 distinct fits")
    require(len(prediction["records"]) == 2508 and {(r["id"], r["method"]) for r in prediction["records"]} == expected_predictions, "All 2508 learned predictions")
    for key, value in {"record_count": 418, "method_rows": 2508, "fit_count": 870, "baseline_rows": 836}.items():
        require(prediction[key] == value, "Prediction count: " + key)
    require(evaluation["records"] == 418 and evaluation["method_rows"] == 3344, "All eight evaluated outputs")
    expected_artifacts = {relative(study / "group_moments" / f"{v}.npz") for v in VIEWS}
    for number, group in enumerate(groups):
        for method in METHODS:
            expected_artifacts.update(relative(study / "fits" / f"group_{number:03d}" / method / name) for name in ("fit.json", "arrays.npz"))
    for identifier in by_id:
        for method in METHODS:
            expected_artifacts.update(relative(study / "predictions" / identifier / (method + suffix)) for suffix in (".csv", ".npz"))
        expected_artifacts.update(relative(study / "predictions" / identifier / (method + ".csv")) for method in BASELINES)
    require(set(prediction["artifacts"]) == expected_artifacts, "Exact prediction artifact ledger")
    actual = {relative(p) for folder in ("fits", "predictions", "group_moments") for p in (study / folder).rglob("*") if p.is_file()}
    require(actual == expected_artifacts, "Exact prediction artifact directory")
    expected_evaluation = {relative(study / "evaluation" / "records" / (identifier + ".json")) for identifier in by_id}
    expected_evaluation.update(relative(study / "evaluation" / name) for name in ("per_record.json", "summaries.json"))
    require(set(evaluation["artifacts"]) == expected_evaluation, "Exact evaluation artifact ledger")
    require({relative(p) for p in (study / "evaluation").rglob("*") if p.is_file()} == expected_evaluation, "Exact evaluation artifact directory")
    return manifest, frozen, ledger, target, prediction, evaluation, link


def audit_fits(inputs, study, manifest, ledger, prediction, backend):
    tick = time.perf_counter()
    data = {name: np.load(inputs.track(study / "training" / (name + ".npy")), allow_pickle=False)
            for name in ("targets", "cell_seconds", "group_ids", *VIEWS)}
    groups = sorted({r["fit_group"] for r in manifest["records"]})
    n = sum(r["event_count"] for r in manifest["records"])
    require(data["targets"].shape == (n, 24) and data["cell_seconds"].shape == data["group_ids"].shape == (n,), "Training arrays")
    require(np.isfinite(data["targets"]).all() and np.all(data["targets"] >= 0)
            and np.isfinite(data["cell_seconds"]).all() and np.all(data["cell_seconds"] > 0), "Fixed positive cells/mixed targets")
    require(np.all(data["targets"].sum(axis=1) <= data["cell_seconds"] + 1e-9), "Target support exceeds cell")
    by_id = {r["id"]: r for r in manifest["records"]}
    require([r["id"] for r in ledger["records"]] == sorted(by_id), "Training record order")
    cursor = 0
    for row in ledger["records"]:
        record = by_id[row["id"]]
        require(row["lo"] == cursor and row["hi"] == cursor + record["event_count"], "Contiguous training row ownership")
        require(row["fit_group"] == record["fit_group"] and np.all(data["group_ids"][row["lo"]:row["hi"]] == record["fit_group"]), "Training row group")
        cursor = row["hi"]
    require(cursor == n and set(data["group_ids"]) == set(groups), "Training inventory")
    statistics, moment_checks = {}, []
    for view in VIEWS:
        require(data[view].shape == (n, 780) and np.isfinite(data[view]).all(), "Training fixed input blocks")
        statistics[view] = independent_group_moments(data[view], data["cell_seconds"], data["group_ids"])
        saved = inputs.archive(study / "group_moments" / (view + ".npz"))
        require(set(saved) == {"group_names", "mean", "cov", "T", "rows"} and list(saved["group_names"]) == groups, "Group moment artifact schema")
        for index, group in enumerate(groups):
            actual = statistics[view][group]
            require(int(saved["rows"][index]) == actual["rows"], "Group moment rows")
            moment_checks.append({"view": view, "group": group,
                "mean_max_abs_difference": close(saved["mean"][index], actual["mean"], "Group mean"),
                "covariance_max_abs_difference": close(saved["cov"][index], actual["cov"], "Group covariance"),
                "time_max_abs_difference": close(saved["T"][index], actual["T"], "Group time")})
    phase = {"training_load_and_independent_moments_seconds": time.perf_counter() - tick}
    checks, index = [], {}
    group_support = {g: float(data["targets"][data["group_ids"] == g].sum()) for g in groups}
    for position, item in enumerate(prediction["fits"]):
        tick = time.perf_counter()
        heldout, method = item["heldout_group"], item["method"]
        view, source = method.split("_")
        train = [g for g in groups if g != heldout]
        train_mask = data["group_ids"] != heldout
        fit_id = f"group_{groups.index(heldout):03d}/{method}"
        path = study / "fits" / fit_id / "fit.json"
        require(item["fit_id"] == fit_id and item["report"] == relative(path), "Fit path ownership")
        report = inputs.json(path, item["report_sha256"])
        require(report["arrays"] == relative(path.parent / "arrays.npz"), "Fit arrays ownership")
        values = inputs.archive(path.parent / "arrays.npz", report["arrays_sha256"])
        saved = dict(report["whitener_metadata"])
        saved.update({key.removeprefix("whitener_"): value for key, value in values.items() if key.startswith("whitener_")})
        numerical = report["fit_report"]
        require(report["training_groups"] == saved["training_groups"] == numerical["training_groups"] == train, "Whole held-out group excluded")
        require(report["training_record_ids"] == sorted(r["id"] for r in manifest["records"] if r["fit_group"] != heldout), "Complete training files")
        require(sorted(report["heldout_record_ids"]) == sorted(r["id"] for r in manifest["records"] if r["fit_group"] == heldout), "Complete held-out files")
        require(report["heldout_group"] == heldout and report["method"] == method and report["fit_id"] == fit_id, "Fit identity")
        require(report["training_rows"] == saved["training_rows"] == int(train_mask.sum()) and report["heldout_rows"] == int((~train_mask).sum()), "Fit row counts")
        require(report["target_complete_sha256"] == inputs.hashes[str((study / "target_complete.json").resolve())], "Fit target marker")
        moment_path = study / "group_moments" / (view + ".npz")
        require(report["moment_artifact"] == relative(moment_path) and report["moment_artifact_sha256"] == inputs.hashes[str(moment_path.resolve())], "Fit moment binding")
        mean, covariance, spectrum, tolerance = independent_training_geometry(statistics[view], train, BLOCKS[source])
        geometry = verify_geometry(saved, mean, covariance, spectrum, tolerance)
        expected_time = {g: statistics[view][g]["T"] for g in train}
        same(saved["training_group_seconds"], expected_time, "Fit input time weights")
        weights, denominators = independent_targets(data["targets"][train_mask], data["group_ids"][train_mask], train)
        same(numerical["group_support_seconds"], denominators, "Fit reference weights")
        require(numerical["positive_support_groups"] == sum(v > 0 for v in denominators.values())
                and numerical["zero_support_groups"] == sum(v == 0 for v in denominators.values()), "Zero-reference groups")
        class_support = data["targets"][train_mask].sum(axis=0)
        require(np.all(class_support > 0), "LOGO class support")
        close(report["training_class_support_seconds"], class_support, "Training class coverage")
        theta = values["theta"]
        require(theta.shape == (saved["rank"] + 1, 24) and np.isfinite(theta).all(), "Coefficient shape/finite")
        require(numerical["shape"] == list(theta.shape) and np.array_equal(theta, numerical["candidate_theta"]), "Coefficient report")
        require(numerical["options"] == OPTIONS and numerical["initialization"] == "zeros"
                and numerical["backend"] == report["fixed_backend"] == "torch", "Fixed solver definition")
        require(numerical["accepted"] is True and numerical["optimizer_success"] is True
                and numerical["accept_grad_inf"] == MODEL_GRADIENT_GATE, "Original numerical gate")
        producer_gradient = np.asarray(numerical["gradient"], float)
        require(producer_gradient.shape == theta.shape and np.isfinite(producer_gradient).all(), "Saved CPU gradient")
        require(numerical["grad_inf"] == float(np.max(np.abs(producer_gradient))) <= MODEL_GRADIENT_GATE, "Strict saved CPU gate; no audit tolerance")
        phase["geometry_and_membership_seconds"] = phase.get("geometry_and_membership_seconds", 0.) + time.perf_counter() - tick
        tick = time.perf_counter()
        # Use the saved basis to compare coefficients in their actual coordinates.
        loss, gradient = independent_loss_gradient(data[view][train_mask, BLOCKS[source]], saved["mean"], saved["U"], saved["eigenvalues"], theta, weights, backend)
        loss_delta = close(loss, numerical["objective"], "Independent objective", atol=OBJECTIVE_GRADIENT_ATOL, rtol=0.)
        gradient_delta = close(gradient, producer_gradient, "Independent gradient", atol=OBJECTIVE_GRADIENT_ATOL, rtol=0.)
        residual = float(np.max(np.abs(gradient)))
        require(residual <= MODEL_GRADIENT_GATE, "Independent gradient exceeds original model gate")
        close(numerical["parameter_error_l2_bound"], np.linalg.norm(producer_gradient), "Reported parameter bound", atol=1e-15, rtol=1e-10)
        close(numerical["objective_gap_bound"], .5 * np.sum(producer_gradient ** 2), "Reported objective bound", atol=1e-20, rtol=1e-10)
        require(np.isfinite(numerical["optimizer_objective"]) and np.isfinite(numerical["backend_objective_abs_difference"])
                and np.isfinite(numerical["backend_gradient_max_abs_difference"]), "Finite reported optimizer/backend evaluation")
        require(np.isfinite(numerical["fit_seconds"]) and numerical["fit_seconds"] >= 0, "Finite nonnegative per-fit cost")
        close(numerical["initial_objective"], sum(v > 0 for v in denominators.values()) * np.log(24), "Zero-start objective", atol=1e-9, rtol=0.)
        phase["independent_final_loss_gradient_seconds"] = phase.get("independent_final_loss_gradient_seconds", 0.) + time.perf_counter() - tick
        checks.append({"fit_id": fit_id, "heldout_group": heldout, "method": method, **geometry,
            "independent_loss": loss, "independent_gradient_inf": residual, "saved_cpu_gradient_inf": numerical["grad_inf"],
            "objective_abs_difference": loss_delta, "gradient_max_abs_difference": gradient_delta,
            "positive_support_groups": sum(v > 0 for v in denominators.values()), "zero_support_groups": sum(v == 0 for v in denominators.values()),
            "fit_seconds_reported": numerical["fit_seconds"]})
        index[heldout, method] = {"saved": saved, "theta": theta, "report": report, "item": item}
        # Eigenvectors/coefficients retained for held-out reconstruction, not h_train.
        if (position + 1) % 30 == 0:
            print(json.dumps({"audited_fits": position + 1, "expected": len(prediction["fits"])}), flush=True)
    return data, checks, moment_checks, index, phase


def independent_cell_support(times, reference, duration):
    target = np.zeros((len(times), 24))
    ends = np.r_[times[1:], duration] if len(times) else np.empty(0)
    for j, (start, end) in enumerate(zip(times, ends)):
        for left, right, label in reference:
            require(label in LABELS[:24] and 0 <= left < right <= duration, "Supported reference geometry")
            target[j, LABELS.index(label)] += max(0., min(end, right) - max(start, left))
    prefix = float(times[0]) if len(times) else float(duration)
    prefix_support = float(sum(max(0., min(prefix, end) - start) for start, end, _ in reference if start < prefix))
    full = float(sum(end - start for start, end, _ in reference))
    close(target.sum() + prefix_support, full, "Supported time partition", atol=1e-9, rtol=0.)
    return target, {"event_support_seconds": float(target.sum()), "prefix_seconds": prefix,
        "prefix_support_seconds": prefix_support, "full_support_seconds": full,
        "zero_support_cells": int(np.count_nonzero(target.sum(axis=1) == 0)),
        "mixed_cells": int(np.count_nonzero(np.count_nonzero(target > 0, axis=1) > 1))}


def audit_predictions_evaluation(inputs, study, manifest, frozen, ledger, prediction, data, models):
    tick = time.perf_counter()
    rows, checks = [], []
    indexed = {(r["id"], r["method"]): r for r in prediction["records"]}
    training_rows = {r["id"]: r for r in ledger["records"]}
    for record in manifest["records"]:
        identifier, group = record["id"], record["fit_group"]
        row = training_rows[identifier]
        span = slice(row["lo"], row["hi"])
        evidence = inputs.archive(path_of(record["evidence"]), frozen["inputs"][record["evidence"]])
        reference_file = inputs.json(path_of(record["reference"]), frozen["inputs"][record["reference"]])
        require(reference_file["id"] == identifier, "Reference ownership")
        reference = reference_file["reference"]
        times = evidence["times"]
        require(times.shape == (record["event_count"],) and np.all(np.diff(times) > 0)
                and np.all(times >= 0) and np.all(times < record["duration"]), "Native event clock")
        require(np.array_equal(np.diff(np.r_[times, record["duration"]]), data["cell_seconds"][span]), "Complete output-cell geometry")
        target, support = independent_cell_support(times, reference, record["duration"])
        close(target, data["targets"][span], "Independent mixed targets", atol=1e-10, rtol=0.)
        inherited = inputs.archive(path_of(record["target"]), frozen["inputs"][record["target"]])["target_seconds"]
        require(np.array_equal(inherited, data["targets"][span]), "Inherited target bytes/rows")
        basepaths = {"joint_model": np.argmax(evidence["neural"], axis=1), "raw_projection": np.argmax(evidence["projection"], axis=1)}
        original = evaluate_intervals(reference, intervals_from_path(times, basepaths["joint_model"], record["duration"]),
                                      record["duration"], tolerance=.1, stable_margin=.1)
        for key in TOTAL_KEYS:
            same(original[key], reference_file["old_joint_metrics"][key], "Inherited original " + key)
        for prefix in ("change", "boundary"):
            require(not reference_identity_trace(reference_file["old_joint_metrics"], original, prefix)["lost"]
                    and not reference_identity_trace(original, reference_file["old_joint_metrics"], prefix)["lost"], "Inherited original reference IDs")
        local = []
        for method in (*BASELINES, *METHODS):
            saved = indexed.get((identifier, method))
            max_logit_delta = None
            if method in BASELINES:
                path, logp = basepaths[method], None
                csv_path = study / "predictions" / identifier / (method + ".csv")
            else:
                model = models[group, method]
                expected_dir = study / "predictions" / identifier
                require(saved["heldout_group"] == group and saved["fit_id"] == model["item"]["fit_id"]
                        and saved["fit_report"] == model["item"]["report"], "Held-out prediction model ownership")
                require(saved["archive"] == relative(expected_dir / (method + ".npz"))
                        and saved["intervals"] == relative(expected_dir / (method + ".csv")), "Held-out prediction file ownership")
                values = inputs.archive(path_of(saved["archive"]))
                require(set(values) == {"times", "logits", "log_probabilities", "path", "top_tie_count"}, "Prediction array schema")
                require(np.array_equal(values["times"], times), "Saved original event grid")
                view, source = method.split("_")
                w = model["saved"]
                h = transform(data[view][span, BLOCKS[source]], w["mean"], w["U"], w["eigenvalues"])
                logits = h @ model["theta"]
                logp_expected = logits - logsumexp(logits, axis=1)[:, None]
                max_logit_delta = close(values["logits"], logits, "Independent prediction logits")
                close(values["log_probabilities"], logp_expected, "Independent prediction log-probabilities")
                path = np.argmax(logits, axis=1)
                ties = (logits == logits.max(axis=1, keepdims=True)).sum(axis=1)
                require(np.array_equal(values["path"], path) and np.array_equal(values["top_tie_count"], ties), "Exact first-index path/ties")
                # Metrics and CE use saved scores after their independent reconstruction.
                logp = values["log_probabilities"]
                csv_path = path_of(saved["intervals"])
            intervals = intervals_from_path(times, path, record["duration"])
            require(read_intervals(inputs.track(csv_path)) == intervals, "Full output intervals or N prefix changed")
            metric = evaluate_intervals(reference, intervals, record["duration"], tolerance=.1, stable_margin=.1)
            correct = float(data["targets"][span][np.arange(len(path)), path].sum())
            close(correct, metric["correct_seconds"], "Event/full-output correct duration", atol=1e-9, rtol=0.)
            nll = -float(np.sum(data["targets"][span] * logp)) if logp is not None else None
            identity = {k: record[k] for k in ("id", "dataset", "population", "source_group", "channel", "piece_id", "tempo")}
            local.append({**identity, "method": method, "role": "real_oof", "evaluation_group": group,
                          "event_count": len(path), **support, "event_correct_seconds": correct, "ce_numerator": nll,
                          "prediction": saved, "metrics": metric, "original": original, **changes(original, metric)})
            checks.append({"id": identifier, "method": method, "events": len(path), "logit_max_abs_difference": max_logit_delta,
                           "exact_path": True, "full_metric_and_reference_identity_trace_verified": True})
        saved_rows = inputs.json(study / "evaluation" / "records" / (identifier + ".json"))
        same(saved_rows, local, "Per-record evaluation " + identifier)
        rows.extend(local)
    same(inputs.json(study / "evaluation" / "per_record.json"), rows, "All metric rows")
    report = independent_summaries(rows)
    same(inputs.json(study / "evaluation" / "summaries.json"), report, "All fixed summaries/contrasts")
    return rows, checks, report, time.perf_counter() - tick


def parse_process(text, *, require_complete=True):
    """Parse one non-concatenated fixed GNU-time report, preserving failed exits."""
    names = ("elapsed_seconds", "user_seconds", "system_seconds", "max_rss_kib", "exit_status")
    values = {}
    for line in text.splitlines():
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        if key in names:
            require(key not in values, "Multiple process reports in one cost file")
            values[key] = float(value)
    require(all(np.isfinite(v) and v >= 0 for v in values.values()), "Invalid process cost")
    require({"elapsed_seconds", "max_rss_kib", "exit_status"} <= values.keys(), "Missing process cost fields")
    require(values["exit_status"].is_integer() and values["max_rss_kib"].is_integer(), "Noninteger process status/RSS")
    require(not require_complete or set(values) == set(names), "Incomplete fixed GNU-time report")
    return {**values, "complete_cpu_wall_rss_exit": set(values) == set(names)}


def cost_inventory(inputs, study, markers, fit_checks):
    stages = ("prepare", "extract", "observe", "attach_targets", "fit_predict", "evaluate")
    expected = {stage: study.parent / (study.name + "_" + stage + "_time.txt") for stage in stages}
    require(len({p.resolve() for p in expected.values()}) == len(expected), "One timer assigned to multiple stages")
    reports, missing = {}, []
    for stage, path in expected.items():
        if not path.is_file():
            missing.append(stage)
            continue
        values = parse_process(inputs.track(path).read_text())
        require(values["exit_status"] == 0, "Completed producer stage has failed process timer: " + stage)
        reports[stage] = {"path": relative(path), "sha256": inputs.hashes[str(path.resolve())], **values}
    supplementary = []
    own_path = study.parent / (study.name + "_fit_audit_time.txt")
    for path in sorted(study.parent.glob(study.name + "_*_time.txt")):
        if path.resolve() in {p.resolve() for p in expected.values()} or path.resolve() == own_path.resolve():
            continue
        row = {"path": relative(path)}
        try:
            row.update(parse_process(inputs.track(path).read_text(), require_complete=False))
        except Exception as error:
            row.update(cost_fields_complete=False, parse_error=str(error))
        row["sha256"] = inputs.hashes.get(str(path.resolve()))
        supplementary.append(row)
    failure_records = []
    for path in sorted(study.rglob("*failure*.json")):
        failure_records.append({"path": relative(path), "content": inputs.json(path)})
    for path in sorted(study.parent.glob(study.name + "*.log")):
        inputs.track(path)
    # Internal phases overlap their process totals and must never be added to them.
    return {"scope": "Current fixed-cell study and recorded same-prefix supplementary attempts only; not total historical research cost or deployment cost.",
            "core_process_reports": reports, "missing_core_process_stages": missing,
            "recorded_core_stage_process_coverage_complete": not missing,
            "supplementary_process_reports": supplementary, "preserved_failure_records": failure_records,
            "reported_core_process_wall_sum_seconds": sum(r["elapsed_seconds"] for r in reports.values()),
            "sum_is_not_end_to_end_elapsed_time": True,
            "nested_stage_costs": {name: marker.get("costs", {}) for name, marker in markers.items()},
            "nested_fit_seconds_sum": sum(row["fit_seconds_reported"] for row in fit_checks),
            "own_process_timer_published_after_exit": relative(own_path),
            "global_research_cost_complete": False, "cached_projection_original_extraction_included": False,
            "accounting": "Capture/extraction is a research pass, not deployment inference. Internal and fit phases are nested in process time; audit wall can overlap other work and reflects actual contention. This auditor's complete outer timer is available only after it exits. Unrecorded prior effort and historical projection extraction remain excluded."}


def audit(study, observation_audit, output, *, backend="torch"):
    started = time.perf_counter()
    study, observation_audit, output = (Path(p).resolve() for p in (study, observation_audit, output))
    output.mkdir(parents=True, exist_ok=False)
    inputs = Inputs()
    phase = "completion_and_input_binding"
    source_paths = [Path(__file__), ROOT / "tests/test_cell_identity_fit_audit.py"]
    sources = {relative(p): digest(p) for p in source_paths}
    for path in source_paths:
        shutil.copy2(path, output / path.name)
    try:
        with threadpool_limits(limits=1):
            manifest, frozen, ledger, target, prediction, evaluation, upstream = load_completed(inputs, study, observation_audit)
            validation_seconds = time.perf_counter() - started
            phase = "independent_fit_reconstruction"
            data, fit_checks, moment_checks, models, phases = audit_fits(inputs, study, manifest, ledger, prediction, backend)
            phase = "independent_prediction_and_metric_reconstruction"
            rows, prediction_checks, report, evaluation_seconds = audit_predictions_evaluation(inputs, study, manifest, frozen, ledger, prediction, data, models)
            phase = "cost_accounting"
            markers = {"targets": target, "prediction": prediction, "evaluation": evaluation}
            for name, file in (("extraction", "extraction_complete.json"), ("observation", "observations_complete.json")):
                markers[name] = inputs.json(study / file)
            costs = cost_inventory(inputs, study, markers, fit_checks)
        phase = "publication"
        for name, value in (("fits.json", fit_checks), ("group_moments.json", moment_checks),
                            ("predictions.json", prediction_checks), ("per_record.json", rows),
                            ("summaries.json", report), ("costs.json", costs), ("input_hashes.json", inputs.hashes)):
            save(output / name, value)
        artifacts = {p.name: digest(p) for p in output.iterdir() if p.is_file()}
        versions = {name: importlib.metadata.version(name) for name in ("numpy", "scipy", "mir_eval", "threadpoolctl")}
        if backend == "torch":
            import torch
            versions.update(torch=torch.__version__, cuda=torch.version.cuda, device=torch.cuda.get_device_name())
        result = {"schema": "cell_identity_fit_audit_v1", "status": "passed", "study_absolute": str(study),
            "study_freeze_sha256": inputs.hashes[str(study / "freeze.json")], "observation_audit": upstream,
            "sources": sources, "artifacts": artifacts, "versions": versions, "gradient_backend": backend,
            "counts": {"records": len(manifest["records"]), "groups": len(manifest["groups"]), "events": len(data["targets"]),
                       "fits": len(fit_checks), "learned_prediction_rows": len(prediction["records"]), "metric_rows": len(rows),
                       "zero_full_support_records": sum(r["metrics"]["scoreable_seconds"] == 0 for r in rows if r["method"] == "joint_model")},
            "maxima": {key: max(r[key] for r in fit_checks) for key in (
                "objective_abs_difference", "gradient_max_abs_difference", "independent_gradient_inf", "saved_cpu_gradient_inf",
                "independent_whitened_covariance_max_abs_error", "eigen_residual_max_abs", "orthogonality_max_abs")},
            "candidate_contrasts": report["predeclared_candidate_contrasts"],
            "tolerances": {"general_atol": RECALC_ATOL, "general_rtol": RECALC_RTOL,
                           "objective_gradient_atol": OBJECTIVE_GRADIENT_ATOL, "unchanged_model_gradient_gate": MODEL_GRADIENT_GATE},
            "costs": {"validation_seconds": validation_seconds, **phases, "evaluation_reconstruction_seconds": evaluation_seconds,
                      "input_hashing_seconds_nested": inputs.hash_seconds, "input_bytes_hashed": inputs.bytes_hashed,
                      "internal_seconds_before_run_write": time.perf_counter() - started,
                      "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss},
            "scope": "Independent reconstruction of completed fits, saved outputs, metrics, reference-match identities and summaries; no training, neural forward or feature extraction. Verification is not a claim that the scientific success criteria passed."}
        require({relative(p): digest(p) for p in source_paths} == sources, "Auditor sources changed during execution")
        save(output / "run.json", result)
        return result
    except Exception as error:
        if not (output / "input_hashes.json").exists():
            save(output / "input_hashes.json", inputs.hashes)
        failure = {"schema": "cell_identity_fit_audit_v1", "status": "failed", "phase": phase, "study_absolute": str(study),
                   "sources": sources, "error_type": type(error).__name__, "error": str(error),
                   "traceback": traceback.format_exc(), "internal_seconds": time.perf_counter() - started,
                   "input_hashes_sha256": digest(output / "input_hashes.json"), "prior_attempt_overwritten": False}
        save(output / "run.json", failure)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=DEFAULT)
    parser.add_argument("--observation-audit", type=Path, default=ROOT / "results/whole_change/cell_identity_observation_audit")
    parser.add_argument("--output", type=Path, default=ROOT / "results/whole_change/cell_identity_fit_audit")
    parser.add_argument("--gradient-backend", choices=("numpy", "torch"), default="torch")
    args = parser.parse_args()
    result = audit(args.study, args.observation_audit, args.output, backend=args.gradient_backend)
    print(json.dumps({k: result[k] for k in ("status", "counts", "maxima", "candidate_contrasts")}, indent=2))


if __name__ == "__main__":
    main()
