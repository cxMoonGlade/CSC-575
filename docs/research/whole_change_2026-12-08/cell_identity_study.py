"""Fit fixed chord readouts with one complete source group held out."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "whole_change_2026-12-06"
sys.path[:0] = [str(ROOT), str(HERE), str(PRIOR)]
import cell_identity_features as features
import cell_identity_head as head
from grouped_identity import cell_targets, summarize
from third_state_exposed import compare_metrics
from chordrec.complement_decode import path_intervals
from chordrec.model import LABELS
from chordrec.run import read_intervals, save_intervals
from chordrec.strum_metrics import evaluate_intervals

DEFAULT = ROOT / "results/whole_change/cell_identity"
VIEWS = ("point", "cell")
SOURCES = {"F": slice(0, 768), "C": slice(768, 780), "FC": slice(0, 780)}
METHODS = tuple(f"{view}_{source}" for view in VIEWS for source in SOURCES)
BASELINES = ("joint_model", "raw_projection")
CANDIDATE = "cell_FC"
CE_TOL = 1e-9
FIT_BACKEND = "torch"


def relative(path):
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            value.update(block)
    return value.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def clean(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean(v) for v in value]
    return value


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(clean(value), stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def save_array(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        np.save(stream, value, allow_pickle=False)


def save_archive(destination, **values):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as stream:
        np.savez(stream, **values)


def verify(hashes):
    for name, expected in hashes.items():
        if digest(ROOT / name) != expected:
            raise ValueError("Bound bytes changed: " + name)


def archive(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def group_inventory(records, *, production=True):
    groups = defaultdict(list)
    for record in records:
        expected = record["dataset"] + ":" + record["source_group"]
        if record.get("fit_group", expected) != expected:
            raise ValueError("Source-group identity changed")
        groups[expected].append(record["id"])
    if len({r["id"] for r in records}) != len(records):
        raise ValueError("Repeated record identity")
    if production:
        if Counter(r["dataset"] for r in records) != {"klangio": 162, "idmt": 256}:
            raise ValueError("Keep all 418 natural records")
        if Counter(g.split(":")[0] for g in groups) != {"klangio": 81, "idmt": 64}:
            raise ValueError("Keep all 145 source groups")
        by_id = {r["id"]: r for r in records}
        for group, ids in groups.items():
            members = [by_id[i] for i in ids]
            if group.startswith("klangio:"):
                if len(members) != 2 or {r["channel"] for r in members} != {"line", "phone"}:
                    raise ValueError("Separate channels cannot be held out independently")
            elif len(members) != 4 or {(r["channel"], r["tempo"]) for r in members} != {
                    (c, t) for c in ("acoustic_mic", "ibanez") for t in ("slow", "fast")}:
                raise ValueError("Keep all instruments and tempi of an IDMT piece together")
    return {group: sorted(ids) for group, ids in sorted(groups.items())}


def logo_support(targets, group_ids, group_names):
    """Check class support without changing the leave-one-group-out design."""
    targets = np.asarray(targets, np.float64)
    group_ids = np.asarray(group_ids)
    if (targets.ndim != 2 or targets.shape[1] != 24 or len(group_ids) != len(targets)
            or np.any(targets < 0) or not np.isfinite(targets).all()):
        raise ValueError("Invalid mixed-duration targets")
    if set(group_ids.tolist()) != set(group_names):
        raise ValueError("Training rows must cover every declared source group")
    by_group = {g: targets[group_ids == g].sum(axis=0) for g in group_names}
    output = []
    for heldout in group_names:
        training = [g for g in group_names if g != heldout]
        total = np.sum([by_group[g] for g in training], axis=0)
        if np.any(total <= 0):
            raise ValueError("A LOGO training set lacks a supported chord class: " + heldout)
        output.append({"heldout_group": heldout, "training_groups": training,
                       "training_class_support_seconds": total.tolist()})
    return by_group, output


def attach_targets(study):
    started = time.perf_counter()
    manifest, observation_marker = features.completed_observations(study)
    validation_seconds = time.perf_counter() - started
    destination = study / "training"
    destination.mkdir(exist_ok=False)
    records = sorted(manifest["records"], key=lambda r: r["id"])
    groups = group_inventory(records)
    inputs, artifacts, rows = {}, {}, []
    vectors = {view: [] for view in VIEWS}
    targets, durations, group_ids = [], [], []
    offset = 0
    load_seconds = target_seconds = write_seconds = 0.
    for record in records:
        tick = time.perf_counter()
        observed_path = study / "observations" / f"{record['id']}.npz"
        observed = archive(observed_path)
        inputs[relative(observed_path)] = digest(observed_path)
        times = observed["times"]
        for view in VIEWS:
            if observed[view].shape != (len(times), 780) or not np.isfinite(observed[view]).all():
                raise ValueError("Wrong observation shape or values")
            vectors[view].append(observed[view])
        reference_path, target_path = ROOT / record["reference"], ROOT / record["target"]
        inputs[relative(reference_path)] = digest(reference_path)
        inputs[relative(target_path)] = digest(target_path)
        reference_file = read_json(reference_path)
        if reference_file["id"] != record["id"]:
            raise ValueError("Reference identity mismatch")
        inherited = archive(target_path)["target_seconds"]
        load_seconds += time.perf_counter() - tick
        tick = time.perf_counter()
        expected, support = cell_targets(times, reference_file["reference"], record["duration"])
        if not np.array_equal(inherited, expected):
            raise ValueError("Inherited full-cell targets changed")
        cell_seconds = np.diff(np.r_[times, record["duration"]])
        if np.any(cell_seconds <= 0):
            raise ValueError("This fixed study requires the original positive-duration event cells")
        if inherited.shape != (len(times), 24):
            raise ValueError("Reference target shape differs from native grid")
        group = record["dataset"] + ":" + record["source_group"]
        targets.append(inherited)
        durations.append(cell_seconds)
        group_ids.extend([group] * len(times))
        rows.append({"id": record["id"], "fit_group": group, "lo": offset, "hi": offset + len(times),
                     "event_count": len(times), "cell_seconds": float(cell_seconds.sum()), **support})
        offset += len(times)
        target_seconds += time.perf_counter() - tick
    all_targets, all_durations = np.concatenate(targets), np.concatenate(durations)
    all_groups = np.asarray(group_ids)
    support_by_group, logo = logo_support(all_targets, all_groups, list(groups))
    if (offset != sum(r["event_count"] for r in records)
            or sum(r["full_support_seconds"] == 0 for r in rows)
               != sum(r["zero_reference_support_inherited"] for r in records)):
        raise ValueError("Natural coverage changed")
    tick = time.perf_counter()
    arrays = {"targets": all_targets, "cell_seconds": all_durations, "group_ids": all_groups,
              **{view: np.concatenate(vectors[view]) for view in VIEWS}}
    for name, value in arrays.items():
        path = destination / f"{name}.npy"
        save_array(path, value)
        artifacts[relative(path)] = digest(path)
    group_rows = [{"group": g, "members": groups[g],
                   "event_support_seconds": float(support_by_group[g].sum()),
                   "class_support_seconds": support_by_group[g].tolist(),
                   "cell_seconds": float(all_durations[all_groups == g].sum())} for g in groups]
    if any(g["cell_seconds"] <= 0 for g in group_rows):
        raise ValueError("An entire training group has no event-time support")
    ledger = {"records": rows, "groups": group_rows, "leave_one_group_out": logo,
              "methods": list(METHODS), "candidate": CANDIDATE,
              "expected_fits": len(groups) * len(METHODS),
              "legacy_folds_modified": False, "new_prediction_paths": False,
              "target_definition": "Original full native-event-cell mixed reference seconds; N prefix has no event loss.",
              "penalty_distribution": "Equal training-group mixture of native event-cell time, including zero-reference groups."}
    path = study / "training.json"
    save(path, ledger)
    artifacts[relative(path)] = digest(path)
    write_seconds += time.perf_counter() - tick
    features.completed_observations(study)
    verify(inputs)
    marker = {"status": "complete", "records": len(records), "events": offset, "groups": len(groups),
              "fits_expected": len(groups) * len(METHODS), "inputs": inputs, "artifacts": artifacts,
              "observations_complete_sha256": digest(study / "observations_complete.json"),
              "freeze_sha256": digest(study / "freeze.json"),
              "costs": {"validation_seconds": validation_seconds, "load_seconds": load_seconds,
                        "target_validation_seconds": target_seconds, "write_and_hash_seconds": write_seconds,
                        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                        "internal_seconds_before_marker": time.perf_counter() - started}}
    save(study / "target_complete.json", marker)
    return {k: marker[k] for k in ("status", "records", "events", "groups", "fits_expected")}


def completed_targets(study):
    manifest, observation_marker = features.completed_observations(study)
    marker = read_json(study / "target_complete.json")
    if (marker["status"] != "complete" or marker["freeze_sha256"] != digest(study / "freeze.json")
            or marker["observations_complete_sha256"] != digest(study / "observations_complete.json")):
        raise ValueError("Target completion barrier is invalid")
    verify(marker["inputs"])
    verify(marker["artifacts"])
    expected = {relative(study / "training" / f"{name}.npy")
                for name in ("targets", "cell_seconds", "group_ids", *VIEWS)}
    expected.add(relative(study / "training.json"))
    if set(marker["artifacts"]) != expected:
        raise ValueError("Unexpected or missing prepared training artifacts")
    if {relative(p) for p in (study / "training").iterdir()} != expected - {relative(study / "training.json")}:
        raise ValueError("Training artifact directory differs from its completed inventory")
    ledger = read_json(study / "training.json")
    groups = group_inventory(manifest["records"])
    if (ledger["methods"] != list(METHODS) or ledger["candidate"] != CANDIDATE
            or ledger["expected_fits"] != len(groups) * len(METHODS)):
        raise ValueError("Fixed learner design changed")
    if {g["group"]: g["members"] for g in ledger["groups"]} != groups:
        raise ValueError("Group membership changed")
    return manifest, marker, ledger


def store_fit(directory, whitener, fitted, provenance):
    directory.mkdir(parents=True, exist_ok=False)
    array_values = {"theta": fitted["theta"]}
    metadata = {}
    for key, value in whitener.items():
        if isinstance(value, np.ndarray):
            array_values["whitener_" + key] = value
        else:
            metadata[key] = value
    save_archive(directory / "arrays.npz", **array_values)
    report = {"whitener_metadata": metadata, "fit_report": fitted["report"], **provenance,
              "arrays": relative(directory / "arrays.npz"),
              "arrays_sha256": digest(directory / "arrays.npz")}
    save(directory / "fit.json", report)
    return {relative(directory / name): digest(directory / name) for name in ("arrays.npz", "fit.json")}


def load_fit(path):
    report = read_json(path)
    if digest(ROOT / report["arrays"]) != report["arrays_sha256"]:
        raise ValueError("Fitted array binding changed")
    values = archive(ROOT / report["arrays"])
    whitener = dict(report["whitener_metadata"])
    whitener.update({key[len("whitener_"):]: value for key, value in values.items()
                     if key.startswith("whitener_")})
    return whitener, {"theta": values["theta"], "report": report["fit_report"]}, report


def validate_fit_metadata(whitener, fitted, report, *, heldout, method, groups, ledger, study, moment_sha256):
    training = sorted(g for g in groups if g != heldout)
    expected_ids = sorted(r["id"] for r in ledger["records"] if r["fit_group"] != heldout)
    heldout_ids = sorted(r["id"] for r in ledger["records"] if r["fit_group"] == heldout)
    view, source = method.split("_")
    dimension = len(np.arange(780)[SOURCES[source]])
    numerical = fitted["report"]
    if (report["heldout_group"] != heldout or report["method"] != method
            or report["training_groups"] != training or whitener["training_groups"] != training
            or numerical["training_groups"] != training
            or report["training_record_ids"] != expected_ids
            or sorted(report["heldout_record_ids"]) != heldout_ids
            or report["target_complete_sha256"] != digest(study / "target_complete.json")):
        raise ValueError("Fitted model does not exclude the complete held-out group")
    expected_rows = sum(r["hi"] - r["lo"] for r in ledger["records"] if r["fit_group"] != heldout)
    if (report["training_rows"] != expected_rows or whitener["training_rows"] != expected_rows
            or report["heldout_rows"] != sum(r["hi"] - r["lo"] for r in ledger["records"] if r["fit_group"] == heldout)):
        raise ValueError("Fitted model has inconsistent training or held-out row counts")
    if (report["fixed_backend"] != FIT_BACKEND or numerical["backend"] != FIT_BACKEND
            or numerical.get("accepted") is not True or numerical.get("optimizer_success") is not True
            or numerical["options"] != head.OPTIONS or numerical["initialization"] != "zeros"
            or numerical["accept_grad_inf"] != head.ACCEPT_GRAD_INF):
        raise ValueError("Fitted model did not pass the prescribed optimizer gate")
    gradient = np.asarray(numerical["gradient"], dtype=np.float64)
    theta = fitted["theta"]
    if (theta.shape != (whitener["rank"] + 1, 24) or gradient.shape != theta.shape
            or numerical["shape"] != list(theta.shape) or not np.isfinite(theta).all()
            or not np.isfinite(gradient).all()
            or not np.array_equal(theta, np.asarray(numerical["candidate_theta"], dtype=np.float64))
            or not np.isfinite(numerical["objective"])
            or not np.isfinite(numerical["optimizer_objective"])
            or not np.isfinite(numerical["grad_inf"])
            or numerical["grad_inf"] != float(np.max(np.abs(gradient)))
            or numerical["grad_inf"] > head.ACCEPT_GRAD_INF):
        raise ValueError("Fitted model coefficients or final reference gradient are invalid")
    if (whitener["feature_dim"] != dimension or whitener["mean"].shape != (dimension,)
            or whitener["U"].shape != (dimension, whitener["rank"])
            or whitener["eigenvalues"].shape != (whitener["rank"],)
            or whitener["all_eigenvalues"].shape != (dimension,)
            or any(not np.isfinite(whitener[k]).all() for k in ("mean", "U", "eigenvalues", "all_eigenvalues"))):
        raise ValueError("Fitted whitening arrays are invalid")
    spectrum = whitener["all_eigenvalues"]
    tolerance = np.finfo(np.float64).eps * dimension * max(1., float(spectrum[-1]))
    if (whitener["tol"] != tolerance or np.any(np.diff(spectrum) < 0)
            or spectrum[0] < -tolerance
            or not np.array_equal(whitener["eigenvalues"], spectrum[spectrum > tolerance])):
        raise ValueError("Fitted rank policy differs from the fixed numerical rule")
    group_rows = {g["group"]: g for g in ledger["groups"]}
    for key, expected, actual in (
            ("target support", {g: group_rows[g]["event_support_seconds"] for g in training}, numerical["group_support_seconds"]),
            ("time support", {g: group_rows[g]["cell_seconds"] for g in training}, whitener["training_group_seconds"])):
        if set(actual) != set(expected) or any(not np.isclose(actual[g], expected[g], rtol=1e-12, atol=1e-9) for g in expected):
            raise ValueError("Fitted group " + key + " differs from prepared data")
    moment = study / "group_moments" / f"{view}.npz"
    if report["moment_artifact"] != relative(moment) or report["moment_artifact_sha256"] != moment_sha256:
        raise ValueError("Fitted group-moment binding changed")


def fit_predict(study):
    started = time.perf_counter()
    manifest, target_marker, ledger = completed_targets(study)
    validation_seconds = time.perf_counter() - started
    destination = study / "fits"
    destination.mkdir(exist_ok=False)
    predictions = study / "predictions"
    predictions.mkdir(exist_ok=False)
    data = {name: np.load(study / "training" / f"{name}.npy", allow_pickle=False)
            for name in ("targets", "cell_seconds", "group_ids", *VIEWS)}
    by_id = {r["id"]: r for r in manifest["records"]}
    row_index = {r["id"]: r for r in ledger["records"]}
    groups = sorted(g["group"] for g in ledger["groups"])
    if set(data["group_ids"].tolist()) != set(groups):
        raise ValueError("Prepared training-group identifiers changed")
    support_by_group, logo = logo_support(data["targets"], data["group_ids"], groups)
    if logo != ledger["leave_one_group_out"]:
        raise ValueError("LOGO support or exclusion changed")
    artifacts, fit_rows, prediction_rows = {}, [], []
    statistics = {}
    phases = defaultdict(float)
    tick = time.perf_counter()
    for view in VIEWS:
        complete = head.group_statistics(data[view], data["cell_seconds"], data["group_ids"])
        stats_path = study / "group_moments" / f"{view}.npz"
        save_archive(stats_path, group_names=np.asarray(groups),
                     mean=np.stack([complete[g]["mean"] for g in groups]),
                     cov=np.stack([complete[g]["cov"] for g in groups]),
                     T=np.asarray([complete[g]["T"] for g in groups]),
                     rows=np.asarray([complete[g]["rows"] for g in groups]))
        artifacts[relative(stats_path)] = digest(stats_path)
        for source, columns in SOURCES.items():
            indices = np.arange(780)[columns]
            statistics[view, source] = head.subset_group_statistics(complete, indices)
        del complete
    phases["unlabelled_group_statistics_and_storage_seconds"] += time.perf_counter() - tick
    baseline_count = 0
    for record in manifest["records"]:
        tick = time.perf_counter()
        observed = archive(study / "observations" / f"{record['id']}.npz")
        with np.load(ROOT / record["evidence"], allow_pickle=False) as evidence:
            times = evidence["times"]
            if not np.array_equal(times, observed["times"]):
                raise ValueError("Native event grid changed")
            paths = {"joint_model": np.argmax(evidence["neural"], axis=1),
                     "raw_projection": np.argmax(evidence["projection"], axis=1)}
        for method, path in paths.items():
            output = predictions / record["id"] / f"{method}.csv"
            output.parent.mkdir(parents=True, exist_ok=True)
            if output.exists():
                raise FileExistsError("Baseline output already exists")
            save_intervals(output, path_intervals(times, path, record["duration"]))
            artifacts[relative(output)] = digest(output)
            baseline_count += 1
        phases["baseline_materialization_seconds"] += time.perf_counter() - tick
    current = None
    try:
        for group_number, heldout in enumerate(groups):
            train_groups = [g for g in groups if g != heldout]
            heldout_mask = data["group_ids"] == heldout
            train_mask = ~heldout_mask
            heldout_indices = np.flatnonzero(heldout_mask)
            heldout_records = [r for r in ledger["records"] if r["fit_group"] == heldout]
            if len(train_groups) != len(groups) - 1 or not heldout_mask.any():
                raise ValueError("Incomplete LOGO split")
            for view in VIEWS:
                for source, columns in SOURCES.items():
                    method = f"{view}_{source}"
                    fit_id = f"group_{group_number:03d}/{method}"
                    current = {"fit_id": fit_id, "method": method, "heldout_group": heldout}
                    tick = time.perf_counter()
                    whitener = head.prepare_whitener(statistics[view, source], train_groups)
                    if whitener["training_groups"] != train_groups or heldout in whitener["training_groups"]:
                        raise ValueError("Whitening includes the held-out group")
                    h_train = head.transform(data[view][train_mask, columns], whitener)
                    phases["whitening_and_training_transform_seconds"] += time.perf_counter() - tick
                    tick = time.perf_counter()
                    fitted = head.fit_softmax(h_train, data["targets"][train_mask], data["group_ids"][train_mask],
                                              train_groups, backend=FIT_BACKEND)
                    phases["fitting_and_reference_numerics_seconds"] += time.perf_counter() - tick
                    del h_train
                    tick = time.perf_counter()
                    provenance = {**current, "training_groups": train_groups,
                        "training_record_ids": sorted(r["id"] for r in ledger["records"] if r["fit_group"] != heldout),
                        "heldout_record_ids": [r["id"] for r in heldout_records],
                        "training_rows": int(train_mask.sum()), "heldout_rows": int(heldout_mask.sum()),
                        "training_class_support_seconds": np.sum([support_by_group[g] for g in train_groups], axis=0).tolist(),
                        "target_complete_sha256": digest(study / "target_complete.json"),
                        "moment_artifact": relative(study / "group_moments" / f"{view}.npz"),
                        "moment_artifact_sha256": artifacts[relative(study / "group_moments" / f"{view}.npz")],
                        "fixed_backend": FIT_BACKEND}
                    fit_path = destination / fit_id
                    artifacts.update(store_fit(fit_path, whitener, fitted, provenance))
                    fit_rows.append({**current, "report": relative(fit_path / "fit.json"),
                                     "report_sha256": digest(fit_path / "fit.json")})
                    phases["fit_storage_seconds"] += time.perf_counter() - tick
                    for row in heldout_records:
                        tick = time.perf_counter()
                        record = by_id[row["id"]]
                        start = int(np.searchsorted(heldout_indices, row["lo"]))
                        end = int(np.searchsorted(heldout_indices, row["hi"]))
                        if not np.array_equal(heldout_indices[start:end], np.arange(row["lo"], row["hi"])):
                            raise ValueError("Held-out record rows are not contiguous within their saved prediction")
                        observed = archive(study / "observations" / f"{record['id']}.npz")
                        h_record = head.transform(observed[view][:, columns], whitener)
                        predicted = head.predict(h_record, fitted)
                        phases["heldout_prediction_seconds"] += time.perf_counter() - tick
                        tick = time.perf_counter()
                        values = {key: predicted[key] for key in
                                  ("logits", "log_probabilities", "path", "top_tie_count")}
                        values["times"] = observed["times"]
                        output = predictions / record["id"] / f"{method}.npz"
                        save_archive(output, **values)
                        intervals_path = output.with_suffix(".csv")
                        if intervals_path.exists():
                            raise FileExistsError("Prediction already exists")
                        save_intervals(intervals_path, path_intervals(values["times"], values["path"], record["duration"]))
                        for path in (output, intervals_path):
                            artifacts[relative(path)] = digest(path)
                        prediction_rows.append({"id": record["id"], "method": method,
                            "heldout_group": heldout, "fit_id": fit_id,
                            "fit_report": relative(fit_path / "fit.json"),
                            "archive": relative(output), "intervals": relative(intervals_path)})
                        phases["prediction_storage_seconds"] += time.perf_counter() - tick
                    print(json.dumps({"completed_fits": len(fit_rows), "expected_fits": len(groups) * len(METHODS),
                                      "heldout_group": heldout, "method": method,
                                      "elapsed_seconds": time.perf_counter() - started}), flush=True)
    except Exception as error:
        save(study / "fit_failure.json", {"status": "failed", "current": current,
            "error_type": type(error).__name__, "error": str(error),
            "numerical_report": getattr(error, "report", None),
            "completed_fits": fit_rows, "partial_predictions": prediction_rows,
            "artifacts": artifacts, "heldout_metrics_evaluated": False,
            "phases_seconds": dict(phases), "elapsed_seconds": time.perf_counter() - started})
        raise
    if (len(fit_rows) != len(groups) * len(METHODS)
            or len(prediction_rows) != len(by_id) * len(METHODS)
            or baseline_count != len(by_id) * len(BASELINES)
            or len({(r["id"], r["method"]) for r in prediction_rows}) != len(by_id) * len(METHODS)):
        raise ValueError("Prediction inventory is incomplete")
    tick = time.perf_counter()
    completed_targets(study)
    verify(artifacts)
    phases["post_execution_validation_seconds"] += time.perf_counter() - tick
    marker = {"status": "complete", "records": prediction_rows, "fits": fit_rows, "artifacts": artifacts,
              "record_count": len(by_id), "method_rows": len(prediction_rows), "fit_count": len(fit_rows),
              "baseline_rows": baseline_count, "candidate": CANDIDATE, "backend": FIT_BACKEND,
              "target_complete_sha256": digest(study / "target_complete.json"),
              "freeze_sha256": digest(study / "freeze.json"), "heldout_metrics_evaluated": False,
              "costs": {"validation_seconds": validation_seconds, "phases_seconds": dict(phases),
                        "internal_seconds_before_marker": time.perf_counter() - started,
                        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}}
    save(study / "prediction_complete.json", marker)
    return {k: marker[k] for k in ("status", "record_count", "method_rows", "fit_count", "baseline_rows")}


def completed_predictions(study):
    manifest, target_marker, ledger = completed_targets(study)
    marker = read_json(study / "prediction_complete.json")
    if (marker["status"] != "complete" or marker["freeze_sha256"] != digest(study / "freeze.json")
            or marker["target_complete_sha256"] != digest(study / "target_complete.json")
            or (study / "fit_failure.json").exists()):
        raise ValueError("Prediction completion barrier is invalid")
    verify(marker["artifacts"])
    groups = group_inventory(manifest["records"])
    expected_pairs = {(r["id"], method) for r in manifest["records"] for method in METHODS}
    actual_pairs = [(r["id"], r["method"]) for r in marker["records"]]
    if set(actual_pairs) != expected_pairs or len(actual_pairs) != len(expected_pairs):
        raise ValueError("Saved predictions omit or repeat a fixed contrast")
    expected_fits = {(group, method) for group in groups for method in METHODS}
    actual_fits = [(r["heldout_group"], r["method"]) for r in marker["fits"]]
    if set(actual_fits) != expected_fits or len(actual_fits) != len(expected_fits):
        raise ValueError("Saved fits omit or repeat a LOGO model")
    models = {}
    for row in marker["fits"]:
        group_number = sorted(groups).index(row["heldout_group"])
        fit_id = f"group_{group_number:03d}/{row['method']}"
        expected_path = study / "fits" / fit_id / "fit.json"
        if (row["fit_id"] != fit_id or row["report"] != relative(expected_path)
                or row["report_sha256"] != digest(expected_path)
                or row["report"] not in marker["artifacts"]):
            raise ValueError("Fitted report ownership or binding changed")
        whitener, fitted, report = load_fit(expected_path)
        if report["arrays"] != relative(expected_path.parent / "arrays.npz"):
            raise ValueError("Fitted arrays belong to another model")
        validate_fit_metadata(whitener, fitted, report, heldout=row["heldout_group"],
                              method=row["method"], groups=groups, ledger=ledger, study=study,
                              moment_sha256=marker["artifacts"][relative(study / "group_moments" / f"{row['method'].split('_')[0]}.npz")])
        models[row["heldout_group"], row["method"]] = row
    record_groups = {r["id"]: r["dataset"] + ":" + r["source_group"] for r in manifest["records"]}
    for row in marker["records"]:
        group = record_groups[row["id"]]
        model = models[group, row["method"]]
        directory = study / "predictions" / row["id"]
        if (row["heldout_group"] != group or row["fit_id"] != model["fit_id"]
                or row["fit_report"] != model["report"]
                or row["archive"] != relative(directory / f"{row['method']}.npz")
                or row["intervals"] != relative(directory / f"{row['method']}.csv")
                or row["archive"] not in marker["artifacts"] or row["intervals"] not in marker["artifacts"]):
            raise ValueError("Prediction ownership differs from its held-out record and method")
    actual_files = {relative(p) for name in ("fits", "predictions", "group_moments")
                    for p in (study / name).rglob("*") if p.is_file()}
    if actual_files != set(marker["artifacts"]):
        raise ValueError("Saved fit/prediction artifacts differ from their exact inventory")
    return manifest, marker, ledger


def evaluate(study):
    started = time.perf_counter()
    manifest, prediction_marker, ledger = completed_predictions(study)
    validation_seconds = time.perf_counter() - started
    destination = study / "evaluation"
    destination.mkdir(exist_ok=False)
    indexed = {(r["id"], r["method"]): r for r in prediction_marker["records"]}
    prepared = {r["id"]: r for r in ledger["records"]}
    rows, artifacts = [], {}
    phases = defaultdict(float)
    for record in manifest["records"]:
        tick = time.perf_counter()
        observed = archive(study / "observations" / f"{record['id']}.npz")
        reference_file = read_json(ROOT / record["reference"])
        if reference_file["id"] != record["id"]:
            raise ValueError("Reference identity mismatch")
        reference = reference_file["reference"]
        target = archive(ROOT / record["target"])["target_seconds"]
        expected_target, support = cell_targets(observed["times"], reference, record["duration"])
        if not np.array_equal(target, expected_target):
            raise ValueError("Complete-cell reference targets changed")
        baseline = read_intervals(study / "predictions" / record["id"] / "joint_model.csv")
        with np.load(ROOT / record["evidence"], allow_pickle=False) as evidence:
            baseline_paths = {"joint_model": np.argmax(evidence["neural"], axis=1),
                              "raw_projection": np.argmax(evidence["projection"], axis=1)}
        if baseline != path_intervals(observed["times"], baseline_paths["joint_model"], record["duration"]):
            raise ValueError("Original full output changed")
        original = evaluate_intervals(reference, baseline, record["duration"], tolerance=.1, stable_margin=.1)
        prior = reference_file["old_joint_metrics"]
        for key in ("correct_seconds", "scoreable_seconds", "stable_seconds", "stable_switches",
                    "change_matches", "change_reference_count", "boundary_matches", "boundary_reference_count"):
            if not np.isclose(original[key], prior[key], atol=1e-9, rtol=0):
                raise ValueError("Inherited baseline metric changed: " + key)
        for kind in ("labelled_trace", "timing_trace"):
            if compare_metrics(prior, original)[kind]["lost"] or compare_metrics(original, prior)[kind]["lost"]:
                raise ValueError("Original matched reference identities changed")
        phases["reference_and_baseline_validation_seconds"] += time.perf_counter() - tick
        local = []
        for method in (*BASELINES, *METHODS):
            tick = time.perf_counter()
            saved = indexed.get((record["id"], method))
            logp = None
            if saved is None:
                path = baseline_paths[method]
                intervals = read_intervals(study / "predictions" / record["id"] / f"{method}.csv")
            else:
                values = archive(ROOT / saved["archive"])
                view, source = method.split("_")
                whitener, fitted, fit_record = load_fit(ROOT / saved["fit_report"])
                group = record["dataset"] + ":" + record["source_group"]
                if (fit_record["heldout_group"] != group or group in whitener["training_groups"]
                        or fit_record["training_groups"] != sorted(g["group"] for g in ledger["groups"] if g["group"] != group)
                        or record["id"] in fit_record["training_record_ids"]):
                    raise ValueError("Prediction does not exclude its complete source group")
                expected = head.predict(head.transform(observed[view][:, SOURCES[source]], whitener), fitted)
                if not np.array_equal(values["times"], observed["times"]):
                    raise ValueError("Saved prediction times changed")
                for key in ("path", "top_tie_count"):
                    if not np.array_equal(values[key], expected[key]):
                        raise ValueError("Saved discrete prediction does not reproduce its fitted head")
                for key in ("logits", "log_probabilities"):
                    if not np.allclose(values[key], expected[key], atol=1e-10, rtol=1e-10):
                        raise ValueError("Saved floating prediction does not reproduce its fitted head")
                path, logp = values["path"], values["log_probabilities"]
                intervals = read_intervals(ROOT / saved["intervals"])
            if intervals != path_intervals(observed["times"], path, record["duration"]):
                raise ValueError("Complete intervals differ from the saved event path")
            phases["prediction_reconstruction_seconds"] += time.perf_counter() - tick
            tick = time.perf_counter()
            metric = original if method == "joint_model" else evaluate_intervals(
                reference, intervals, record["duration"], tolerance=.1, stable_margin=.1)
            event_correct = float(target[np.arange(len(path)), path].sum())
            if not np.isclose(event_correct, metric["correct_seconds"], atol=1e-9, rtol=0):
                raise ValueError("Fixed-prefix full accuracy differs from event correctness")
            ce_numerator = -float(np.sum(target * logp)) if logp is not None else None
            identity = {key: record[key] for key in ("id", "dataset", "population", "source_group", "channel", "piece_id", "tempo")}
            local.append({**identity, "method": method, "role": "real_oof",
                "evaluation_group": record["dataset"] + ":" + record["source_group"],
                "event_count": len(path), **support,
                "event_correct_seconds": event_correct, "ce_numerator": ce_numerator,
                "prediction": saved, "metrics": metric, "original": original,
                **compare_metrics(original, metric)})
            phases["scoring_seconds"] += time.perf_counter() - tick
        tick = time.perf_counter()
        path = destination / "records" / f"{record['id']}.json"
        save(path, local)
        artifacts[relative(path)] = digest(path)
        phases["writing_seconds"] += time.perf_counter() - tick
        rows.extend(local)
    tick = time.perf_counter()
    report = summaries(rows)
    phases["summaries_seconds"] += time.perf_counter() - tick
    for name, value in (("per_record.json", rows), ("summaries.json", report)):
        path = destination / name
        save(path, value)
        artifacts[relative(path)] = digest(path)
    completed_predictions(study)
    marker = {"status": "complete", "records": len(manifest["records"]), "method_rows": len(rows),
              "prediction_complete_sha256": digest(study / "prediction_complete.json"),
              "freeze_sha256": digest(study / "freeze.json"), "artifacts": artifacts,
              "candidate": CANDIDATE, "new_method_promoted": False,
              "costs": {"validation_seconds": validation_seconds, "phases_seconds": dict(phases),
                        "internal_seconds_before_marker": time.perf_counter() - started,
                        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}}
    save(study / "evaluation_complete.json", marker)
    return {k: marker[k] for k in ("status", "records", "method_rows", "candidate")}


def summaries(rows):
    grouped = defaultdict(list)
    for row in rows:
        for level, name in (("dataset", row["dataset"]), ("population", row["population"]),
                            ("source_group", row["evaluation_group"])):
            grouped[level, name, row["method"]].append(row)
    output = [{"level": level, "name": name, "method": method, **summarize(members)}
              for (level, name, method), members in sorted(grouped.items())]
    contrasts = []
    for dataset in ("klangio", "idmt"):
        pool = {r["method"]: r for r in output if r["level"] == "dataset" and r["name"] == dataset}
        if not pool:
            continue
        candidate = pool[CANDIDATE]
        differences = {name: (candidate["group_mean_ce"] - pool[name]["group_mean_ce"]
                             if candidate["group_mean_ce"] is not None and pool[name]["group_mean_ce"] is not None else None)
                       for name in ("cell_F", "cell_C", "point_FC")}
        contrasts.append({"dataset": dataset, "candidate": CANDIDATE,
                          "candidate_minus_control_group_mean_ce": differences,
                          "combined_better_than_both_cell_sources": all(
                              differences[name] is not None and differences[name] < -CE_TOL
                              for name in ("cell_F", "cell_C")),
                          "cell_better_than_combined_point": differences["point_FC"] is not None
                              and differences["point_FC"] < -CE_TOL,
                          "complete_output_criterion": candidate["strong_output_criterion"],
                          "numerical_comparison_tolerance": CE_TOL})
    return {"rows": output, "predeclared_candidate_contrasts": contrasts,
            "candidate": CANDIDATE, "any_ablation_promoted": False,
            "scope": "All exposed natural groups are each held out once. Differences concern usable linear readouts with fixed event timing; no causal attribution to original pulse supervision."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("attach_targets", "fit_predict", "evaluate"))
    parser.add_argument("--study", type=Path, default=DEFAULT)
    args = parser.parse_args()
    result = globals()[args.stage](args.study.resolve())
    print(json.dumps(clean(result), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
