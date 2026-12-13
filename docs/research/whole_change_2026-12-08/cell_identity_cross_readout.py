"""Cross two frozen FC readouts with their two saved input geometries."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import importlib.metadata
import json
from pathlib import Path
import resource
import shutil
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT), str(HERE), str(HERE.parent / "whole_change_2026-12-06")]
import cell_identity_head_r3 as head
from cell_identity_study import group_inventory
from grouped_identity import cell_targets, summarize
from third_state_exposed import compare_metrics
from chordrec.complement_decode import path_intervals
from chordrec.run import read_intervals, save_intervals
from chordrec.strum_metrics import evaluate_intervals

DEFAULT = ROOT / "results/whole_change/cell_identity_cross_readout"
UPSTREAM = ROOT / "results/whole_change/cell_identity_r3"
AUDIT = ROOT / "results/whole_change/cell_identity_fit_audit_r3"
PROCESS = ROOT / "results/whole_change/cell_identity_fit_audit_r3_process_binding.json"
PROTOCOL = HERE / "cross_readout_protocol.md"
METHODS = {"pp": ("point_FC", "point"), "pc": ("point_FC", "cell"),
           "cp": ("cell_FC", "point"), "cc": ("cell_FC", "cell")}
ARRAY_KEYS = {"times", "logits", "log_probabilities", "path", "top_tie_count"}
CE_TOL = 1e-9


def relative(path):
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def path_of(name):
    return ROOT / name


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            value.update(block)
    return value.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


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
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(clean(value), stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def archive(path):
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


def save_archive(path, values):
    with Path(path).open("xb") as stream:
        np.savez(stream, **values)


def verify(hashes):
    for name, expected in hashes.items():
        if digest(path_of(name)) != expected:
            raise ValueError("Bound bytes changed: " + name)


def versions():
    return {name: importlib.metadata.version(name) for name in ("numpy", "scipy", "mir_eval")}


def load_model(report_path, records, group, method):
    """Read only the audited model and validate complete-group exclusion."""
    report = read(report_path)
    groups = group_inventory(records)
    train = sorted(set(groups) - {group})
    training_ids = sorted(r["id"] for r in records if r["fit_group"] != group)
    training_rows = sum(r["event_count"] for r in records if r["fit_group"] != group)
    numerical = report["fit_report"]
    if (report["heldout_group"] != group or report["method"] != method
            or report["training_groups"] != train or numerical["training_groups"] != train
            or report["training_record_ids"] != training_ids
            or sorted(report["heldout_record_ids"]) != groups[group]
            or report["training_rows"] != training_rows
            or report["heldout_rows"] != sum(r["event_count"] for r in records if r["fit_group"] == group)):
        raise ValueError("The model does not exclude its complete source group")
    array_path = path_of(report["arrays"])
    if array_path.resolve() != (Path(report_path).parent / "arrays.npz").resolve() or digest(array_path) != report["arrays_sha256"]:
        raise ValueError("Model array ownership or hash changed")
    arrays = archive(array_path)
    whitener = dict(report["whitener_metadata"])
    whitener.update({k[len("whitener_"):]: v for k, v in arrays.items() if k.startswith("whitener_")})
    theta = arrays["theta"]
    gradient = np.asarray(numerical["gradient"], dtype=np.float64)
    if (whitener["feature_dim"] != 780 or whitener["training_groups"] != train
            or whitener["training_rows"] != training_rows
            or theta.shape != (whitener["rank"] + 1, 24) or gradient.shape != theta.shape
            or not np.isfinite(theta).all() or not np.isfinite(gradient).all()
            or not np.array_equal(theta, np.asarray(numerical["candidate_theta"]))
            or numerical["accepted"] is not True or numerical["optimizer_success"] is not True
            or numerical["options"] != head.OPTIONS or numerical["initialization"] != "zeros"
            or numerical["accept_grad_inf"] != head.ACCEPT_GRAD_INF
            or not np.isfinite(numerical["grad_inf"])
            or numerical["grad_inf"] != float(np.max(np.abs(gradient)))
            or numerical["grad_inf"] > head.ACCEPT_GRAD_INF):
        raise ValueError("An upstream model fails its unchanged numerical or whitening gate")
    return whitener, {"theta": theta, "report": numerical}, report


def upstream_inventory(upstream, audit, process):
    """Bind relevant audited bytes without decoding references or targets."""
    upstream, audit, process = Path(upstream).resolve(), Path(audit).resolve(), Path(process).resolve()
    frozen = read(upstream / "freeze.json")
    marker = read(upstream / "prediction_complete.json")
    run = read(audit / "run.json")
    measurement = read(process)
    if (frozen["schema"] != "cell_identity_numerical_r3_v1"
            or marker["status"] != "complete" or marker["freeze_sha256"] != digest(upstream / "freeze.json")
            or marker["heldout_metrics_evaluated"] is not False
            or (upstream / "fit_failure.json").exists()
            or run["status"] != "passed" or Path(run["study_absolute"]).resolve() != upstream
            or run["study_freeze_sha256"] != digest(upstream / "freeze.json")
            or measurement["status"] != "passed" or measurement["saved_after_process_exit"] is not True
            or measurement["run_json_unchanged"] is not True or measurement["process"]["exit_status"] != 0):
        raise ValueError("Require completed R3 predictions and their independent passed audit")
    verify(measurement["input_sha256"])
    if measurement["input_sha256"].get(relative(audit / "run.json")) != digest(audit / "run.json"):
        raise ValueError("Audit process record is bound to a different run")
    hashes_path = audit / "input_hashes.json"
    if digest(hashes_path) != run["artifacts"]["input_hashes.json"]:
        raise ValueError("Upstream audit input ledger changed")
    audited = read(hashes_path)
    bindings = {relative(p): digest(p) for p in (audit / "run.json", hashes_path, process)}
    bindings.update(measurement["input_sha256"])

    def bind(path, expected=None):
        path = Path(path).resolve()
        old = audited.get(str(path))
        if old is None or (expected is not None and old != expected) or digest(path) != old:
            raise ValueError("Required input lacks its unchanged independent audit binding: " + str(path))
        bindings[relative(path)] = old
        return relative(path)

    for name in ("freeze.json", "manifest.json", "prediction_complete.json", "target_complete.json"):
        bind(upstream / name)
    for name, sha in frozen["sources"].items():
        bind(path_of(name), sha)
    manifest = read(upstream / "manifest.json")
    groups = group_inventory(manifest["records"])
    if (run["counts"]["records"] != len(manifest["records"])
            or run["counts"]["groups"] != len(groups)
            or run["counts"]["events"] != sum(r["event_count"] for r in manifest["records"])
            or marker["record_count"] != len(manifest["records"])
            or marker["fit_count"] != len(groups) * 6
            or marker["method_rows"] != len(manifest["records"]) * 6):
        raise ValueError("Upstream audit/prediction coverage differs from the manifest")
    indexed = {(r["heldout_group"], r["method"]): r for r in marker["fits"]}
    old_predictions = {(r["id"], r["method"]): r for r in marker["records"]}
    if len(indexed) != marker["fit_count"] or len(old_predictions) != marker["method_rows"]:
        raise ValueError("Repeated upstream fit or prediction identity")
    models = {}
    for group_number, group in enumerate(groups):
        models[group] = {}
        for method in ("point_FC", "cell_FC"):
            row = indexed[group, method]
            expected = upstream / "fits" / f"group_{group_number:03d}" / method / "fit.json"
            if (row["report"] != relative(expected)
                    or row["fit_id"] != f"group_{group_number:03d}/{method}"):
                raise ValueError("Upstream fitted-model ownership changed")
            bind(expected, row["report_sha256"])
            report = read(expected)
            bind(path_of(report["arrays"]), report["arrays_sha256"])
            load_model(expected, manifest["records"], group, method)
            models[group][method] = relative(expected)
    records = []
    for record in manifest["records"]:
        row = dict(record)
        row["observation"] = bind(upstream / "observations" / f"{record['id']}.npz")
        for key in ("reference", "target", "evidence"):
            bind(path_of(record[key]), record[key + "_sha256"])
        row["original_E"] = bind(upstream / "predictions" / record["id"] / "joint_model.csv")
        row["diagonals"] = {}
        for method in ("point_FC", "cell_FC"):
            prior = old_predictions[record["id"], method]
            directory = upstream / "predictions" / record["id"]
            if (prior["heldout_group"] != record["fit_group"]
                    or prior["fit_report"] != models[record["fit_group"]][method]
                    or prior["archive"] != relative(directory / f"{method}.npz")
                    or prior["intervals"] != relative(directory / f"{method}.csv")):
                raise ValueError("Upstream held-out prediction ownership changed")
            row["diagonals"][method] = {k: bind(path_of(prior[k]), marker["artifacts"][prior[k]])
                                          for k in ("archive", "intervals")}
        records.append(row)
    return {"records": records, "groups": groups, "models": models,
            "counts": {"records": len(records), "groups": len(groups),
                       "events": sum(r["event_count"] for r in records),
                       "zero_reference_support_inherited": sum(r["zero_reference_support_inherited"] for r in records)}}, bindings, frozen


def source_paths(upstream_frozen):
    return sorted({*(path_of(name) for name in upstream_frozen["sources"]), Path(__file__), PROTOCOL,
                   ROOT / "tests/test_cell_identity_cross_readout.py"})


def prepare(study=DEFAULT, *, upstream=UPSTREAM, audit=AUDIT, process=PROCESS, test_record):
    started = time.perf_counter()
    study = Path(study).resolve()
    if study.exists():
        raise FileExistsError("Preserve previous study attempts")
    manifest, inputs, prior = upstream_inventory(upstream, audit, process)
    sources = {relative(p): digest(p) for p in source_paths(prior)}
    tests = read(test_record)
    if (tests["status"] != "passed" or tests["sources"] != sources or tests["passed"] <= 0
            or tests["failures"] != 0 or tests["errors"] != 0 or tests["sources_unchanged"] is not True):
        raise ValueError("Require passed tests bound to the final source closure")
    if any(prior["versions"].get(name) != version for name, version in versions().items()):
        raise ValueError("Use the original numerical and metric versions for exact diagonal reconstruction")
    inputs[relative(test_record)] = digest(test_record)
    study.mkdir()
    save(study / "manifest.json", manifest)
    for name in sources:
        destination = study / "source_snapshot" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path_of(name), destination)
    verify(sources)
    verify(inputs)
    frozen = {"schema": "cell_identity_cross_readout_v1", "sources": sources, "inputs": inputs,
              "manifest_sha256": digest(study / "manifest.json"), "upstream": relative(upstream),
              "upstream_audit": relative(audit), "upstream_audit_process": relative(process),
              "methods": METHODS, "criterion": "all four dataset/head cell-minus-point group-mean CE < -1e-9",
              "new_fits": 0, "candidate_promoted": False, "target_reference_contents_read": False,
              "versions": versions(), "python": sys.version,
              "prepare_artifact_bytes_before_freeze": sum(p.stat().st_size for p in study.rglob("*") if p.is_file()),
              "prepare_seconds_before_freeze": time.perf_counter() - started}
    save(study / "freeze.json", frozen)
    return {"status": "prepared", **manifest["counts"], "freeze_sha256": digest(study / "freeze.json")}


def check(study):
    study = Path(study).resolve()
    frozen = read(study / "freeze.json")
    if (frozen["schema"] != "cell_identity_cross_readout_v1" or frozen["methods"] != clean(METHODS)
            or frozen["new_fits"] != 0 or frozen["candidate_promoted"] is not False
            or frozen["target_reference_contents_read"] is not False or frozen["versions"] != versions()):
        raise ValueError("Frozen diagnostic scope or numerical environment changed")
    verify(frozen["sources"])
    verify(frozen["inputs"])
    for name, sha in frozen["sources"].items():
        if digest(study / "source_snapshot" / name) != sha:
            raise ValueError("Source snapshot changed")
    if digest(study / "manifest.json") != frozen["manifest_sha256"]:
        raise ValueError("Diagnostic manifest changed")
    manifest = read(study / "manifest.json")
    if group_inventory(manifest["records"]) != manifest["groups"]:
        raise ValueError("Group inventory changed")
    return manifest, frozen


def readout(observed, whitener, fitted, view):
    # Keep the original per-record matrix shape and the full FC slice.
    result = head.predict(head.transform(observed[view][:, slice(0, 780)], whitener), fitted)
    return {"times": observed["times"], **{k: result[k] for k in ARRAY_KEYS - {"times"}}}


def assert_exact_diagonal(actual, expected):
    if set(actual) != ARRAY_KEYS or set(expected) != ARRAY_KEYS:
        raise ValueError("Diagonal archive fields changed")
    for key in sorted(ARRAY_KEYS):
        if actual[key].dtype != expected[key].dtype or not np.array_equal(actual[key], expected[key]):
            raise ValueError("Diagonal does not reproduce exactly: " + key)


def costs(started, phases, artifacts):
    return {"internal_seconds_before_marker": time.perf_counter() - started,
            "phases_seconds_nested": dict(phases),
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "artifact_bytes": sum(path_of(p).stat().st_size for p in artifacts),
            "scope": "This stage only. Phase times are nested; upstream extraction/training/audits are reused, not added."}


def predict(study):
    started = time.perf_counter()
    study = Path(study).resolve()
    manifest, frozen = check(study)
    phases = {"pre_validation_seconds": time.perf_counter() - started}
    destination = study / "predictions"
    destination.mkdir(exist_ok=False)
    artifacts, rows = {}, []
    phases.update(model_load_seconds=0., observation_load_seconds=0.,
                  prediction_and_diagonal_validation_seconds=0., storage_seconds=0.)
    try:
        for group in manifest["groups"]:
            tick = time.perf_counter()
            models = {method: load_model(path_of(manifest["models"][group][method]), manifest["records"], group, method)
                      for method in ("point_FC", "cell_FC")}
            phases["model_load_seconds"] += time.perf_counter() - tick
            for record in (r for r in manifest["records"] if r["fit_group"] == group):
                tick = time.perf_counter()
                observed = archive(path_of(record["observation"]))
                if (observed["times"].shape != (record["event_count"],)
                        or any(observed[v].shape != (record["event_count"], 780)
                               or not np.isfinite(observed[v]).all() for v in ("point", "cell"))):
                    raise ValueError("Original observation dimensions or values changed")
                phases["observation_load_seconds"] += time.perf_counter() - tick
                directory = destination / record["id"]
                directory.mkdir()
                for method, (model, view) in METHODS.items():
                    tick = time.perf_counter()
                    whitener, fitted, report = models[model]
                    values = readout(observed, whitener, fitted, view)
                    intervals = path_intervals(values["times"], values["path"], record["duration"])
                    if method in ("pp", "cc"):
                        previous = record["diagonals"][model]
                        assert_exact_diagonal(values, archive(path_of(previous["archive"])))
                        if intervals != read_intervals(path_of(previous["intervals"])):
                            raise ValueError("Original diagonal intervals changed")
                    phases["prediction_and_diagonal_validation_seconds"] += time.perf_counter() - tick
                    tick = time.perf_counter()
                    output = directory / f"{method}.npz"
                    save_archive(output, values)
                    save_intervals(output.with_suffix(".csv"), intervals)
                    for p in (output, output.with_suffix(".csv")):
                        artifacts[relative(p)] = digest(p)
                    rows.append({"id": record["id"], "method": method, "head": model, "input_view": view,
                                 "fit_group": group, "fit_report": manifest["models"][group][model],
                                 "archive": relative(output), "intervals": relative(output.with_suffix(".csv"))})
                    phases["storage_seconds"] += time.perf_counter() - tick
        tick = time.perf_counter()
        check(study)
        phases["post_validation_seconds"] = time.perf_counter() - tick
        marker = {"status": "complete", "records": rows, "artifacts": artifacts,
                  "freeze_sha256": digest(study / "freeze.json"), "new_fits": 0,
                  "target_reference_contents_read": False, "heldout_metrics_evaluated": False,
                  "diagonals_exact": True, "costs": costs(started, phases, artifacts)}
        validate_inventory(study, manifest, marker)
        save(study / "prediction_complete.json", marker)
    except Exception as error:
        artifacts.update({relative(p): digest(p) for p in destination.rglob("*") if p.is_file()})
        save(study / "prediction_failure.json", {"status": "failed", "error_type": type(error).__name__,
             "error": str(error), "partial_rows": rows, "artifacts": artifacts,
             "target_reference_contents_read": False, "heldout_metrics_evaluated": False,
             "costs": costs(started, phases, artifacts)})
        raise
    return {"status": "complete", "records": len(manifest["records"]), "method_rows": len(rows), "new_fits": 0}


def validate_inventory(study, manifest, marker):
    expected = {(r["id"], m) for r in manifest["records"] for m in METHODS}
    actual = [(r["id"], r["method"]) for r in marker["records"]]
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError("Incomplete or duplicate four-output inventory")
    by_id = {r["id"]: r for r in manifest["records"]}
    expected_files = set()
    for row in marker["records"]:
        record = by_id[row["id"]]
        model, view = METHODS[row["method"]]
        folder = Path(study) / "predictions" / row["id"]
        if (row["head"] != model or row["input_view"] != view or row["fit_group"] != record["fit_group"]
                or row["fit_report"] != manifest["models"][record["fit_group"]][model]
                or row["archive"] != relative(folder / f"{row['method']}.npz")
                or row["intervals"] != relative(folder / f"{row['method']}.csv")):
            raise ValueError("Cross-readout prediction ownership changed")
        expected_files.update((row["archive"], row["intervals"]))
    actual_files = {relative(p) for p in (Path(study) / "predictions").rglob("*") if p.is_file()}
    if expected_files != set(marker["artifacts"]) or actual_files != expected_files:
        raise ValueError("Published prediction files differ from the exact inventory")
    verify(marker["artifacts"])


def completed_predictions(study):
    manifest, frozen = check(study)
    marker = read(Path(study) / "prediction_complete.json")
    if (marker["status"] != "complete" or marker["freeze_sha256"] != digest(Path(study) / "freeze.json")
            or marker["new_fits"] != 0 or marker["target_reference_contents_read"] is not False
            or marker["heldout_metrics_evaluated"] is not False or marker["diagonals_exact"] is not True
            or (Path(study) / "prediction_failure.json").exists()):
        raise ValueError("All-output completion barrier failed")
    validate_inventory(study, manifest, marker)
    return manifest, marker


def summarize_outputs(rows, within):
    def aggregate(values):
        grouped = defaultdict(list)
        for row in values:
            for level, name in (("dataset", row["dataset"]), ("population", row["population"]),
                                ("source_group", row["evaluation_group"])):
                grouped[level, name, row["method"]].append(row)
        result = []
        for (level, name, method), members in sorted(grouped.items()):
            summary = {"level": level, "name": name, "method": method, **summarize(members)}
            if members and "point_ce_numerator" in members[0]:
                points = defaultdict(float)
                for row in members:
                    points[row["evaluation_group"]] += row["point_ce_numerator"]
                for group in summary["group_rows"]:
                    denominator = group["event_support_seconds"]
                    group["point_ce_numerator"] = points[group["group"]]
                    group["point_ce"] = points[group["group"]] / denominator if denominator > 0 else None
                    group["cell_minus_point_ce"] = group["ce"] - group["point_ce"] if denominator > 0 else None
                defined = [g for g in summary["group_rows"] if g["point_ce"] is not None]
                summary["group_mean_point_ce"] = float(np.mean([g["point_ce"] for g in defined])) if defined else None
                summary["cell_minus_point_group_mean_ce"] = (summary["group_mean_ce"] - summary["group_mean_point_ce"]
                                                              if defined else None)
            result.append(summary)
        return result
    output = aggregate(rows)
    comparisons = []
    for dataset in ("klangio", "idmt"):
        pool = {r["method"]: r for r in output if r["level"] == "dataset" and r["name"] == dataset}
        for model, point, cell in (("point_FC", "pp", "pc"), ("cell_FC", "cp", "cc")):
            p, c = (pool.get(key, {}).get("group_mean_ce") for key in (point, cell))
            delta = None if p is None or c is None else c - p
            comparisons.append({"dataset": dataset, "fixed_head": model, "point_method": point,
                                "cell_method": cell, "cell_minus_point_group_mean_ce": delta,
                                "strictly_lower": delta is not None and delta < -CE_TOL})
    return {"rows_vs_original_E": output, "rows_within_fixed_head": aggregate(within),
            "primary_contrasts": comparisons,
            "all_four_probability_transfer_criterion": all(r["strictly_lower"] for r in comparisons),
            "numerical_comparison_tolerance": CE_TOL, "candidate_promoted": False,
            "scope": "Counterfactual input transfer through frozen mappings, not physical persistence or safe sequence editing."}


def evaluate(study):
    started = time.perf_counter()
    study = Path(study).resolve()
    manifest, marker = completed_predictions(study)
    phases = {"pre_validation_seconds": time.perf_counter() - started,
              "target_and_baseline_seconds": 0., "scoring_seconds": 0., "write_seconds": 0.}
    destination = study / "evaluation"
    destination.mkdir(exist_ok=False)
    rows, within, artifacts = [], [], {}
    for record in manifest["records"]:
        tick = time.perf_counter()
        observed = archive(path_of(record["observation"]))
        info = read(path_of(record["reference"]))
        if info["id"] != record["id"]:
            raise ValueError("Reference identity changed")
        target = archive(path_of(record["target"]))["target_seconds"]
        expected, support = cell_targets(observed["times"], info["reference"], record["duration"])
        if not np.array_equal(target, expected):
            raise ValueError("Original mixed-cell target seconds changed")
        original = evaluate_intervals(info["reference"], read_intervals(path_of(record["original_E"])),
                                      record["duration"], tolerance=.1, stable_margin=.1)
        prior = info["old_joint_metrics"]
        for key in ("correct_seconds", "scoreable_seconds", "stable_seconds", "stable_switches",
                    "change_matches", "change_reference_count", "boundary_matches", "boundary_reference_count"):
            if not np.isclose(original[key], prior[key], rtol=0, atol=1e-9):
                raise ValueError("Original E baseline changed: " + key)
        for kind in ("labelled_trace", "timing_trace"):
            if compare_metrics(prior, original)[kind]["lost"] or compare_metrics(original, prior)[kind]["lost"]:
                raise ValueError("Original E matched identity changed")
        phases["target_and_baseline_seconds"] += time.perf_counter() - tick
        local = {}
        for method in METHODS:
            tick = time.perf_counter()
            output = study / "predictions" / record["id"] / f"{method}.npz"
            values = archive(output)
            if (set(values) != ARRAY_KEYS or not np.array_equal(values["times"], observed["times"])
                    or not np.isfinite(values["log_probabilities"]).all()):
                raise ValueError("Saved prediction does not match the original native grid")
            intervals = read_intervals(output.with_suffix(".csv"))
            if intervals != path_intervals(values["times"], values["path"], record["duration"]):
                raise ValueError("Saved full output differs from its event path")
            metric = evaluate_intervals(info["reference"], intervals, record["duration"], tolerance=.1, stable_margin=.1)
            correct = float(target[np.arange(len(target)), values["path"]].sum())
            if not np.isclose(correct, metric["correct_seconds"], rtol=0, atol=1e-9):
                raise ValueError("Prefix/event full-output correctness disagreement")
            local[method] = {**{k: record[k] for k in ("id", "dataset", "source_group", "population", "channel", "piece_id", "tempo")},
                "evaluation_group": record["fit_group"], "method": method, "event_count": len(target),
                **support, "event_correct_seconds": correct,
                "ce_numerator": -float(np.sum(target * values["log_probabilities"])),
                "metrics": metric, "original": original, **compare_metrics(original, metric)}
            phases["scoring_seconds"] += time.perf_counter() - tick
        paired = []
        for model, point, cell in (("point_FC", "pp", "pc"), ("cell_FC", "cp", "cc")):
            source, edited = local[point]["metrics"], local[cell]["metrics"]
            paired.append({**local[cell], "method": model, "point_method": point, "cell_method": cell,
                           "point_ce_numerator": local[point]["ce_numerator"],
                           "ce_numerator_delta": local[cell]["ce_numerator"] - local[point]["ce_numerator"],
                           "original": source, **compare_metrics(source, edited)})
        tick = time.perf_counter()
        path = destination / "records" / f"{record['id']}.json"
        save(path, {"vs_original_E": list(local.values()), "within_fixed_head": paired})
        artifacts[relative(path)] = digest(path)
        rows.extend(local.values()); within.extend(paired)
        phases["write_seconds"] += time.perf_counter() - tick
    tick = time.perf_counter()
    report = summarize_outputs(rows, within)
    for name, value in (("per_record.json", rows), ("within_fixed_head.json", within), ("summaries.json", report)):
        path = destination / name
        save(path, value); artifacts[relative(path)] = digest(path)
    phases["summary_and_write_seconds"] = time.perf_counter() - tick
    tick = time.perf_counter()
    completed_predictions(study)
    phases["post_validation_seconds"] = time.perf_counter() - tick
    complete = {"status": "complete", "records": len(manifest["records"]), "method_rows": len(rows),
                "within_head_rows": len(within), "artifacts": artifacts,
                "freeze_sha256": digest(study / "freeze.json"),
                "prediction_complete_sha256": digest(study / "prediction_complete.json"),
                "candidate_promoted": False, "costs": costs(started, phases, artifacts)}
    save(study / "evaluation_complete.json", complete)
    return {k: complete[k] for k in ("status", "records", "method_rows", "within_head_rows", "candidate_promoted")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "predict", "evaluate"))
    parser.add_argument("--study", type=Path, default=DEFAULT)
    parser.add_argument("--test-record", type=Path)
    args = parser.parse_args()
    started = time.perf_counter()
    try:
        result = prepare(args.study, test_record=args.test_record) if args.stage == "prepare" else globals()[args.stage](args.study)
    except Exception as error:
        path = args.study / f"{args.stage}_failure.json"
        if args.study.exists() and not path.exists():
            save(path, {"status": "failed", "error_type": type(error).__name__, "error": str(error),
                        "stage": args.stage, "elapsed_seconds": time.perf_counter() - started})
        raise
    print(json.dumps(clean(result), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
