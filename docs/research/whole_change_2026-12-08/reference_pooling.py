"""Unexecuted design sketch: reference-assisted pooling, not a decoder or upper bound.

Retained after the 8 December decision not to run this whole-data diagnostic.
Only synthetic tests have run; there is no frozen protocol or result directory.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import itertools
from pathlib import Path
import resource
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import grouped_identity as inherited

ROOT = inherited.ROOT
DEFAULT = ROOT / "results/whole_change/reference_pooling"
PROTOCOL = HERE / "reference_pooling_protocol.md"
METHODS = inherited.METHODS
PATTERNS = tuple("".join(map(str, bits)) for bits in itertools.product((0, 1), repeat=3)) + ("undefined",)


def reference_spans(reference, duration):
    """Merge equal supported labels only across exactly shared endpoints."""
    result = []
    previous = 0.
    for a, b, label in reference:
        if not np.isfinite([a, b]).all() or not 0 <= a < b <= duration or a < previous or label not in inherited.LABELS[:24]:
            raise ValueError("Invalid supported reference intervals")
        if result and result[-1][1] == a and result[-1][2] == label:
            result[-1] = (result[-1][0], b, label)
        else:
            result.append((a, b, label))
        previous = b
    gaps, previous = [], 0.
    for a, b, _ in result:
        if a > previous:
            gaps.append([previous, a])
        previous = b
    if previous < duration:
        gaps.append([previous, duration])
    return result, gaps


def pool_span(times, ends, logp, start, end):
    """Select from overlap-weighted mean log scores; no reference class is passed."""
    weights = np.maximum(0., np.minimum(ends, end) - np.maximum(times, start))
    covered = float(weights.sum())
    if covered == 0:
        return {"weights": weights, "covered_seconds": 0., "mean_log_scores": None, "state": None, "exact_top_count": None}
    # These are mean log scores, not a normalized probability distribution.
    average = np.sum(weights[:, None] * logp, axis=0) / covered
    state = int(np.argmax(average))
    return {"weights": weights, "covered_seconds": covered, "mean_log_scores": average,
            "state": state, "exact_top_count": int(np.count_nonzero(average == np.max(average)))}


def analyze_record(times, branches, reference, duration):
    times = np.asarray(times, np.float64)
    geometry = inherited.geometry(times, np.zeros(len(times), int), duration)
    for branch in branches.values():
        path, logp = np.asarray(branch["path"]), np.asarray(branch["log_probabilities"])
        inherited.geometry(times, path, duration)
        if logp.shape != (len(times), 24) or not np.isfinite(logp).all() or not np.allclose(np.exp(logp).sum(axis=1), 1., atol=1e-12, rtol=0):
            raise ValueError("Invalid fixed log probabilities")
    if set(branches) != set(METHODS):
        raise ValueError("All three fixed branches are required")
    spans, gaps = reference_spans(reference, duration)
    rows = []
    for index, (start, end, label) in enumerate(spans):
        target = inherited.LABELS.index(label)
        scores = {}
        for method in METHODS:
            branch = branches[method]
            pooled = pool_span(times, geometry["ends"], np.asarray(branch["log_probabilities"]), start, end)
            path = np.asarray(branch["path"])
            original = float(pooled["weights"][path == target].sum())
            hit = None if pooled["state"] is None else pooled["state"] == target
            pooled_correct = pooled["covered_seconds"] if hit else 0.
            scores[method] = {"pooled_state": pooled["state"],
                "pooled_label": inherited.LABELS[pooled["state"]] if pooled["state"] is not None else None,
                "pooled_identity_correct": hit, "exact_top_count": pooled["exact_top_count"],
                "mean_log_scores": pooled["mean_log_scores"],
                "original_correct_seconds": original, "pooled_correct_seconds": pooled_correct,
                "correct_seconds_delta": pooled_correct - original}
        covered = pooled["covered_seconds"]
        prefix = max(0., min(end, geometry["prefix_seconds"]) - start)
        if not np.isclose(covered + prefix, end - start, atol=1e-9, rtol=0):
            raise ValueError("Event coverage and unchanged N prefix do not partition the reference span")
        pattern = "undefined" if covered == 0 else "".join(str(int(scores[m]["pooled_identity_correct"])) for m in METHODS)
        rows.append({"span_index": index, "start": start, "end": end, "reference_label": label,
            "reference_seconds": end - start, "event_covered_seconds": covered,
            "prefix_support_seconds": prefix, "contributing_cell_indices": np.flatnonzero(pooled["weights"] > 0),
            "overlap_seconds": pooled["weights"][pooled["weights"] > 0], "combination": pattern, "methods": scores})
    totals = {"reference_spans": len(rows), "poolable_spans": sum(r["event_covered_seconds"] > 0 for r in rows),
        "undefined_spans": sum(r["event_covered_seconds"] == 0 for r in rows),
        "reference_seconds": sum(r["reference_seconds"] for r in rows),
        "event_covered_seconds": sum(r["event_covered_seconds"] for r in rows),
        "prefix_support_seconds": sum(r["prefix_support_seconds"] for r in rows),
        "prefix_seconds": geometry["prefix_seconds"], "unsupported_seconds": sum(b - a for a, b in gaps),
        "methods": {method: {key: sum(r["methods"][method][key] for r in rows)
            for key in ("original_correct_seconds", "pooled_correct_seconds", "correct_seconds_delta")} for method in METHODS}}
    return {"spans": rows, "unsupported_gaps_unchanged": gaps, "totals": totals}


def aggregate(records):
    spans = [span for record in records for span in record["spans"]]
    reference = sum(r["totals"]["reference_seconds"] for r in records)
    covered = sum(r["totals"]["event_covered_seconds"] for r in records)
    groups = defaultdict(list)
    for record in records:
        groups[record["evaluation_group"]].append(record)
    output = {"records": len(records), "groups": len(groups), "reference_spans": len(spans),
        "zero_reference_records": sum(r["totals"]["reference_seconds"] == 0 for r in records),
        "zero_event_support_records": sum(r["totals"]["event_covered_seconds"] == 0 for r in records),
        "undefined_spans": sum(s["event_covered_seconds"] == 0 for s in spans),
        "reference_seconds": reference, "event_covered_seconds": covered,
        "prefix_support_seconds": sum(r["totals"]["prefix_support_seconds"] for r in records),
        "unsupported_seconds": sum(r["totals"]["unsupported_seconds"] for r in records), "methods": {},
        "combinations": {pattern: {"spans": sum(s["combination"] == pattern for s in spans),
            "reference_seconds": sum(s["reference_seconds"] for s in spans if s["combination"] == pattern),
            "event_covered_seconds": sum(s["event_covered_seconds"] for s in spans if s["combination"] == pattern)} for pattern in PATTERNS}}
    for method in METHODS:
        totals = {key: sum(r["totals"]["methods"][method][key] for r in records)
                  for key in ("original_correct_seconds", "pooled_correct_seconds", "correct_seconds_delta")}
        group_accuracy = []
        for group in groups.values():
            denominator = sum(r["totals"]["reference_seconds"] for r in group)
            if denominator:
                group_accuracy.append(sum(r["totals"]["methods"][method]["pooled_correct_seconds"] for r in group) / denominator)
        output["methods"][method] = {**totals, "original_duration_accuracy": inherited.ratio(totals["original_correct_seconds"], reference),
            "pooled_duration_accuracy": inherited.ratio(totals["pooled_correct_seconds"], reference),
            "pooled_event_supported_accuracy": inherited.ratio(totals["pooled_correct_seconds"], covered),
            "defined_groups": len(group_accuracy), "undefined_groups": len(groups) - len(group_accuracy),
            "group_mean_pooled_duration_accuracy": float(np.mean(group_accuracy)) if group_accuracy else None,
            "correct_poolable_spans": sum(s["methods"][method]["pooled_identity_correct"] is True for s in spans),
            "incorrect_poolable_spans": sum(s["methods"][method]["pooled_identity_correct"] is False for s in spans)}
    return output


def prepare(output, study=inherited.DEFAULT):
    started = time.perf_counter()
    if output.exists():
        raise FileExistsError("Preserve prior attempts")
    manifest, marker, _ = inherited.completed_predictions(study)
    completed = inherited.read_json(study / "evaluation_complete.json")
    if (completed["status"] != "complete" or completed["records"] != 1122
            or completed["zero_full_support_records"] != 26
            or completed["prediction_complete_sha256"] != inherited.digest(study / "prediction_complete.json")):
        raise ValueError("The complete fixed 1122-record result is required")
    inherited.verify(completed["artifacts"])
    old_freeze = inherited.read_json(study / "freeze.json")
    inputs = {inherited.relative(study / name): inherited.digest(study / name) for name in (
        "manifest.json", "freeze.json", "prediction_complete.json", "evaluation_complete.json")}
    index = {(r["id"], r["method"]): r for r in marker["records"]}
    records = []
    for record in manifest["records"]:
        saved = {m: index[record["id"], m]["archive"] for m in METHODS}
        record_metrics = inherited.relative(study / "evaluation/records" / f"{record['id']}.json")
        inputs.update({name: marker["artifacts"][name] for name in saved.values()})
        inputs[record["reference"]] = old_freeze["inputs"][record["reference"]]
        inputs[record_metrics] = completed["artifacts"][record_metrics]
        records.append({**record, "archives": saved, "fixed_record_metrics": record_metrics,
            "evaluation_group": record["fit_group"] or "constructed:" + record["fingering_group"]})
    inherited.verify(inputs)
    sources = {inherited.relative(path): inherited.digest(path) for path in (
        Path(__file__), PROTOCOL, ROOT / "tests/test_reference_pooling.py")}
    # Existing helper sources, numerical versions and all provenance remain bound by the parent freeze.
    sources.update(old_freeze["sources"])
    inherited.verify(sources)
    output.mkdir(parents=True)
    inherited.save(output / "manifest.json", {"records": records, "source_study": inherited.relative(study),
        "counts": manifest["counts"], "methods": list(METHODS), "construction_dependencies": {"fingering_groups": 22, "source_recordings": 88}})
    inputs[inherited.relative(output / "manifest.json")] = inherited.digest(output / "manifest.json")
    inherited.save(output / "freeze.json", {"schema": "reference_pooling_freeze_v1", "sources": sources,
        "inputs": inputs, "versions": old_freeze["versions"],
        "internal_seconds_before_freeze_write": time.perf_counter() - started,
        "interpretation": "Privileged reference-assisted intervention on fixed scores; not deployable, not an upper bound, and not a claim about all temporal rules."})
    return {"records": len(records), "source_study": inherited.relative(study)}


def check(output):
    frozen = inherited.read_json(output / "freeze.json")
    if frozen["schema"] != "reference_pooling_freeze_v1":
        raise ValueError("Unknown pooling freeze")
    inherited.verify(frozen["sources"])
    inherited.verify(frozen["inputs"])
    for package, version in frozen["versions"].items():
        if inherited.importlib.metadata.version(package) != version:
            raise ValueError("Numerical package version changed")
    return inherited.read_json(output / "manifest.json")


def observe(output):
    started = time.perf_counter()
    manifest = check(output)
    precheck = time.perf_counter() - started
    destination = output / "records"
    destination.mkdir(exist_ok=False)
    records, artifacts = [], {}
    read_seconds = pooling_seconds = write_seconds = hash_seconds = 0.
    for record in manifest["records"]:
        tick = time.perf_counter()
        reference_file = inherited.read_json(ROOT / record["reference"])
        if reference_file["id"] != record["id"]:
            raise ValueError("Reference ownership mismatch")
        branches, times = {}, None
        for method in METHODS:
            with np.load(ROOT / record["archives"][method], allow_pickle=False) as archive:
                local_times = archive["times"].copy()
                if times is not None and not np.array_equal(times, local_times):
                    raise ValueError("Branch event grids differ")
                times = local_times
                branches[method] = {k: archive[k].copy() for k in ("path", "log_probabilities")}
        if len(times) != record["event_count"]:
            raise ValueError("Saved event count changed")
        original_metrics = {r["method"]: r for r in inherited.read_json(ROOT / record["fixed_record_metrics"])}
        read_seconds += time.perf_counter() - tick
        tick = time.perf_counter()
        result = analyze_record(times, branches, reference_file["reference"], record["duration"])
        for method in METHODS:
            if not np.isclose(result["totals"]["methods"][method]["original_correct_seconds"], original_metrics[method]["metrics"]["correct_seconds"], atol=1e-9, rtol=0):
                raise ValueError("Span accounting differs from fixed original duration correctness")
        result.update({k: record[k] for k in ("id", "dataset", "population", "source_group", "evaluation_group", "role", "duration")})
        pooling_seconds += time.perf_counter() - tick
        tick = time.perf_counter()
        path = destination / f"{record['id']}.json"
        inherited.save(path, result)
        write_seconds += time.perf_counter() - tick
        tick = time.perf_counter()
        artifacts[inherited.relative(path)] = inherited.digest(path)
        hash_seconds += time.perf_counter() - tick
        records.append(result)
    tick = time.perf_counter()
    groups = defaultdict(list)
    for record in records:
        for level, name in (("dataset", record["dataset"]), ("population", record["population"]), ("source_group", record["evaluation_group"])):
            groups[level, name].append(record)
    summary = [{"level": level, "name": name, **aggregate(group)} for (level, name), group in sorted(groups.items())]
    summary_seconds = time.perf_counter() - tick
    inherited.save(output / "summary.json", summary)
    artifacts[inherited.relative(output / "summary.json")] = inherited.digest(output / "summary.json")
    tick = time.perf_counter()
    check(output)
    postcheck = time.perf_counter() - tick
    marker = {"status": "complete", "records": len(records), "reference_spans": sum(len(r["spans"]) for r in records),
        "zero_reference_records": sum(r["totals"]["reference_seconds"] == 0 for r in records),
        "freeze_sha256": inherited.digest(output / "freeze.json"), "artifacts": artifacts,
        "costs": {"precheck_seconds": precheck, "postcheck_seconds": postcheck, "input_read_seconds": read_seconds,
            "pooling_and_accounting_seconds": pooling_seconds, "summary_seconds": summary_seconds,
            "record_write_seconds": write_seconds, "record_hash_seconds": hash_seconds,
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            "internal_seconds_before_marker_write": time.perf_counter() - started},
        "cost_scope": "Cached-score diagnostic; no fitting, acoustic processing or sequence evaluation. Phase times are nested in wall time; external GNU time includes startup/final writes.",
        "interpretation": "Reference-assisted identity pooling only. No boundary metric is computed or claimed as a method effect."}
    inherited.save(output / "complete.json", marker)
    return {k: marker[k] for k in ("status", "records", "reference_spans", "zero_reference_records")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "check", "observe"))
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--study", type=Path, default=inherited.DEFAULT)
    args = parser.parse_args()
    output = args.output.resolve()
    result = prepare(output, args.study.resolve()) if args.stage == "prepare" else check(output)["counts"] if args.stage == "check" else observe(output)
    print(inherited.json.dumps(inherited.clean(result), indent=2, allow_nan=False))
