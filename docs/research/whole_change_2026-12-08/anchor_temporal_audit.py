"""Independent bounded audit of a completed, frozen acoustic diagnostic.

No producer numeric/report helper is imported. The inherited metric matcher is
deliberately reused; raw acoustic frames are not extracted again.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import importlib.metadata
import itertools
import json
import math
from pathlib import Path
import re
import sys
import time
import traceback

import numpy as np
from scipy.stats import rankdata, spearmanr
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[3]
STUDY = ROOT / "results/whole_change/anchor_temporal"
OUT = ROOT / "results/whole_change/anchor_temporal_audit"
sys.path.insert(0, str(ROOT))
from chordrec.model import LABELS
from chordrec.regions import merge
from chordrec.run import read_intervals
from chordrec.strum_metrics import _chord_reference, _events, _inside, _change_scores, evaluate_intervals

KEYS = ("raw_full", "raw_internal", "projected_full", "projected_internal")
CATEGORIES = ("matched_reference_change", "stable_interior", "unmatched_nonstable", "outside_reference")
HALF = 4096 / 22050
INPUTS = {}
CHECKS = Counter()
MAX = defaultdict(float)


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def rel(path):
    path = Path(path).resolve()
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def track(path, expected=None):
    path = Path(path)
    actual = sha(path)
    name = rel(path)
    require(expected is None or actual == expected, f"hash: {name}")
    require(name not in INPUTS or INPUTS[name] == actual, f"changed during audit: {name}")
    INPUTS[name] = actual
    return actual


def read(path):
    track(path)
    return json.loads(Path(path).read_text())


def save(name, value):
    with (OUT / name).open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def compare(actual, expected, where, atol=1e-12):
    CHECKS["recursive_values"] += 1
    if isinstance(expected, dict):
        require(isinstance(actual, dict) and actual.keys() == expected.keys(), f"keys: {where}")
        for key in expected:
            compare(actual[key], expected[key], f"{where}.{key}", atol)
    elif isinstance(expected, (list, tuple)):
        require(isinstance(actual, (list, tuple)) and len(actual) == len(expected), f"length: {where}")
        for i, (a, e) in enumerate(zip(actual, expected)):
            compare(a, e, f"{where}[{i}]", atol)
    elif isinstance(expected, (float, np.floating)):
        require(actual is not None and math.isfinite(actual) and abs(actual - expected) <= atol,
                f"numeric: {where}: {actual!r} vs {expected!r}")
    else:
        require(actual == expected, f"value: {where}: {actual!r} vs {expected!r}")


def array_compare(a, b, where, atol=1e-12):
    a, b = np.asarray(a, float), np.asarray(b, float)
    require(a.shape == b.shape and np.array_equal(np.isfinite(a), np.isfinite(b)), f"array support: {where}")
    mask = np.isfinite(a)
    delta = float(np.max(np.abs(a[mask] - b[mask]))) if np.any(mask) else 0.0
    MAX[where.split(":")[0]] = max(MAX[where.split(":")[0]], delta)
    require(delta <= atol, f"array difference {where}: {delta}")
    CHECKS["array_elements"] += a.size


def structure(times, path, duration):
    ends = [*times[1:], duration]
    runs, membership = [], []
    for index, (state, members) in enumerate(itertools.groupby(enumerate(path), key=lambda x: int(x[1]))):
        members = list(members)
        lo, hi = members[0][0], members[-1][0] + 1
        membership.extend([index] * (hi - lo))
        runs.append(dict(run_index=index, lo=lo, hi=hi, state=state, label=LABELS[state],
                         start=float(times[lo]), end=float(ends[hi - 1]),
                         start_edge=lo - 1 if lo else None, end_edge=hi - 1 if hi < len(path) else None,
                         internal_edges=list(range(lo, hi - 1))))
    abas = []
    for i in range(1, len(runs) - 1):
        if runs[i - 1]["state"] == runs[i + 1]["state"]:
            middle = runs[i]
            abas.append(dict(run_index=i, left_run=i - 1, right_run=i + 1, a=runs[i - 1]["label"],
                             b=middle["label"], **{k: middle[k] for k in ("start", "end", "start_edge", "end_edge", "internal_edges")}))
    return dict(ends=ends, cell_run_index=membership, runs=runs, abas=abas,
                prefix_seconds=float(times[0]) if len(times) else duration)


def supports_and_projection(frame_times, chroma, times, duration, metadata, saved, ident):
    """Dense intersections independently check the producer's sparse slicing."""
    frame_edges = np.concatenate(([0.], (frame_times[:-1] + frame_times[1:]) / 2, [duration]))
    zeros = np.all(chroma == 0, axis=1)
    reasons = {k: [] for k in KEYS}
    pooled = {k: [] for k in ("projected_full", "projected_internal")}
    for i, (start, end) in enumerate(zip(times, [*times[1:], duration])):
        weight = np.clip(np.minimum(frame_edges[1:], end) - np.maximum(frame_edges[:-1], start), 0, None)
        inside = (frame_times - HALF >= start - 1e-12) & (frame_times + HALF <= end + 1e-12)
        total = float(end - start)
        require(abs(weight.sum() - total) < 1e-10, f"full cell support: {ident}:{i}")
        crossing = float(weight[~inside].sum() / total)
        for view in ("full", "internal"):
            w = weight * inside if view == "internal" else weight
            retained = float(w.sum())
            physical = dict(frame_count=int(np.count_nonzero(w)), total_weight_seconds=total,
                            retained_weight_seconds=retained, retained_fraction=retained / total,
                            nominal_crossing_weight_fraction=crossing)
            for representation in ("raw", "projected"):
                key = f"{representation}_{view}"
                actual = metadata["coverage"][key][i]
                compare({k: actual[k] for k in physical}, physical, f"geometry:{ident}:{key}:{i}")
                for field in ("zero_frame_weight_fraction", "all_frame_zero_weight_fraction"):
                    value = actual[field]
                    require((value is None and retained == 0 and field == "zero_frame_weight_fraction")
                            or (value is not None and -1e-12 <= value <= 1 + 1e-12), f"zero coverage bounds: {ident}")
                if representation == "projected":
                    zero_selected = float(w[zeros].sum() / retained) if retained else None
                    compare(actual["zero_frame_weight_fraction"], zero_selected, f"projected zero:{ident}:{i}")
                    compare(actual["all_frame_zero_weight_fraction"], float(weight[zeros].sum() / total), f"projected all zero:{ident}:{i}")
                    q = np.zeros(12, dtype=float)
                    reason = "empty_internal_support" if retained == 0 else None
                    if retained:
                        active = w > 0
                        q = np.sum(chroma[active] * w[active, None], axis=0) / (retained if view == "internal" else total)
                        norm = float(np.linalg.norm(q))
                        if norm:
                            q /= norm
                        else:
                            reason = "zero_mean"
                    pooled[key].append(q)
                else:
                    norm = float(np.linalg.norm(saved[key][i].astype(float)))
                    reason = "empty_internal_support" if retained == 0 else "zero_mean" if norm == 0 else None
                    if retained and actual["zero_frame_weight_fraction"] == 1:
                        require(norm == 0, f"raw zero frames imply zero pool: {ident}:{i}")
                    if view == "full":
                        compare(actual["zero_frame_weight_fraction"], actual["all_frame_zero_weight_fraction"], f"raw full zero:{ident}:{i}")
                reasons[key].append(reason)
                compare(metadata["cell_reasons"][key][i], reason, f"cell reason:{ident}:{key}:{i}")
        CHECKS["cells_support_checked"] += 1
    for key, values in pooled.items():
        array_compare(saved[key], values, f"projected_pool:{ident}:{key}")
    return reasons


def signals(saved, reasons, observed, ident):
    result = {}
    for key in KEYS:
        values = saved[key]
        require(values.dtype == (np.float32 if key.startswith("raw") else np.float64), f"dtype:{ident}:{key}")
        require(values.shape[1] == (754 if key.startswith("raw") else 12), f"width:{ident}:{key}")
        require(np.isfinite(values).all() and np.all(values >= 0), f"finite/nonnegative:{ident}:{key}")
        v = values.astype(float)
        norms = np.sqrt(np.sum(v * v, axis=1))
        require(np.all((norms == 0) | (np.abs(norms - 1) < (2e-7 if key.startswith("raw") else 1e-12))), f"unit vectors:{ident}:{key}")
        calculated, missing = [], []
        for i in range(len(v) - 1):
            bad = [f"{side}:{reasons[key][j] or 'zero_mean'}" for side, j in (("left", i), ("right", i + 1))
                   if reasons[key][j] is not None or norms[j] == 0]
            missing.append(";".join(bad) if bad else None)
            calculated.append(None if bad else 1 - max(-1., min(1., math.fsum(v[i] * v[i + 1]) / (norms[i] * norms[i + 1]))))
        array_compare(observed[key]["distance"], calculated, f"distance:{ident}:{key}")
        compare(observed[key]["reason"], missing, f"edge reasons:{ident}:{key}")
        # Exact persisted distances define ties, after independent fsum validation.
        d = np.asarray(observed[key]["distance"], float)
        finite = np.isfinite(d)
        ranks = np.full(d.shape, np.nan)
        ranks[finite] = (rankdata(d[finite], method="average") - .5) / finite.sum()
        array_compare(observed[key]["rank"], ranks, f"rank:{ident}:{key}", atol=0)
        result[key] = dict(distance=observed[key]["distance"], rank=observed[key]["rank"], reason=missing)
        CHECKS["edge_signal_rows_checked"] += len(d)
    return result


def reference_attachment(times, geometry, reference, duration, metrics):
    ref = _chord_reference(reference, duration)
    spans = merge([(a, b) for a, b, _ in ref])
    stable = [(a + .1, b - .1) for a, b, _ in ref if b - a > .2]
    events = _events(ref)
    timing = _change_scores(events, [(float(t), None, None) for t in times[1:]], spans, .1, False)
    matched = {p["prediction_time"]: p["reference_time"] for p in timing["pairs"]}
    reverse = {p["reference_time"]: p["prediction_time"] for p in timing["pairs"]}
    categories = []
    for t in times[1:]:
        categories.append("matched_reference_change" if t in matched else "stable_interior" if _inside(t, stable)
                          else "unmatched_nonstable" if _inside(t, spans) else "outside_reference")
    labelled = {(p["reference_time"], p["before"], p["after"]) for p in metrics["change_pairs"]}
    timing_ids = {p["reference_time"] for p in metrics["boundary_pairs"]}
    edge_indices = {float(t): i for i, t in enumerate(times[1:])}
    changes = []
    for index, event in enumerate(events):
        t = event[0]
        inside = next((r["run_index"] for r in geometry["runs"] if r["start"] < t < r["end"]), None)
        edge = edge_indices.get(reverse.get(t))
        kind = None if edge is None else "internal" if geometry["cell_run_index"][edge] == geometry["cell_run_index"][edge + 1] else "run_boundary"
        changes.append(dict(reference_id=list(event), reference_index=index, inside_unchanged_run=inside,
                            matched_event_time=reverse.get(t), matched=t in reverse, matched_event_edge_index=edge,
                            matched_event_edge_type=kind, original_labelled_identity_matched=event in labelled,
                            original_timing_identity_matched=t in timing_ids))
    return dict(normalized_reference=ref, scoreable_seconds=sum(b - a for a, b, _ in ref), zero_reference_support=not ref,
                edge_categories=categories, edge_reference_times=[matched.get(float(t)) for t in times[1:]],
                timing_all_event_edges=timing, reference_changes=changes,
                unmatched_reference_changes=[r["reference_id"] for r in changes if not r["matched"]])


def classify_aba(aba, metrics, ref):
    def matched(t, a, b):
        return any(abs(p["prediction_time"] - t) < 1e-8 and p["before"] == a and p["after"] == b for p in metrics["change_pairs"])
    t, end, a, b = (aba[k] for k in ("start", "end", "a", "b"))
    true_start = matched(t, a, b)
    category = "true_matched" if true_start else "stable_false" if _inside(t, [(x + .1, y - .1) for x, y, _ in ref if y - x > .2]) else "unmatched_nonstable" if _inside(t, merge([(x, y) for x, y, _ in ref])) else "outside_reference"
    excursion = "true_excursion" if true_start and matched(end, b, a) else "false_excursion" if any(label == a and x + .1 < t and end < y - .1 for x, y, label in ref) else "other_excursion"
    return dict(transition_category=category, excursion_category=excursion)


def quantiles(values):
    a = np.asarray(values, float)
    finite = a[np.isfinite(a)]
    q = np.percentile(finite, [25, 50, 75], method="linear").tolist() if len(finite) else [None] * 3
    return dict(total=len(a), finite=len(finite), missing=len(a) - len(finite), **dict(zip(("q1", "median", "q3"), q)))


def pair(left, right):
    a, b = np.asarray(left, float), np.asarray(right, float)
    finite = np.isfinite(a) & np.isfinite(b)
    n = int(finite.sum())
    reason = "fewer_than_two_finite_pairs" if n < 2 else "zero_variance" if np.ptp(a[finite]) == 0 or np.ptp(b[finite]) == 0 else None
    return dict(total_edges=len(a), finite_pairs=n, missing_pairs=len(a) - n, coverage=n / len(a) if len(a) else None,
                correlation=float(spearmanr(a[finite], b[finite]).statistic) if reason is None else None, reason=reason)


def timer(path, stage):
    track(path)
    text = path.read_text()
    fields = {"user_seconds": r"User time \(seconds\)", "system_seconds": r"System time \(seconds\)",
              "peak_rss_kib": r"Maximum resident set size \(kbytes\)", "exit_status": r"Exit status",
              "wall_seconds": r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\)"}
    result = {}
    for field, pattern in fields.items():
        match = re.findall(r"^\s*" + pattern + r":\s*(\S+)\s*$", text, re.MULTILINE)
        require(len(match) == 1, f"GNU time field:{stage}:{field}")
        result[field] = sum(float(p) * 60 ** i for i, p in enumerate(reversed(match[0].split(":")))) if field == "wall_seconds" else float(match[0])
        require(math.isfinite(result[field]) and result[field] >= 0, f"GNU time finite:{stage}")
    require(result["exit_status"] == 0, f"process exit:{stage}")
    require(f"anchor_temporal.py {stage}" in text and text.count("Command being timed:") == 1, f"GNU time command:{stage}")
    return dict(path=rel(path), **result)


def audit():
    frozen = read(STUDY / "freeze.json")
    freeze_hash = track(STUDY / "freeze.json", "41c1069aa3af0a307f62e4d63f8c2ce512a40c68c8b6b4902506ff32b9832401")
    manifest = read(STUDY / "manifest.json")
    am = read(STUDY / "acoustic_manifest.json")
    observed = read(STUDY / "observation_complete.json")
    annotated = read(STUDY / "annotation_complete.json")
    for marker in (observed, annotated):
        require(marker["status"] == "complete" and marker["freeze_sha256"] == freeze_hash, "completion/freeze link")
        track(STUDY / "acoustic_manifest.json", marker["acoustic_manifest_sha256"])
    track(STUDY / "manifest.json", frozen["manifest_sha256"])
    for key in ("sources", "acoustic_inputs", "evaluation_inputs"):
        for name, expected in frozen[key].items():
            track(ROOT / name, expected)
    for name, expected in frozen["sources"].items():
        track(STUDY / "source_snapshot" / name, expected)
    for name, version in frozen["versions"].items():
        require(importlib.metadata.version(name) == version, f"package version:{name}")
    for subtree, inventory in (("acoustic", am["artifacts"]), ("annotations", annotated["artifacts"])):
        actual = {rel(p) for p in (STUDY / subtree).rglob("*") if p.is_file()}
        require(actual == set(inventory), f"complete artifact inventory:{subtree}")
        for name, expected in inventory.items():
            track(ROOT / name, expected)
    require(am["reference_or_old_action_contents_read"] is False, "acoustic/reference stage assertion")
    compare(am["raw_bins"], list(range(25, 779)), "raw bins")
    records = {r["id"]: r for r in manifest["records"]}
    evaluations = {r["id"]: r for r in manifest["evaluation_records"]}
    require(len(records) == 1122 and records.keys() == evaluations.keys(), "unique complete material")
    grid_index = {(g["grid_id"], g["measured_audio_id"]): g for g in am["grids"]}
    expected_grids = {(r["id"], r["id"]) for r in records.values()} | {(r["id"], r["counterpart_id"]) for r in records.values() if r["counterpart_id"]}
    require(len(grid_index) == len(am["grids"]) == 1284 and grid_index.keys() == expected_grids, "own and counter grids")
    print(json.dumps({"stage": "hashes", "verified_files": len(INPUTS)}), flush=True)
    structures, grid_data = {}, {}
    counts = Counter(files=len(records))
    population_counts, pair_groups = Counter(), defaultdict(list)
    for ident, record in records.items():
        population_counts[record["population"]] += 1
        with np.load(ROOT / record["grid"], allow_pickle=False) as g, np.load(ROOT / record["evidence"], allow_pickle=False) as evidence:
            times, path = g["times"], g["path"]
            require(np.array_equal(times, evidence["times"]) and np.array_equal(path, evidence["path_joint_model"]), f"original grid:{ident}")
            require(np.array_equal(path, np.argmax(evidence["neural"], axis=1)), f"original argmax:{ident}")
        geometry = structure(times, path, record["duration"])
        structures[ident] = (times, path, geometry)
        compare(record["prefix_seconds"], geometry["prefix_seconds"], f"prefix:{ident}")
        counts.update(own_cells=len(times), own_edges=len(times) - 1, runs=len(geometry["runs"]), abas=len(geometry["abas"]))
        if record["counterpart_id"]:
            other = records[record["counterpart_id"]]
            require(record["dataset"] == other["dataset"] == "klangio" and other["counterpart_id"] == ident,
                    f"reciprocal Klangio pair:{ident}")
            require(record["source_group"] == other["source_group"] and record["duration"] == other["duration"], f"pair source/duration:{ident}")
            require(sha(ROOT / evaluations[ident]["reference"]) == sha(ROOT / evaluations[other["id"]]["reference"]), f"pair reference:{ident}")
            pair_groups[record["source_group"]].append(ident)
    require(len(pair_groups) == 81 and all(len(v) == 2 for v in pair_groups.values()), "81 two-channel source groups")
    compare(dict(population_counts), dict(original_development=16, original_confirmation_exposed=16, onset_confirmation_exposed=24,
            confirmation=24, constructed_exposed=704, idmt_128_exposed=128, klangio_primary=80, klangio_constant_control=2, idmt_ibanez=128), "population inventory")
    for record_number, (measured_id, measured) in enumerate(records.items(), 1):
        with np.load(ROOT / measured["projection"], allow_pickle=False) as projection:
            ft, chroma, duration = projection["times"], projection["chroma"].T, float(projection["duration"])
        require(duration == measured["duration"] and chroma.shape == (len(ft), 12), f"projection geometry:{measured_id}")
        for grid_id in [measured_id] + ([measured["counterpart_id"]] if measured["counterpart_id"] else []):
            grid = grid_index[grid_id, measured_id]
            metadata = read(ROOT / grid["metadata"])
            times, path, geometry = structures[grid_id]
            with np.load(ROOT / grid["vectors"], allow_pickle=False) as z:
                require(set(z.files) == set(KEYS), f"four saved views:{measured_id}:{grid_id}")
                vectors = {k: z[k] for k in KEYS}
            for field, expected in dict(grid_id=grid_id, measured_audio_id=measured_id, own_grid=grid_id == measured_id,
                                        duration=duration, population=records[grid_id]["population"], source_group=records[grid_id]["source_group"]).items():
                compare(metadata[field], expected, f"grid metadata:{grid_id}:{field}")
            for field, expected in dict(times=times.tolist(), path=path.tolist(), ends=geometry["ends"],
                                        cell_run_index=geometry["cell_run_index"], prefix_seconds=geometry["prefix_seconds"],
                                        edge_times=times[1:].tolist(), edge_run_boundary=(path[1:] != path[:-1]).tolist(), abas=geometry["abas"]).items():
                compare(metadata[field], expected, f"grid geometry:{grid_id}:{field}")
            require(all(v.shape[0] == len(times) for v in vectors.values()), f"all cells:{grid_id}")
            reasons = supports_and_projection(ft, chroma, times, duration, metadata, vectors, f"{measured_id}/{grid_id}")
            verified_signals = signals(vectors, reasons, metadata["signals"], f"{measured_id}/{grid_id}")
            expected_runs = []
            for run in geometry["runs"]:
                endpoints = {}
                for key in KEYS:
                    endpoints[key] = {}
                    for which in ("start", "end"):
                        index = run[f"{which}_edge"]
                        endpoints[key][which] = {k: verified_signals[key][k][index] for k in ("distance", "rank", "reason")} if index is not None else dict(distance=None, rank=None, reason="absent_adjacent_cell")
                expected_runs.append(dict(**run, endpoint_signals=endpoints))
            compare(metadata["runs"], expected_runs, f"run endpoints:{grid_id}")
            grid_data[grid_id, measured_id] = metadata
            counts.update(grids=1, cells=len(times), edges=len(times) - 1)
        if record_number % 100 == 0:
            print(json.dumps({"stage": "numeric", "files": record_number}), flush=True)
    compare(dict(counts), manifest["counts"], "manifest counts")
    compare(am["counts"], {k: counts[k] for k in am["counts"]}, "observed counts")
    compare(observed["counts"], am["counts"], "observation completion counts")
    groups = defaultdict(list)
    fields = ("scope", "population", "group", "representation", "view", "original_edge_type", "reference_category")
    rows_all, paired_all, by_performance, global_cache = [], [], defaultdict(list), {}
    zero_support = runs_total = abas_total = 0
    reference_counts = Counter()
    for ident, record in records.items():
        times, path, geometry = structures[ident]
        evaluation = evaluations[ident]
        own = grid_data[ident, ident]
        annotation = read(STUDY / "annotations/records" / f"{ident}.json")
        reference = read_intervals(ROOT / evaluation["reference"])
        old_metrics = read(ROOT / evaluation["old_metrics"])["joint_model"]
        prediction = [(r["start"], r["end"], r["label"]) for r in geometry["runs"]]
        if times[0] > 0:
            prediction.insert(0, (0., float(times[0]), "N"))
        metrics = evaluate_intervals(reference, prediction, record["duration"])
        for key in ("change_pairs", "boundary_pairs", "correct_seconds", "scoreable_seconds", "stable_switches"):
            compare(metrics[key], old_metrics[key], f"original metric:{ident}:{key}", atol=1e-10)
        attached = reference_attachment(times, geometry, reference, record["duration"], metrics)
        actual_attachment = {k: annotation["reference_attachment"][k] for k in attached}
        compare(actual_attachment, attached, f"reference attachment:{ident}")
        zero_support += int(attached["zero_reference_support"])
        reference_counts.update(attached["edge_categories"])
        local_rows = []
        for key in KEYS:
            representation, view = key.split("_")
            signal = own["signals"][key]
            for i, t in enumerate(times[1:]):
                left, right = own["coverage"][key][i:i + 2]
                local_rows.append(dict(id=ident, population=record["population"], source_group=record["source_group"],
                    representation=representation, view=view, edge_index=i, time=float(t),
                    original_edge_type="run_boundary" if path[i] != path[i + 1] else "internal",
                    reference_category=attached["edge_categories"][i], reference_time=attached["edge_reference_times"][i],
                    **{k: signal[k][i] for k in ("distance", "rank", "reason")},
                    left_support_fraction=left["retained_fraction"], right_support_fraction=right["retained_fraction"],
                    left_zero_frame_fraction=left["zero_frame_weight_fraction"], right_zero_frame_fraction=right["zero_frame_weight_fraction"],
                    left_crossing_fraction=left["nominal_crossing_weight_fraction"], right_crossing_fraction=right["nominal_crossing_weight_fraction"],
                    crossing_support=left["nominal_crossing_weight_fraction"] > 0 or right["nominal_crossing_weight_fraction"] > 0))
        order = lambda r: (r["representation"], r["view"], r["edge_index"])
        compare(sorted(annotation["own_edges"], key=order), sorted(local_rows, key=order), f"own edge rows:{ident}")
        rows_all.extend(local_rows)
        for scope, group in (("population", record["population"]), ("record", ident), ("source_group", record["source_group"])):
            for representation, view, kind, category in itertools.product(("raw", "projected"), ("full", "internal"), ("run_boundary", "internal"), CATEGORIES):
                groups[(scope, record["population"], group, representation, view, kind, category)]
            for row in local_rows:
                groups[(scope, record["population"], group, row["representation"], row["view"], row["original_edge_type"], row["reference_category"])].append(row)
        run_rows = []
        for run in own["runs"]:
            r = dict(run)
            for which in ("start", "end"):
                edge = r[f"{which}_edge"]
                r[f"{which}_reference_category"] = attached["edge_categories"][edge] if edge is not None else None
                r[f"{which}_reference_time"] = attached["edge_reference_times"][edge] if edge is not None else None
            r["internal_reference_changes"] = [c for c in attached["reference_changes"] if c["inside_unchanged_run"] == r["run_index"]]
            run_rows.append(r)
        compare(annotation["runs"], run_rows, f"annotated runs:{ident}")
        aba_rows = []
        for aba in geometry["abas"]:
            aba_rows.append(dict(**aba, **classify_aba(aba, metrics, attached["normalized_reference"]),
                                start_reference_category=attached["edge_categories"][aba["start_edge"]],
                                end_reference_category=attached["edge_categories"][aba["end_edge"]]))
        compare(annotation["abas"], aba_rows, f"original ABA:{ident}")
        runs_total += len(run_rows)
        abas_total += len(aba_rows)
        for destination, source in (("old_isolated_actions", "old_isolated_actions"), ("old_observables", "old_observables"), ("old_aba_diagnostics", "old_aba_diagnostics")):
            compare(annotation[destination], read(ROOT / evaluation[source]) if evaluation[source] else None, f"prior retained:{ident}:{destination}")
        global_path = evaluation["old_global_rows"]
        if global_path not in global_cache:
            global_cache[global_path] = defaultdict(list)
            for row in read(ROOT / global_path):
                global_cache[global_path][row["id"]].append(row)
        compare(annotation["old_method_metrics_and_identity_traces"], global_cache[global_path][ident], f"all prior methods:{ident}")
        paired_rows = []
        if record["counterpart_id"]:
            counterpart = grid_data[ident, record["counterpart_id"]]
            compare(own["edge_times"], counterpart["edge_times"], f"paired same file clock:{ident}")
            for key in KEYS:
                representation, view = key.split("_")
                paired_rows.append(dict(population=record["population"], source_group=record["source_group"], grid_id=ident,
                    first_audio_id=ident, second_audio_id=record["counterpart_id"], representation=representation, view=view,
                    synchronization=manifest["synchronization"], **pair(own["signals"][key]["rank"], counterpart["signals"][key]["rank"])))
        pair_order = lambda r: (r["grid_id"], r["representation"], r["view"])
        compare(sorted(annotation["paired_source_grid_correlations"], key=pair_order), sorted(paired_rows, key=pair_order), f"paired Spearman:{ident}")
        paired_all.extend(paired_rows)
        for row in paired_rows:
            by_performance[row["source_group"]].append(row)
    summary = read(STUDY / "annotations/distribution_summaries.json")
    require(len(summary) == len(groups), "all including empty summary groups")
    for actual in summary:
        group_key = tuple(actual[k] for k in fields)
        require(group_key in groups, f"unknown/duplicate summary:{group_key}")
        values = groups.pop(group_key)
        expected = dict(zip(fields, group_key))
        expected.update(total=len(values), crossing_support_count=sum(v["crossing_support"] for v in values),
                        missing_reasons=dict(Counter(v["reason"] for v in values if v["reason"] is not None)))
        for field in ("distance", "rank", "left_support_fraction", "right_support_fraction", "left_zero_frame_fraction", "right_zero_frame_fraction"):
            expected[field] = quantiles([v[field] for v in values])
        compare(actual, expected, f"distribution summary:{group_key}")
    require(not groups, "no omitted summary groups")
    compare(sorted(read(STUDY / "annotations/paired_correlations.json"), key=pair_order), sorted(paired_all, key=pair_order), "paired aggregate")
    actual_by = read(STUDY / "annotations/paired_by_performance.json")
    require(actual_by.keys() == by_performance.keys(), "paired performance groups")
    for key, values in by_performance.items():
        compare(sorted(actual_by[key], key=pair_order), sorted(values, key=pair_order), f"paired performance:{key}")
    expected_counts = dict(records=len(records), own_edges=len(rows_all) // 4, edge_signal_rows=len(rows_all),
                           paired_source_grid_signal_rows=len(paired_all), paired_performances=len(by_performance),
                           original_runs=runs_total, original_abas=abas_total, zero_support_records=zero_support)
    compare(annotated["counts"], expected_counts, "annotation counts")
    process_costs = {stage: timer(ROOT / f"results/whole_change/anchor_temporal_{stage}_process_time.txt", stage)
                     for stage in ("prepare", "observe", "annotate")}
    internal = dict(prepare=frozen["prepare_internal_seconds_before_final_write"],
                    observe=observed["internal_seconds_before_marker_write"], annotate=annotated["internal_seconds_before_marker_write"])
    for stage in process_costs:
        require(0 < internal[stage] <= process_costs[stage]["wall_seconds"] + .02, f"whole process covers internal:{stage}")
    ac = read(STUDY / "acoustic/costs.json")
    require({r["id"] for r in ac["records"]} == records.keys() and len(ac["records"]) == len(records), "acoustic record costs")
    for r in ac["records"]:
        phases = [v for k, v in r.items() if k.endswith("_seconds") and k not in ("measured_phase_seconds", "remaining_record_overhead_seconds")]
        require(all(v >= 0 for v in phases) and r["remaining_record_overhead_seconds"] >= 0, f"nonnegative measured phases:{r['id']}")
        compare(sum(phases), r["measured_phase_seconds"], f"phase sum:{r['id']}")
        compare(r["measured_phase_seconds"] + r["remaining_record_overhead_seconds"], r["record_wall_seconds_nested"], f"record overhead:{r['id']}")
    require(sum(r["record_wall_seconds_nested"] for r in ac["records"]) + ac["frozen_verification_seconds"] <= internal["observe"], "observation phase containment")
    anc = read(STUDY / "annotations/costs.json")
    require({r["id"] for r in anc["records"]} == records.keys() and len(anc["records"]) == len(records), "annotation record costs")
    compare(sum(r["reference_attachment_and_pairing_seconds"] for r in anc["records"]), anc["reference_attachment_and_pairing_seconds"], "annotation nested costs")
    phases = {k: v for k, v in anc.items() if k.endswith("_seconds")}
    require(all(v >= 0 for v in phases.values()) and sum(phases.values()) <= internal["annotate"], "annotation phase containment")
    # Check immutable binding again after all calculations, without re-extraction.
    for name, expected in list(INPUTS.items()):
        require(sha(ROOT / name) == expected, f"changed after audit read:{name}")
    return dict(status="passed", freeze_sha256=freeze_hash, counts=dict(counts), annotation_counts=expected_counts,
                populations=dict(population_counts), reference_edge_categories=dict(reference_counts),
                summary_rows=len(summary), checked=dict(CHECKS), maximum_absolute_numeric_differences=dict(MAX),
                whole_process_diagnostic_costs=process_costs, internal_stage_wall_seconds=internal,
                raw_extraction_repeated=False, central_metric_matcher_reused=True,
                numeric_scope="All persisted vectors and distances; SciPy exact-tie ranks and Spearman; cached chroma pooling; complete frame-cell support geometry; all references, original IDs, ABA labels, own-grid summaries and prior outcome copies.",
                limits=["Raw FFT and raw zero-frame fractions were not independently re-extracted. Their saved vector consistency, range and shared geometric support were checked.",
                        "Historical older Klangio frame hashes remain unknown; this audit checks the new freeze and preserved old-event bindings.",
                        "Paired channels use shared file clocks; acoustic offset and drift remain unknown.",
                        "This is an audit of an exposed-data diagnostic, not a predictive method confirmation."],
                numerical_comparison_tolerance="1e-12 absolute for alternate reduction orders; exact midranks; 1e-10 for recomputed old duration sums. These are audit precision checks, not signal thresholds.")


def main():
    OUT.mkdir(exist_ok=False)
    started = time.perf_counter()
    track(Path(__file__))
    try:
        with threadpool_limits(limits=1):
            result = audit()
        result["audit_internal_seconds_before_output"] = time.perf_counter() - started
        result["audit_source_sha256"] = sha(Path(__file__))
        save("inputs.json", INPUTS)
        save("run.json", result)
        print(json.dumps(result, sort_keys=True), flush=True)
    except BaseException as error:
        save("inputs_before_failure.json", INPUTS)
        save("failure.json", dict(status="failed", error=repr(error), traceback=traceback.format_exc(),
             audit_source_sha256=sha(Path(__file__)), elapsed_seconds=time.perf_counter() - started,
             checked=dict(CHECKS), maximum_absolute_numeric_differences=dict(MAX)))
        raise


if __name__ == "__main__":
    main()
