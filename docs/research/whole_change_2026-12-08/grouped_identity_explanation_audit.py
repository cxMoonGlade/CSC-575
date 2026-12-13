"""Independently reconstruct the completed post-hoc cell accounting."""
import csv
import hashlib
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from chordrec.model import LABELS

read = lambda path: json.loads(path.read_text())
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
STUDY = ROOT / "results/whole_change/grouped_identity"
OUT = STUDY / "interpretation"
START = time.perf_counter()
meta = read(OUT / "run.json")
hashes = {**read(OUT / "input_hashes.json"), **meta["artifacts"], meta["source"]: meta["source_sha256"]}
for path, digest in hashes.items():
    assert sha(ROOT / path) == digest, path
manifest = read(STUDY / "manifest.json")
groups = {row["group"]: row for row in manifest["groups"]}
valid = {d: sum(g["dataset"] == d and g["event_support_seconds"] > 0 for g in groups.values()) for d in ("klangio", "idmt")}
den = {d: sum(g["event_support_seconds"] for g in groups.values() if g["dataset"] == d) for d in valid}
pred = {(r["id"], r["method"]): r for r in read(STUDY / "prediction_complete.json")["records"]}
with (OUT / "cells.csv").open() as stream:
    saved_cells = list(csv.DictReader(stream))
indexed = {(r["id"], int(r["event_index"])): r for r in saved_cells}
assert len(indexed) == len(saved_cells)
maximum_difference = 0.


def equal(a, b, where):
    global maximum_difference
    if isinstance(a, (bool, np.bool_)):
        assert str(bool(a)).lower() == str(b).lower(), (where, a, b)
    elif isinstance(a, (int, float, np.integer, np.floating)):
        delta = abs(float(a) - float(b))
        maximum_difference = max(maximum_difference, delta)
        assert delta < 1e-9, (where, a, b, delta)
    else:
        assert a == b, (where, a, b)


rows = []
for record in manifest["records"]:
    if record["role"] != "real_oof":
        continue
    evidence = np.load(ROOT / record["evidence"])
    projection, times, original = (evidence[k] for k in ("projection", "times", "path_joint_model"))
    targets = np.load(ROOT / record["target"])["target_seconds"]
    old = np.load(ROOT / pred[record["id"], "E_only"]["archive"])
    dual = np.load(ROOT / pred[record["id"], "E_plus_P"]["archive"])
    assert np.array_equal(original, old["path"])
    maximum = projection.max(axis=1)
    projection_path = projection.argmax(axis=1)
    ties = np.sum(projection == maximum[:, None], axis=1)
    ends = np.r_[times[1:], record["duration"]]
    denominator = groups[record["fit_group"]]["event_support_seconds"]
    for j in range(len(times)):
        a, b, p = int(old["path"][j]), int(dual["path"][j]), int(projection_path[j])
        category = meta["categories"][0 if a == b else 1 if b == p else 2]
        before = -float(targets[j] @ old["log_probabilities"][j])
        after = -float(targets[j] @ dual["log_probabilities"][j])
        row = dict(id=record["id"], dataset=record["dataset"], population=record["population"],
            group=record["fit_group"], fold=record["fold"], event_index=j, start=float(times[j]), end=float(ends[j]),
            category=category, original_label=LABELS[a], projection_argmax_label=LABELS[p], dual_label=LABELS[b],
            support_seconds=float(targets[j].sum()), supported_classes=int(np.count_nonzero(targets[j])),
            original_correct_seconds=float(targets[j, a]), dual_correct_seconds=float(targets[j, b]),
            correct_seconds_delta=float(targets[j, b] - targets[j, a]), original_nll_seconds=before,
            dual_nll_seconds=after, nll_seconds_delta=after - before,
            group_mean_ce_delta_contribution=(after - before) / denominator / valid[record["dataset"]] if denominator else 0.,
            projection_exact_top_count=int(ties[j]), dual_exact_top_count=int(dual["exact_top_counts"][j]),
            dual_is_projection_exact_maximum=bool(projection[j, b] == maximum[j]))
        saved = indexed[record["id"], j]
        assert row.keys() == saved.keys()
        for key, value in row.items():
            equal(value, saved[key], (record["id"], j, key))
        rows.append(row)
assert len(rows) == len(saved_cells) == 38567


def aggregate(selected):
    sums = ("support_seconds", "original_correct_seconds", "dual_correct_seconds", "correct_seconds_delta",
        "original_nll_seconds", "dual_nll_seconds", "nll_seconds_delta", "group_mean_ce_delta_contribution")
    result = {key: sum(row[key] for row in selected) for key in sums}
    result.update(cells=len(selected), files=len({r["id"] for r in selected}), groups=len({r["group"] for r in selected}),
        supported_cells=sum(r["support_seconds"] > 0 for r in selected), zero_support_cells=sum(r["support_seconds"] == 0 for r in selected),
        mixed_cells=sum(r["supported_classes"] > 1 for r in selected),
        correct_seconds_improved_cells=sum(r["correct_seconds_delta"] > 0 for r in selected),
        correct_seconds_harmed_cells=sum(r["correct_seconds_delta"] < 0 for r in selected),
        correct_seconds_equal_cells=sum(r["correct_seconds_delta"] == 0 for r in selected),
        gross_correct_seconds_gain=sum(max(0, r["correct_seconds_delta"]) for r in selected),
        gross_correct_seconds_loss=sum(min(0, r["correct_seconds_delta"]) for r in selected),
        dual_in_projection_maximum_tie_set_cells=sum(r["dual_is_projection_exact_maximum"] for r in selected),
        projection_maximum_tie_cells=sum(r["projection_exact_top_count"] > 1 for r in selected),
        dual_maximum_tie_cells=sum(r["dual_exact_top_count"] > 1 for r in selected))
    return result


for filename, level, count in (("per_record.json", "id", 1254), ("per_group.json", "group", 435), ("summary.json", "dataset", 6)):
    saved_rows = read(OUT / filename)
    assert len(saved_rows) == count
    for saved in saved_rows:
        actual = aggregate([r for r in rows if r[level] == saved[level] and r["category"] == saved["category"]])
        for key, value in actual.items():
            equal(value, saved[key], (filename, saved[level], saved["category"], key))
        if level == "dataset":
            d = saved["dataset"]
            equal(valid[d], saved["effective_groups"], "valid groups")
            equal(den[d], saved["dataset_event_support_seconds"], "supported seconds")
            equal(actual["nll_seconds_delta"] / den[d], saved["duration_ce_delta_contribution"], "duration delta")
published = {(r["name"], r["method"]): r for r in read(STUDY / "evaluation/summaries.json")["rows"] if r["level"] == "dataset"}
for dataset in valid:
    actual = aggregate([r for r in rows if r["dataset"] == dataset])
    before, after = published[dataset, "E_only"], published[dataset, "E_plus_P"]
    equal(actual["group_mean_ce_delta_contribution"], after["group_mean_ce"] - before["group_mean_ce"], "group additivity")
    equal(actual["nll_seconds_delta"] / den[dataset], after["duration_ce"] - before["duration_ce"], "duration additivity")
    equal(actual["correct_seconds_delta"], after["correct_seconds"] - before["correct_seconds"], "accuracy additivity")
result = dict(status="passed", records=418, cells=len(rows), groups=145, effective_groups=valid,
    hashes_checked=len(hashes), record_rows=1254, group_rows=435, summary_rows=6,
    maximum_absolute_numeric_difference=maximum_difference, source_sha256=sha(Path(__file__)),
    source=str(Path(__file__).relative_to(ROOT)), internal_seconds=time.perf_counter() - START,
    peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    prior_attempts=[dict(status="failed", reason="Inline audit attempted unnecessary nonexistent evidence key emissions.", tool_wall_seconds=.37406111),
        dict(status="failed", reason="Inline audit assumed path instead of actual path_joint_model key.", tool_wall_seconds=.37141892)],
    scope="Reconstructed every real-data cell category and exact ties, mixed-target seconds and NLL, all summaries and denominators. No fitting or new decoding. Earlier key errors affected only inline audit scripts; no producer data changed.",
    prior_attempt_process_costs="Separate process timing unavailable; reported tool wall times are not reconstructed CPU costs.")
with (ROOT / "results/whole_change/grouped_identity_interpretation_audit.json").open("x") as stream:
    json.dump(result, stream, indent=2, allow_nan=False)
    stream.write("\n")
print(json.dumps(result))
