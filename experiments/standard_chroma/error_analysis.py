"""Explain disagreements on shared reference time and test one selective edit."""

import argparse
from collections import Counter, defaultdict
import csv
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from population import ROOT, identifiers, load_main, summary, write_csv
from chordrec.strum_metrics import _atoms, _chord_reference, _error_category, evaluate_intervals

NAMES = ("stage1", "stage2", "stage3", "selective")
BASELINES = dict(stage1="stage1", stage2="joint_model", stage3="stage3_fmp")
ARCHIVE = ROOT / "results/standard_chroma/stage3"


def selective_path(scores, sequence):
    """Let the sequence model replace a weak, isolated strum with a neighbor."""
    local = scores.argmax(axis=1)
    ordered = np.sort(scores, axis=1)
    gap = ordered[:, -1] - ordered[:, -2]
    result = local.copy()
    for t in range(1, len(local) - 1):
        left, middle, right = local[t-1:t+2]
        isolated = middle != left and middle != right
        weaker = gap[t] < min(gap[t-1], gap[t+1])
        if isolated and weaker and sequence[t] in (left, right):
            result[t] = sequence[t]
    return result


def run_types(times, path, duration):
    """Distinguish isolated interior events, endpoints and runs of two or more."""
    rows = []
    for i, start in enumerate(times):
        end = times[i+1] if i+1 < len(times) else duration
        if ((i and path[i] == path[i-1]) or (i+1 < len(times) and path[i] == path[i+1])):
            kind = "repeated"
        elif i == 0 or i == len(times)-1:
            kind = "endpoint"
        else:
            kind = "isolated"
        rows.append((start, end, kind))
    return rows


def load_paths(data, model, r):
    name, duration = r["id"], r["duration"]
    folder = data / "stage3"
    with np.load(folder / "observations" / f"{name}.npz") as obs:
        times, scores, ranks = obs["times"], obs["neural"], obs["rank"]
        local = scores.argmax(axis=1)
        np.testing.assert_array_equal(local, obs["original"])
    dest = ARCHIVE / "predictions"
    fit = json.loads((dest / f"fold_{r['fold']}_E_P_sequence.json").read_text())
    if (name not in fit["heldout_records"] or r["fit_group"] in fit["training_groups"]
            or fit["feature"] != "chroma_stft_fmp" or not fit["accepted"]):
        raise ValueError(f"Invalid held-out fit for {name}")
    sequence = model.predict(scores, ranks, fit["theta"], fit["center"]["mean"])
    with np.load(dest / "E_P_sequence" / f"{name}.npz") as saved:
        np.testing.assert_array_equal(times, saved["times"])
        np.testing.assert_array_equal(sequence, saved["path"])
    selected = selective_path(scores, sequence)
    with (data / "stage1/population/predictions" / f"{name}.csv").open() as stream:
        frames = [(float(x["start"]), float(x["end"]), x["label"]) for x in csv.DictReader(stream)]
    tracks = [frames] + [model.intervals(times, path, duration) for path in (local, sequence, selected)]
    return tracks, run_types(times, local, duration)


def account(counts, seconds, truth, first, second):
    if first == second:
        counts["both_correct" if first == truth else "agree_wrong"] += seconds
    elif first == truth:
        counts["first_only"] += seconds
        counts["lost_" + _error_category(truth, second)] += seconds
    elif second == truth:
        counts["second_only"] += seconds
        counts["fixed_" + _error_category(truth, first)] += seconds
    else:
        counts["disagree_wrong"] += seconds


def matched(m):
    return {(p["reference_time"], p["before"], p["after"]) for p in m["change_pairs"]}


def run(main, data, output):
    model = load_main(main)
    records = json.loads((data / "stage3/manifest.json").read_text())["records"]
    with (ARCHIVE / "per_recording.csv").open() as f:
        archive = {(r["id"], r["method"]): r for r in csv.DictReader(f)}
    output.mkdir(parents=True, exist_ok=False)
    metrics = {name: {} for name in NAMES}
    cells, details, edits = defaultdict(Counter), [], []
    with (output / "disagreements.csv").open("w") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["dataset", "id", "start", "end", "reference", *NAMES, "stage2_run"])
        for r in records:
            key, ds = r["id"], r["dataset"]
            tracks, runs = load_paths(data, model, r)
            ref = json.loads((main / r["reference"]).read_text())
            if ref["id"] != key:
                raise ValueError(key)
            truth = _chord_reference(ref["reference"], r["duration"])
            for name, track in zip(NAMES, tracks, strict=True):
                m = evaluate_intervals(ref["reference"], track, r["duration"])
                metrics[name][key] = m
                if name in BASELINES:
                    old = archive[key, BASELINES[name]]
                    for field in ("correct_seconds", "scoreable_seconds", "stable_switches",
                                  "stable_seconds", "change_matches", "change_reference_count"):
                        if abs(m[field] - float(old[field])) > 1e-7:
                            raise ValueError((key, name, field))
                if name != "stage1":
                    base = matched(metrics["stage2"][key])
                    m["lost"], m["gained"] = len(base - matched(m)), len(matched(m) - base)
                details.append(dict(**identifiers(r), method=name, **{
                    k: m.get(k) for k in ("scoreable_seconds", "correct_seconds", "duration_accuracy",
                        "stable_switches", "change_matches", "change_reference_count", "lost", "gained")}))
            for start, stop, label in tracks[-1]:
                edits.append(dict(id=key, start=start, end=stop, label=label))
            # Integrate once on the union of all boundaries. Keep the first-strum prefix.
            for a, b, y, labels in _atoms(truth, *tracks, runs):
                kind = labels.pop() or "prefix"
                if len(set(labels)) > 1:
                    writer.writerow([ds, key, a, b, y, *labels, kind])
                for i, j in combinations(range(len(NAMES)), 2):
                    account(cells[ds, NAMES[i], NAMES[j], "all"], b-a, y, labels[i], labels[j])
                if labels[1] != labels[2]:
                    account(cells[ds, "stage2", "stage3", kind], b-a, y, labels[1], labels[2])

    pairs, totals, grouped = [], [], []
    for (ds, left, right, kind), c in sorted(cells.items()):
        fields = ("both_correct", "first_only", "second_only", "agree_wrong", "disagree_wrong",
                  "lost_other_root", "lost_same_root_wrong_quality", "lost_chord_to_n",
                  "fixed_other_root", "fixed_same_root_wrong_quality", "fixed_chord_to_n")
        pairs.append(dict(dataset=ds, first=left, second=right, stage2_run=kind,
                          **{k: c[k] for k in fields}, net=c["second_only"] - c["first_only"]))
    for ds in ("klangio", "idmt"):
        members = [r for r in records if r["dataset"] == ds]
        for name, data_by_id in metrics.items():
            row = summary(ds, name, records, data_by_id)
            for field in ("lost", "gained"):
                row[field] = (sum(data_by_id[r["id"]][field] for r in members)
                              if name != "stage1" else None)
            totals.append(row)
            print(ds, name, f"{row['duration_accuracy']:.4%}", row["stable_switches"],
                  row["change_matches"], row["lost"], row["gained"])
            for group in sorted({r["fit_group"] for r in members}):
                part = [r for r in members if r["fit_group"] == group]
                grouped.append(dict(fit_group=group, fold=part[0]["fold"],
                                    **summary(ds, name, part, data_by_id)))
        for left, right in combinations(NAMES, 2):
            c = cells[ds, left, right, "all"]
            for name, side in ((left, "first_only"), (right, "second_only")):
                total = sum(metrics[name][r["id"]]["correct_seconds"] for r in members)
                np.testing.assert_allclose(c["both_correct"] + c[side], total, rtol=0, atol=1e-6)
            support = sum(r["full_support_seconds"] for r in members)
            np.testing.assert_allclose(sum(c[k] for k in fields[:5]), support, rtol=0, atol=1e-6)
    for name, rows in (("summary", totals), ("pairs", pairs), ("per_recording", details),
                       ("by_group", grouped), ("selective_intervals", edits)):
        write_csv(output / f"{name}.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--main", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    run(args.main, args.data, args.output)
