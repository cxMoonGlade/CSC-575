"""Compare out-of-fold chord scores with the original and selective outputs."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from population import ROOT, identifiers, load_main, score, summary, write_csv
from error_analysis import load_paths, matched, selective_path
from rescore import FEATURES, design

METHODS = ("stage2", "stage3", "selective", "rescore")


def evaluate(main, data, fits, output):
    model = load_main(main)
    records = json.loads((data / "stage3/manifest.json").read_text())["records"]
    folder = ROOT / "results/standard_chroma/error_analysis"
    with (folder / "per_recording.csv").open() as stream:
        baseline = {(r["id"], r["method"]): r for r in csv.DictReader(stream)}
    predictions, detail, by_group, totals = [], [], [], []
    metrics = {name: {} for name in METHODS}
    for r in records:
        key = r["id"]
        fit = json.loads((fits / f"fold_{r['fold']}.json").read_text())
        if not (fit["success"] and fit["fold"] == r["fold"] and tuple(fit["features"]) == FEATURES
                and key in fit["heldout_records"] and r["fit_group"] not in fit["training_groups"]):
            raise ValueError(f"Unexpected fit for {key}")
        x = design(data, key)
        path = (x @ fit["weights"]).argmax(axis=1)
        with np.load(data / "stage3/observations" / f"{key}.npz") as ob:
            times, local, observed_scores = ob["times"], ob["original"], ob["neural"]
        new = model.intervals(times, path, r["duration"])
        predictions.extend(dict(id=key, start=a, end=b, label=c) for a, b, c in new)
        tracks, _ = load_paths(data, model, r)
        for name, track in zip(METHODS, [*tracks[1:], new], strict=True):
            m = metrics[name][key] = score(main, r, track)
            if name != "rescore":
                for field in ("correct_seconds", "stable_switches", "change_matches"):
                    if abs(m[field] - float(baseline[key, name][field])) > 1e-6:
                        raise ValueError((key, field, name))
            old = metrics["stage2"][key]
            m["lost"] = len(matched(old) - matched(m))
            m["gained"] = len(matched(m) - matched(old))
            edges = {v["reference_time"] for v in m["boundary_pairs"]}
            m["timing_lost"] = len({v["reference_time"] for v in old["boundary_pairs"]} - edges)
        with np.load(data / "stage3/targets" / f"{key}.npz") as target:
            seconds = target["target_seconds"]
        with np.load(data / "stage3/predictions/E_P_sequence" / f"{key}.npz") as pred:
            sequence = pred["path"]
        selective = selective_path(observed_scores, sequence)
        edits = selective != local
        eligible = edits & (seconds.sum(axis=1) > 0)
        recovered = seconds[np.arange(len(path)), path]
        previous = seconds[np.arange(len(path)), local]
        novel = (path != local) & (path != sequence)
        np.testing.assert_allclose(recovered.sum(), metrics["rescore"][key]["correct_seconds"],
                                   atol=1e-6, rtol=0)
        both_wrong = eligible & (previous == 0) & (seconds[np.arange(len(path)), sequence] == 0)
        diagnostic = dict(prior_edits=int(edits.sum()), prior_scored=int(eligible.sum()),
                          prior_wholly_wrong=int(both_wrong.sum()),
                          prior_some_recovery=int((both_wrong & (recovered > 0)).sum()),
                          prior_recovered_seconds=recovered[both_wrong].sum(),
                          changed_strums=int((path != local).sum()), other_choice=int(novel.sum()),
                          recovered_both_wrong=recovered[novel].sum(),
                          fixed_vs_stage2=recovered[path != local].sum(),
                          spoiled_vs_stage2=previous[path != local].sum())
        row = dict(**identifiers(r), **diagnostic)
        for name in METHODS:
            m = metrics[name][key]
            row[name + "_seconds"] = m["correct_seconds"]
        detail.append(dict(**row, **{k: metrics["rescore"][key][k] for k in ("scoreable_seconds", "stable_switches",
                              "change_matches", "lost", "gained", "timing_lost")}))
    for ds in ("klangio", "idmt"):
        members = [r for r in records if r["dataset"] == ds]
        for group in sorted({r["fit_group"] for r in members}):
            files = [r for r in members if r["fit_group"] == group]
            by_group.append(dict(dataset=ds, fit_group=group, fold=files[0]["fold"],
                                 scoreable_seconds=sum(r["full_support_seconds"] for r in files),
                                 **{name + "_seconds":sum(metrics[name][r["id"]]["correct_seconds"]
                                    for r in files) for name in METHODS}))
        for name in METHODS:
            row = summary(ds, name, records, metrics[name])
            for field in ("lost", "gained", "timing_lost"):
                row[field] = sum(metrics[name][r["id"]][field] for r in members)
            totals.append(row)
            print(ds, name, f"{row['duration_accuracy']:.4%}", row["stable_switches"],
                  row["change_matches"], row["lost"], row["gained"], row["timing_lost"])
        print({k:sum(r[k] for r in detail if r["dataset"] == ds) for k in diagnostic})
    output.mkdir(parents=True, exist_ok=False)
    for filename, rows in (("summary", totals), ("per_recording", detail),
                           ("by_group", by_group), ("intervals", predictions)):
        write_csv(output / (filename + ".csv"), rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--fits", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evaluate(args.main, args.data, args.fits, args.output)
