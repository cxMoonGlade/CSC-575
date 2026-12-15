"""Compare held-out paths on the same full-duration scoring regions."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from population import STUDY, identifiers, load_main, score, summary, verify, write_csv

SYSTEMS = ("stage1", "joint_model", "E_sequence", "E_P_sequence", "stage3_fmp")


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def predictions(study, stage1, model, record):
    key = record["id"]
    rows = read(stage1 / "predictions" / f"{key}.csv")
    yield "stage1", [(float(r["start"]), float(r["end"]), r["label"]) for r in rows]
    with np.load(study / "observations" / f"{key}.npz") as data:
        times, scores, rank = data["times"], data["neural"], data["rank"]
        yield "joint_model", model.intervals(times, data["original"], record["duration"])
    for name, root, method in (("E_sequence", study, "E_sequence"),
                               ("E_P_sequence", STUDY, "E_P_sequence"),
                               ("stage3_fmp", study, "E_P_sequence")):
        folder = root / "predictions"
        fit = json.loads((folder / f"fold_{record['fold']}_{method}.json").read_text())
        if key not in fit["heldout_records"] or record["fit_group"] in fit["training_groups"]:
            raise ValueError(f"Invalid holdout for {key}")
        with np.load(folder / method / f"{key}.npz") as data:
            path = data["path"]
            np.testing.assert_array_equal(data["times"], times)
            np.testing.assert_array_equal(data["theta"], fit["theta"])
        if root == study:
            replay = model.predict(scores, rank, fit["theta"], fit["center"]["mean"])
            np.testing.assert_array_equal(replay, path)
        yield name, model.intervals(times, path, record["duration"])


def matched(metric):
    return {(p["reference_time"], p["before"], p["after"]) for p in metric["change_pairs"]}


def run(main, stage1, study):
    model = load_main(main)
    records = json.loads((study / "manifest.json").read_text())["records"]
    metrics = {name: {} for name in SYSTEMS}
    details = []
    for record in records:
        key = record["id"]
        for name, intervals in predictions(study, stage1, model, record):
            metrics[name][key] = score(main, record, intervals)
        original = matched(metrics["joint_model"][key])
        for name in SYSTEMS:
            m = metrics[name][key]
            m["labelled_identity_lost"] = len(original - matched(m))
            m["labelled_identity_new"] = len(matched(m) - original)
            scalar = {k: v for k, v in m.items() if not isinstance(v, (list, dict))}
            details.append(dict(**identifiers(record), method=name, **scalar))
    totals, folds = [], []
    for dataset in ("klangio", "idmt"):
        for name, data in metrics.items():
            row = summary(dataset, name, records, data)
            for field in ("labelled_identity_lost", "labelled_identity_new"):
                row[field] = sum(data[r["id"]][field] for r in records if r["dataset"] == dataset)
            baseline = "joint_model" if name in ("stage1", "stage3_fmp") else name
            verify(row, baseline)
            totals.append(row)
            for fold in range(5):
                members = [r for r in records if r["fold"] == fold]
                folds.append(dict(fold=fold, **summary(dataset, name, members, data)))
            print(dataset, name, f"{row['duration_accuracy']:.4%}", row["stable_switches"],
                  row["change_matches"], row["labelled_identity_lost"], row["labelled_identity_new"])
    write_csv(study / "per_recording.csv", details)
    write_csv(study / "by_fold.csv", folds)
    write_csv(study / "summary.csv", totals)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main", type=Path, required=True)
    parser.add_argument("--stage1", type=Path, required=True)
    parser.add_argument("--study", type=Path, required=True)
    args = parser.parse_args()
    run(args.main, args.stage1, args.study)
