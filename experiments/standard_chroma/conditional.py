"""Compare held-out conditional loss for the original and FMP chroma cues."""

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from chordrec.structured_sequence import METHODS, _training_item, centered_rank, summarize
from chordrec.structured_sequence_kernel import expected_features, partition

ARCHIVE = ROOT / "results/whole_change/structured_sequence"
CONTROL, JOINT = METHODS


def read(path):
    return json.loads(path.read_text())


def losses(study, manifest):
    """Score each supported block with the fit that excluded its source group."""
    fits = {}
    for fold in {r["fold"] for r in manifest["records"]}:
        for method in METHODS:
            fit = read(study / "predictions" / f"fold_{fold}_{method}.json")
            if (fit["fold"], fit["method"], fit["accepted"]) != (fold, method, True):
                raise ValueError(f"Invalid fit for fold {fold}, {method}")
            if method == CONTROL and fit["theta"][2] != 0:
                raise ValueError("Expected zero chroma weight for the control")
            fits[fold, method] = fit

    for record in manifest["records"]:
        item = _training_item(study, record)
        n = sum(hi - lo for lo, hi in item["blocks"])
        for method in METHODS:
            fit = fits[record["fold"], method]
            theta = np.asarray(fit["theta"], float)
            x = centered_rank(item["rank"], fit["center"]["mean"])
            loss = 0.0
            for lo, hi in item["blocks"]:
                neural = item["neural"][lo:hi]
                cue = x[lo:hi - 1]
                log_z, _ = partition(neural, cue, theta)
                target = expected_features(neural, cue, item["q"][lo:hi])
                loss += log_z - float(theta @ target)
            yield dict(id=record["id"], dataset=record["dataset"], group=item["group"],
                       fold=record["fold"], method=method, positive_cells=n,
                       block_nll=loss, nll_per_positive_cell=loss / n if n else None)


def save(path, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    study = parser.parse_args().study
    manifest = read(study / "manifest.json")
    original = read(ARCHIVE / "manifest.json")
    if manifest["records"] != original["records"] or manifest["groups"] != original["groups"]:
        raise ValueError("Expected the original recordings and source-group folds")
    rows = list(losses(study, manifest))
    archived = read(ARCHIVE / "evaluation/records.json")
    prior = {(r["id"], r["method"]): r for r in archived}
    for row in rows:
        old = prior[row["id"], row["method"]]
        if row["positive_cells"] != old["positive_cells"]:
            raise ValueError(f"Changed reference support for {row['id']}")
        row["archived_nll_per_positive_cell"] = old["nll_per_positive_cell"]

    # Use the same equal-group mean and leave-one-group-out check as the report.
    baseline = {d["dataset"]: d for d in read(ARCHIVE / "evaluation/summary.json")["datasets"]}
    summary = []
    for result in summarize(rows, manifest["groups"])["datasets"]:
        old = baseline[result["dataset"]]
        if result["valid_groups"] != old["valid_groups"]:
            raise ValueError("Changed number of supported groups")
        current = result["loss"]
        summary.append(dict(dataset=result["dataset"], valid_groups=result["valid_groups"],
                            archived_control_nll=old["loss"][CONTROL],
                            archived_projection_nll=old["loss"][JOINT],
                            control_nll=current[CONTROL], fmp_nll=current[JOINT],
                            fmp_minus_control=result["delta"],
                            fmp_minus_projection=current[JOINT] - old["loss"][JOINT],
                            worst_omission_delta=max(r["delta"] for r in result["omissions"]),
                            passes=result["passes"]))
    output = study / "conditional"
    output.mkdir()
    save(output / "summary.csv", summary)
    save(output / "per_recording.csv", rows)
    for row in summary:
        print(row)


if __name__ == "__main__":
    main()
