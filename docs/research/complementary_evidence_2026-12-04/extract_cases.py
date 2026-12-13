"""Extract two illustrative path changes from saved confirmation outputs."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
LABELS = tuple(f"{root}:{quality}" for quality in ("maj", "min")
               for root in ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"))
CASES = (
    ("delayed_c_to_f_via_g", "recording_4028_phone", 28.9, 31.4, 29.283492063492066),
    ("changed_preceding_labels", "recording_4013_phone", 47.5, 48.8, 48.49446712018141),
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def intervals(path):
    with path.open() as stream:
        return [{"start": float(r["start"]), "end": float(r["end"]), "label": r["label"]}
                for r in csv.DictReader(stream)]


def pair_values(neural, projection, j, before, after):
    previous = float(projection[j - 1, after] - projection[j - 1, before])
    current = float(projection[j, after] - projection[j, before])
    contrast = current - previous
    return {
        "before_label": LABELS[before], "after_label": LABELS[after],
        "is_change": bool(before != after),
        "projection_previous_before": float(projection[j - 1, before]),
        "projection_previous_after": float(projection[j - 1, after]),
        "projection_current_before": float(projection[j, before]),
        "projection_current_after": float(projection[j, after]),
        "projection_previous_after_minus_before": previous,
        "projection_current_after_minus_before": current,
        "projection_change_contrast": contrast,
        "allowed_by_relative_constraint": bool(before == after or contrast > 1e-12),
        "neural_previous_before": float(neural[j - 1, before]),
        "neural_previous_after": float(neural[j - 1, after]),
        "neural_current_before": float(neural[j, before]),
        "neural_current_after": float(neural[j, after]),
    }


def extract(study):
    cases = []
    for name, identifier, start, end, reference_time in CASES:
        directory = study / "confirmation/predictions" / identifier
        paths = {key: directory / value for key, value in (
            ("evidence", "evidence.npz"), ("reference", "reference.csv"),
            ("joint_model", "joint_model.csv"), ("relative", "relative.csv"))}
        interval_sets = {key: intervals(path) for key, path in paths.items() if key != "evidence"}
        with np.load(paths["evidence"], allow_pickle=False) as archive:
            saved = {key: archive[key] for key in archive.files}
        times, neural, projection = saved["times"], saved["neural"], saved["projection"]
        rows = []
        for j, time in enumerate(times):
            if not start < time < end:
                continue
            if j == 0:
                raise ValueError("Case lacks a preceding event")
            row = {"event_index": j, "event_time": float(time), "previous_event_time": float(times[j - 1]),
                   "projection_current_cell_end": float(times[j + 1]) if j + 1 < len(times) else interval_sets["relative"][-1]["end"],
                   "neural_previous": neural[j - 1].tolist(), "neural_current": neural[j].tolist(),
                   "projection_previous": projection[j - 1].tolist(), "projection_current": projection[j].tolist(),
                   "projection_difference": (projection[j] - projection[j - 1]).tolist()}
            for method in ("joint_model", "relative"):
                path = saved[f"path_{method}"]
                row[method] = pair_values(neural, projection, j, int(path[j - 1]), int(path[j]))
            rows.append(row)
        if not rows:
            raise ValueError("Case selection contains no saved events")
        context = {key: [r for r in seq if r["end"] > start and r["start"] < end]
                   for key, seq in interval_sets.items()}
        matching = [r for r in interval_sets["reference"] if abs(r["start"] - reference_time) < 1e-9]
        if len(matching) != 1:
            raise ValueError("Specified reference change is not unique")
        cases.append({
            "case": name, "audio_id": identifier,
            "selection": "Chosen after confirmation for illustration; not a representative sample or a selection for method revision.",
            "context_window_seconds": [start, end], "reference_change_time": reference_time,
            "reference_interval_after_change": matching[0],
            "context_intervals": context, "events": rows,
            "source_files": {key: {"path": str(path.relative_to(ROOT)), "sha256": digest(path)}
                             for key, path in paths.items()},
        })
    return {
        "scope": "Post-confirmation descriptive extraction from frozen predictions; no new prediction or parameter evaluation.",
        "label_order": list(LABELS),
        "neural_values": "E_j(c): saved independent sigmoid scores at detected events; not normalized class probabilities.",
        "projection_values": "P_j(c): linear mean triad scores over the detected-onset cell; no cell-duration multiplier.",
        "relative_rule": "Staying is allowed; a change a to b requires [P_j(b)-P_j(a)]-[P_(j-1)(b)-P_(j-1)(a)] > 1e-12.",
        "interpretation_boundary": "These saved paths describe the tested decoder; they do not identify a physical acoustic cause or establish a general failure mechanism.",
        "cases": cases,
        "extraction_script": {"path": str(Path(__file__).resolve().relative_to(ROOT)), "sha256": digest(Path(__file__).resolve())},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=ROOT / "results/complementary_evidence")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.study / "confirmation/path_cases.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(extract(args.study.resolve()), indent=2, allow_nan=False) + "\n")
    print(output)


if __name__ == "__main__":
    main()
