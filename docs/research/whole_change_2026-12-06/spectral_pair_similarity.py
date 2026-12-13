"""Describe fixed neighbouring pairs in the existing 4013 spectral audit.

Pairing was requested after inspection of the complete 24-interval sequence;
this is a diagnostic description, not a pre-registered hypothesis test.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
AUDIT = ROOT / "results/whole_change/spectral_interval_audit"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    output = AUDIT / "pair_similarity.json"
    if output.exists():
        raise FileExistsError(output)
    previous = json.loads((AUDIT / "inspection.json").read_text())
    for path, expected in {**previous["input_sha256"], **previous["source_sha256"]}.items():
        assert digest(ROOT / path) == expected, path
    rows, summaries, inputs = [], [], {}
    for channel in ("phone", "line"):
        path = AUDIT / f"recording_4013_{channel}_arrays.npz"
        inputs[str(path.relative_to(ROOT))] = digest(path)
        with np.load(path) as arrays:
            frequency = arrays["frequency_hz"]
            vectors = {
                "raw_fft_magnitude_65_2095_hz": arrays["spectrum"][:, (frequency >= 65) & (frequency <= 2095)],
                "cqt_60_note_magnitudes": arrays["cqt_notes"],
                "projection_12_pitch_classes": arrays["projection"],
            }
            for method, values in vectors.items():
                assert values.shape[0] == 24
                norms = np.linalg.norm(values, axis=1)
                assert np.all(norms > 0)
                unit = values / norms[:, None]
                similarities = np.sum(unit[:-1] * unit[1:], axis=1)
                for start, similarity in enumerate(similarities):
                    rows.append({"recording": "recording_4013", "channel": channel,
                                 "representation": method, "left_interval": start,
                                 "right_interval": start + 1,
                                 "fixed_group": "within_pair" if start % 2 == 0 else "between_pairs",
                                 "cosine_similarity": float(similarity)})
                for group, offset in (("within_pair", 0), ("between_pairs", 1)):
                    selected = similarities[offset::2]
                    summaries.append({"channel": channel, "representation": method, "fixed_group": group,
                                      "count": len(selected), "mean": float(np.mean(selected)),
                                      "median": float(np.median(selected)), "minimum": float(np.min(selected)),
                                      "maximum": float(np.max(selected))})
    inputs[str((AUDIT / "inspection.json").relative_to(ROOT))] = digest(AUDIT / "inspection.json")
    document = {
        "selection": "All 24 reference intervals of recording 4013, both channels; no interval omitted.",
        "comparison": "Cosine similarity of fixed central-window spectral vectors across all adjacent intervals.",
        "groups": {"within_pair": "(0,1), (2,3), ..., (22,23)",
                   "between_pairs": "(1,2), (3,4), ..., (21,22)"},
        "scope": "Post-inspection diagnostic. Descriptive summaries only; overlapping edges and paired channels are not independent samples. Similarity does not adjudicate chord labels or locate transitions.",
        "input_sha256": inputs,
        "source_sha256": {str(Path(__file__).relative_to(ROOT)): digest(Path(__file__))},
        "summaries": summaries,
        "adjacent_interval_similarities": rows,
    }
    output.write_text(json.dumps(document, indent=2) + "\n")
    with (AUDIT / "pair_similarity.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in summaries:
        print(row["channel"], row["representation"], row["fixed_group"], row["count"],
              f'mean={row["mean"]:.4f}', f'median={row["median"]:.4f}',
              f'range={row["minimum"]:.4f}..{row["maximum"]:.4f}')


if __name__ == "__main__":
    main()
