"""Independently check fixed observable questions on saved controlled outputs."""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "results/whole_change/controlled"
EVALUATION = BASE / "evaluation"
sys.path.insert(0, str(ROOT))
from chordrec.model import LABELS, chord_templates

EPS = 1e-12


def load(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def overlap(start, end, intervals):
    return sum(max(0.0, min(end, b) - max(start, a)) for a, b, *_ in intervals)


def summarize(rows):
    true = [r for r in rows if r["transition_category"] == "true_matched"]
    aba = [r for r in rows if r["is_aba"]]
    true_aba = [r for r in aba if r["excursion_category"] == "true_excursion"]
    selected = [r for r in aba if r["inner_below_both"]]
    return {
        "transition_rows": len(rows), "clips_with_rows": len({r["id"] for r in rows}),
        "correct_transition_denominator": len(true),
        "correct_transitions_nonpositive_local": sum(not r["local_projection_positive"] for r in true),
        "aba_denominator": len(aba), "true_excursion_denominator": len(true_aba),
        "true_excursions_nonpositive_whole_run": sum(r["whole_run_nonpositive"] for r in true_aba),
        "true_excursions_negative_absolute_centre": sum(r["absolute_inner_negative"] for r in true_aba),
        "transition_categories": {c: sum(r["transition_category"] == c for r in rows)
                                  for c in ("true_matched", "stable_false", "unmatched_nonstable", "outside_reference")},
        "excursion_categories": {c: sum(r["excursion_category"] == c for r in rows)
                                 for c in ("true_excursion", "false_excursion", "other_excursion", "not_aba")},
        "bilateral_candidates": len(selected),
        "bilateral_isolated_effects": {c: sum(r["isolated_effect"] == c for r in selected)
                                      for c in ("improves", "harms", "neutral")},
        "bilateral_isolated_correct_seconds_delta_sum": sum(r["isolated_correct_seconds_delta"] for r in selected),
        "bilateral_matched_ends_removed": sum(r["matched_ends_removed"] for r in selected),
        "bilateral_stable_ends_removed": sum(r["audit_stable_ends_removed"] for r in selected),
    }


def recompute_rows(protocol, observed, metrics):
    by_id = defaultdict(list)
    for row in observed:
        by_id[row["id"]].append(row)
    output = []
    for clip in protocol["clips"]:
        folder = EVALUATION / "predictions" / clip["id"]
        with np.load(folder / "evidence.npz", allow_pickle=False) as data:
            times, neural, projection, path = [data[k].copy() for k in
                                               ("times", "neural", "projection", "path_joint_model")]
        assert np.array_equal(path, np.argmax(neural, axis=1))
        if not len(path):
            assert not by_id[clip["id"]]
            continue
        ends = np.r_[times[1:], clip["duration_seconds"]]
        cuts = np.r_[0, np.flatnonzero(np.diff(path)) + 1, len(path)]
        runs = [(int(lo), int(hi)) for lo, hi in zip(cuts[:-1], cuts[1:])]
        assert len(by_id[clip["id"]]) == len(runs) - 1
        means = [np.sum(projection[lo:hi] * (ends[lo:hi] - times[lo:hi])[:, None], axis=0)
                 / sum(ends[lo:hi] - times[lo:hi]) for lo, hi in runs]
        reference = clip["reference_intervals"]
        padding = [r for r in reference if r[2] == "N"]
        chord = [r for r in reference if r[2] != "N"]
        pairs = metrics[clip["id"]]["change_pairs"]
        for row in by_id[clip["id"]]:
            row = dict(row)
            index = row["run_index"]
            lo, hi = runs[index]
            a, b = int(path[lo - 1]), int(path[lo])
            assert (row["before"], row["after"]) == (LABELS[a], LABELS[b])
            assert row["start"] == times[lo] and row["end"] == ends[hi - 1]
            local = float(projection[lo, b] - projection[lo, a] - projection[lo - 1, b] + projection[lo - 1, a])
            left = float(means[index - 1][b] - means[index - 1][a])
            centre = float(means[index][b] - means[index][a])
            for key, value in (("local_projection_contrast", local), ("projection_left_margin", left),
                               ("projection_centre_margin", centre), ("run_projection_contrast", centre - left)):
                assert abs(row[key] - value) < 1e-12, (clip["id"], key)
            assert row["local_projection_positive"] == (local > EPS)
            assert row["absolute_inner_negative"] == (centre < -EPS)
            cells = [(float(times[k]), float(ends[k])) for k in (lo - 1, lo)]
            local_padding = [overlap(start, end, padding) for start, end in cells]
            row["audit_local_cells"] = cells
            row["audit_local_cell_padding_seconds"] = local_padding
            row["audit_direct_local_padding_overlap"] = any(x > EPS for x in local_padding)
            row["audit_stable_ends_removed"] = None
            if row["is_aba"]:
                assert index + 1 < len(runs) and path[runs[index + 1][0]] == a
                right = float(means[index + 1][b] - means[index + 1][a])
                assert abs(right - row["projection_right_margin"]) < 1e-12
                assert row["inner_below_both"] == (centre < min(left, right) - EPS)
                assert row["whole_run_nonpositive"] == (centre - left <= EPS or centre - right <= EPS)
                da = overlap(row["start"], row["end"], [r for r in chord if r[2] == LABELS[a]])
                db = overlap(row["start"], row["end"], [r for r in chord if r[2] == LABELS[b]])
                assert abs(row["isolated_correct_seconds_delta"] - (da - db)) < 1e-12
                edges = ((row["start"], LABELS[a], LABELS[b]), (row["end"], LABELS[b], LABELS[a]))
                removed = sum(any(abs(t - p["prediction_time"]) < 1e-8 and before == p["before"]
                                  and after == p["after"] for p in pairs) for t, before, after in edges)
                assert removed == row["matched_ends_removed"]
                row["audit_stable_ends_removed"] = sum(any(x + .1 + 1e-9 < t < y - .1 - 1e-9
                                                           for x, y, _ in chord) for t, _, _ in edges)
            output.append(row)
    return output


def cell_contributions(row, clip, feature_path):
    with np.load(feature_path, allow_pickle=False) as data:
        times, chroma = data["times"], data["chroma"]
    edges = np.r_[0.0, (times[:-1] + times[1:]) / 2, clip["duration_seconds"]]
    a, b = LABELS.index(row["before"]), LABELS.index(row["after"])
    frame_margin = (chord_templates()[b] - chord_templates()[a]) @ chroma
    material_start, material_end = clip["chord_span_seconds"]
    details = []
    for start, end in row["audit_local_cells"]:
        weights = np.maximum(0.0, np.minimum(edges[1:], end) - np.maximum(edges[:-1], start))
        material = np.maximum(0.0, np.minimum(edges[1:], min(end, material_end))
                              - np.maximum(edges[:-1], max(start, material_start)))
        padding = weights - material
        total, material_integral, padding_integral = [float(w @ frame_margin) for w in (weights, material, padding)]
        details.append({"span_seconds": [start, end], "duration_seconds": end - start,
                        "material_seconds": float(material.sum()), "padding_seconds": float(padding.sum()),
                        "full_cell_margin": total / (end - start),
                        "material_integral": material_integral, "padding_integral": padding_integral,
                        "material_contribution_to_full_mean": material_integral / (end - start),
                        "padding_contribution_to_full_mean": padding_integral / (end - start),
                        "material_mean_for_attribution_only": material_integral / material.sum() if material.sum() else None,
                        "padding_mean_for_attribution_only": padding_integral / padding.sum() if padding.sum() else None})
    full = details[1]["full_cell_margin"] - details[0]["full_cell_margin"]
    assert abs(full - row["local_projection_contrast"]) < 1e-12
    return {"cells": details, "recomputed_local_contrast": full,
            "material_mean_difference_for_attribution_only": (details[1]["material_mean_for_attribution_only"]
                                                                - details[0]["material_mean_for_attribution_only"]),
            "scope": "A partition of the saved original-cell integrals at fixed construction boundaries; no features, prediction paths, or decision rules changed."}


def main():
    run_path = EVALUATION / "run.json"
    if not run_path.exists():
        raise FileNotFoundError("Evaluation has not finished")
    protocol_path = Path(__file__).with_name("controlled_protocol.json")
    protocol = load(protocol_path)
    observed = load(EVALUATION / "observables.json")
    metrics = {r["id"]: r for r in load(EVALUATION / "per_clip.json") if r["method"] == "joint_model"}
    rows = recompute_rows(protocol, observed, metrics)
    comparisons = []
    for report in load(EVALUATION / "failure_reports.json"):
        part = rows
        for key in ("pattern", "middle_seconds", "reattack", "pair_id", "instrument", "fingering"):
            if report[key] is not None:
                part = [r for r in part if r[key] == report[key]]
        if report["padding_stratum"] != "all":
            part = [r for r in part if r["any_padding_overlap"] == (report["padding_stratum"] == "with_padding")]
        independent = summarize(part)
        for key in ("transition_rows", "correct_transition_denominator", "correct_transitions_nonpositive_local",
                    "true_excursion_denominator", "true_excursions_nonpositive_whole_run",
                    "true_excursions_negative_absolute_centre"):
            assert independent[key] == report[key]
        comparisons.append(True)
    strata = []
    factors = [("overall", None)] + [("factor", factors) for factors in product(("AAA", "ABA"), (.5, 1.5), ("none", "every_0.5"))]
    for scope, factor in factors:
        part = rows if factor is None else [r for r in rows if (r["pattern"], r["middle_seconds"], r["reattack"]) == factor]
        for padding_key in ("any_padding_overlap", "audit_direct_local_padding_overlap"):
            for condition in (None, False, True):
                selected = part if condition is None else [r for r in part if r[padding_key] == condition]
                strata.append({"scope": scope, "factor": factor, "padding_definition": padding_key,
                               "padding_present": condition, **summarize(selected)})
    clips = {r["id"]: r for r in protocol["clips"]}
    rendered = {r["id"]: r for r in load(BASE / "render_manifest.json")["clips"]}
    counterexamples = [r for r in rows if r["transition_category"] == "true_matched" and not r["local_projection_positive"]]
    needed = {rendered[r["id"]]["audio_sha256"]: r["id"] for r in counterexamples}
    feature_paths = {}
    for path in (BASE / "features").glob("*/metadata.json"):
        metadata = load(path)
        key = metadata["specification"]["audio_sha256"]
        if key in needed:
            feature_paths[needed[key]] = path.with_name("features.npz")
    case_rows = []
    for row in counterexamples:
        feature_path = feature_paths[row["id"]]
        case_rows.append({**row, "reference_intervals": clips[row["id"]]["reference_intervals"],
                          "feature_path": str(feature_path.relative_to(ROOT)), "feature_sha256": digest(feature_path),
                          "cell_contributions": cell_contributions(row, clips[row["id"]], feature_path)})
    inputs = [protocol_path, run_path, EVALUATION / "observables.json", EVALUATION / "failure_reports.json",
              EVALUATION / "per_clip.json", BASE / "render_manifest.json", EVALUATION / "inputs.json"]
    result = {"actual_source_scope": "704 constructions from 88 previously exposed IDMT isolated-chord recordings in 44 dependent source pairs; no unused recordings or new prediction rules.",
              "inputs": {str(p.relative_to(ROOT)): digest(p) for p in inputs},
              "script_sha256": digest(__file__), "rows_verified": len(rows),
              "failure_report_rows_verified": len(comparisons), "overall": summarize(rows), "strata": strata,
              "zero_observable_clip_count": len(metrics) - len({r["id"] for r in rows}),
              "zero_neural_onset_clips": sum(r["detected_attacks"] == 0 for r in metrics.values()),
              "local_counterexamples": case_rows,
              "bilateral_candidates": [{**r, "reference_intervals": clips[r["id"]]["reference_intervals"]}
                                        for r in rows if r["inner_below_both"]],
              "case_selection": "All cases meeting the prespecified counterexample or bilateral conditions; illustrative inspection follows full-result computation.",
              "padding_interpretation": "The inherited any_padding_overlap flag covers three complete runs. Direct local overlap covers exactly the two onset cells entering the local contrast. Neither classification is a causal intervention.",
              "isolated_edit_interpretation": "Duration deltas and removed-edge counts describe each hypothetical edit alone; no edits were composed and no new predictions were produced."}
    target = BASE / "independent_numerical_audit.json"
    with target.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"output": str(target.relative_to(ROOT)), "rows_verified": len(rows), "overall": result["overall"]}))


if __name__ == "__main__":
    main()
