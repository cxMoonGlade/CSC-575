"""Trace joint-to-relative path changes in the completed controlled study."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from chordrec.complement_decode import path_intervals
from chordrec.model import LABELS
from chordrec.run import read_intervals, save_json
from chordrec.strum_metrics import _chord_reference, _inside, evaluate_intervals


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def transitions(intervals):
    return {(float(a[1]), a[2], b[2]) for a, b in zip(intervals[:-1], intervals[1:])
            if a[1] == b[0] and a[2] != b[2]}


def edge_record(edge):
    return dict(zip(("time", "before", "after"), edge))


def match_map(metrics):
    result = {(p["reference_time"], p["before"], p["after"]):
              (p["prediction_time"], p["before"], p["after"]) for p in metrics["change_pairs"]}
    if len(result) != len(metrics["change_pairs"]):
        raise ValueError("Repeated matched reference identity")
    return result


def score_change(reference, original, edited):
    """Independently intersect every interval boundary to attribute duration."""
    def label_at(intervals, time):
        return next((c for a, b, c in intervals if a <= time < b), None)

    edges = sorted({t for sequence in (reference, original, edited) for a, b, _ in sequence for t in (a, b)})
    atoms, original_correct, edited_correct, scored = [], 0.0, 0.0, 0.0
    for start, end in zip(edges[:-1], edges[1:]):
        midpoint = (start + end) / 2
        target = label_at(reference, midpoint)
        if target not in LABELS[:24]:
            continue
        a, b = label_at(original, midpoint), label_at(edited, midpoint)
        seconds = end - start
        scored += seconds
        original_correct += seconds * (a == target)
        edited_correct += seconds * (b == target)
        if a != b:
            kind = "corrected" if b == target else "introduced" if a == target else "wrong_label_changed"
            atoms.append({"start": start, "end": end, "seconds": seconds, "reference": target,
                          "joint_label": a, "relative_label": b, "kind": kind})
    return {"scoreable_seconds": scored, "joint_correct_seconds": original_correct,
            "relative_correct_seconds": edited_correct,
            "delta_correct_seconds": edited_correct - original_correct,
            "delta_duration_accuracy": (edited_correct - original_correct) / scored,
            **{kind + "_seconds": sum(r["seconds"] for r in atoms if r["kind"] == kind)
               for kind in ("corrected", "introduced", "wrong_label_changed")}, "changed_atoms": atoms}


def match_changes(original, edited, original_edges, edited_edges):
    a, b = match_map(original), match_map(edited)
    rows = []
    for reference in sorted(a.keys() | b.keys()):
        old, new = a.get(reference), b.get(reference)
        status = ("gained_reference_match" if old is None else "lost_reference_match" if new is None
                  else "same_reference_same_transition" if old == new else "same_reference_retimed_transition")
        rows.append({"status": status, "reference": edge_record(reference),
                     "joint_transition": edge_record(old) if old else None,
                     "relative_transition": edge_record(new) if new else None,
                     "joint_matched_transition_still_present": old in edited_edges if old else None,
                     "relative_matched_transition_existed_in_joint": new in original_edges if new else None,
                     "joint_signed_error_seconds": old[0] - reference[0] if old else None,
                     "relative_signed_error_seconds": new[0] - reference[0] if new else None})
    counts = Counter(r["status"] for r in rows)
    return {"counts": {name: counts[name] for name in (
                "gained_reference_match", "lost_reference_match", "same_reference_same_transition",
                "same_reference_retimed_transition")},
            "joint_matched_exact_edges_removed": sum(edge not in edited_edges for edge in a.values()),
            "relative_matched_exact_edges_added": sum(edge not in original_edges for edge in b.values()),
            "rows": rows}


def event_context(evidence, duration):
    times, neural, projection = (evidence[k] for k in ("times", "neural", "projection"))
    joint, relative = evidence["path_joint_model"], evidence["path_relative"]
    result = []
    for i, timestamp in enumerate(times):
        row = {"event_index": i, "time": float(timestamp),
               "cell_end": float(times[i + 1]) if i + 1 < len(times) else duration,
               "joint_label": LABELS[joint[i]], "relative_label": LABELS[relative[i]],
               "label_changed": bool(joint[i] != relative[i]),
               "neural_scores": dict(zip(LABELS[:24], neural[i].tolist())),
               "projection_scores": dict(zip(LABELS[:24], projection[i].tolist()))}
        for name, path in (("joint", joint), ("relative", relative)):
            if i and path[i - 1] != path[i]:
                a, b = path[i - 1], path[i]
                contrast = float((projection[i, b] - projection[i, a])
                                 - (projection[i - 1, b] - projection[i - 1, a]))
                row[name + "_changing_edge"] = {"before": LABELS[a], "after": LABELS[b],
                                                "local_contrast": contrast, "allowed": contrast > 1e-12}
            else:
                row[name + "_changing_edge"] = None
        result.append(row)
    return result


def run(directory, output):
    if output.exists():
        raise FileExistsError(output)
    from controlled_execute import check
    protocol = check()
    stored = json.loads((directory / "per_clip.json").read_text())
    metrics = {(r["id"], r["method"]): r for r in stored}
    if len(metrics) != 3 * len(protocol["clips"]):
        raise ValueError("Incomplete or repeated metric rows")
    observed_path = directory / "observables.json"
    observed = json.loads(observed_path.read_text())
    rejected_correct = [r for r in observed if r["transition_category"] == "true_matched"
                        and not r["local_projection_positive"]]
    inputs = {str(p.relative_to(ROOT)): digest(p) for p in (directory / "per_clip.json", observed_path,
              HERE / "controlled_protocol.json", directory.parent / "execution_freeze.json")}
    totals = Counter()
    changed, all_match_rows, low_support_cases = [], [], []
    total_joint_correct, total_relative_correct, total_scored = 0.0, 0.0, 0.0
    for clip in protocol["clips"]:
        identifier = clip["id"]
        folder = directory / "predictions" / identifier
        paths = {name: folder / name for name in ("evidence.npz", "reference.csv", "joint_model.csv", "relative.csv")}
        inputs.update({str(p.relative_to(ROOT)): digest(p) for p in paths.values()})
        with np.load(paths["evidence.npz"], allow_pickle=False) as arrays:
            evidence = {k: arrays[k].copy() for k in arrays.files}
        reference = read_intervals(paths["reference.csv"])
        if reference != [tuple(r) for r in clip["reference_intervals"]]:
            raise ValueError("Reference differs from the controlled protocol")
        predictions = {method: read_intervals(paths[method + ".csv"]) for method in ("joint_model", "relative")}
        a, b = (metrics[identifier, method] for method in ("joint_model", "relative"))
        for method, metric in (("joint_model", a), ("relative", b)):
            reconstructed = path_intervals(evidence["times"], evidence["path_" + method], clip["duration_seconds"])
            if reconstructed != predictions[method]:
                raise ValueError("Event path differs from saved intervals")
            scored = evaluate_intervals(reference, predictions[method], clip["duration_seconds"])
            for key, value in scored.items():
                if value != metric[key]:
                    raise ValueError(f"Saved metric differs: {identifier}/{method}/{key}")
        original, edited = (transitions(predictions[method]) for method in ("joint_model", "relative"))
        chord = _chord_reference(reference, clip["duration_seconds"])
        stable = [(start + .1, end - .1) for start, end, _ in chord if end - start > .2]
        old_stable = {edge for edge in original if _inside(edge[0], stable)}
        new_stable = {edge for edge in edited if _inside(edge[0], stable)}
        if sorted(t for t, *_ in old_stable) != a["stable_switch_times"] or sorted(t for t, *_ in new_stable) != b["stable_switch_times"]:
            raise ValueError("Stable switch reconstruction differs")
        matching = match_changes(a, b, original, edited)
        all_match_rows.extend({"id": identifier, **r} for r in matching["rows"])
        delta = score_change(reference, predictions["joint_model"], predictions["relative"])
        for key, expected in (("joint_correct_seconds", a["correct_seconds"]),
                              ("relative_correct_seconds", b["correct_seconds"]),
                              ("scoreable_seconds", a["scoreable_seconds"])):
            if abs(delta[key] - expected) > 1e-10:
                raise ValueError("Independent duration intersection differs")
        total_joint_correct += delta["joint_correct_seconds"]
        total_relative_correct += delta["relative_correct_seconds"]
        total_scored += delta["scoreable_seconds"]
        totals.update(matching["counts"])
        totals.update({"clips_checked": 1, "joint_stable_switches": len(old_stable),
                       "relative_stable_switches": len(new_stable),
                       "stable_switches_removed": len(old_stable - new_stable),
                       "stable_switches_added": len(new_stable - old_stable),
                       "exact_transitions_removed": len(original - edited),
                       "exact_transitions_added": len(edited - original),
                       "joint_matched_exact_edges_removed": matching["joint_matched_exact_edges_removed"],
                       "relative_matched_exact_edges_added": matching["relative_matched_exact_edges_added"]})
        indices = np.flatnonzero(evidence["path_joint_model"] != evidence["path_relative"])
        if len(indices):
            context = event_context(evidence, clip["duration_seconds"])
            joint = evidence["path_joint_model"]
            relative = evidence["path_relative"]
            row = {"id": identifier, "pair_id": clip["pair_id"], "pattern": clip["pattern"],
                   "middle_seconds": clip["middle_seconds"], "reattack": clip["reattack"],
                   "changed_event_indices": indices.tolist(),
                   "joint_intervals": predictions["joint_model"], "relative_intervals": predictions["relative"],
                   "removed_transitions": [edge_record(e) for e in sorted(original - edited)],
                   "added_transitions": [edge_record(e) for e in sorted(edited - original)],
                   "common_transitions": [edge_record(e) for e in sorted(original & edited)],
                   "stable_removed": [edge_record(e) for e in sorted(old_stable - new_stable)],
                   "stable_added": [edge_record(e) for e in sorted(new_stable - old_stable)],
                   "stable_common": [edge_record(e) for e in sorted(new_stable & old_stable)],
                   "matching": matching, "accuracy": delta,
                   "joint_duration_accuracy": a["duration_accuracy"], "relative_duration_accuracy": b["duration_accuracy"],
                   "joint_change_matches": a["change_matches"], "relative_change_matches": b["change_matches"],
                   "joint_event_score_sum": float(evidence["neural"][np.arange(len(joint)), joint].sum(dtype=np.float64)),
                   "relative_event_score_sum": float(evidence["neural"][np.arange(len(relative)), relative].sum(dtype=np.float64)),
                   "events": context}
            changed.append(row)
        for observed_row in (r for r in rejected_correct if r["id"] == identifier):
            original_edge = (observed_row["start"], observed_row["before"], observed_row["after"])
            source_match = next(r for r in matching["rows"] if r["joint_transition"] == edge_record(original_edge))
            low_support_cases.append({"id": identifier, "local_projection_contrast": observed_row["local_projection_contrast"],
                                      "original_edge": edge_record(original_edge), "match_accounting": source_match,
                                      "raw_edge_still_present": original_edge in edited})
    totals["changed_clips"] = len(changed)
    totals["unchanged_clips"] = totals["clips_checked"] - len(changed)
    totals["changed_event_labels"] = sum(len(r["changed_event_indices"]) for r in changed)
    totals["joint_change_matches"] = totals["same_reference_same_transition"] + totals["same_reference_retimed_transition"] + totals["lost_reference_match"]
    totals["relative_change_matches"] = totals["same_reference_same_transition"] + totals["same_reference_retimed_transition"] + totals["gained_reference_match"]
    document = {"scope": "Post-evaluation path attribution only; no new inference, parameters or edited predictions.",
                "transition_identity": "Exact detected event time and ordered before/after labels; the two paths use the same saved event times.",
                "matching_policy": "Revalidated the inherited one-to-one, ordered-label, maximum-cardinality/minimum-total-error matching at 100 ms. Reference identities and prediction-edge identities are accounted separately.",
                "input_sha256": inputs, "source_sha256": {str(Path(__file__).relative_to(ROOT)): digest(__file__)},
                "summary": {**dict(totals), "scoreable_seconds": total_scored,
                            "joint_correct_seconds": total_joint_correct, "relative_correct_seconds": total_relative_correct,
                            "delta_correct_seconds": total_relative_correct - total_joint_correct,
                            "joint_duration_accuracy": total_joint_correct / total_scored,
                            "relative_duration_accuracy": total_relative_correct / total_scored,
                            "delta_duration_accuracy": (total_relative_correct - total_joint_correct) / total_scored,
                            "corrected_seconds": sum(r["accuracy"]["corrected_seconds"] for r in changed),
                            "introduced_seconds": sum(r["accuracy"]["introduced_seconds"] for r in changed)},
                "changed_clips": changed, "all_reference_match_comparisons": all_match_rows,
                "correct_joint_changes_with_nonpositive_local_support": low_support_cases,
                "interpretation": "A higher total matched-change count does not imply that the original matched transition triples were retained or that stable false switches were reduced. Construction timing and source-pair dependence remain unchanged."}
    check()
    for path, expected in inputs.items():
        if digest(ROOT / path) != expected:
            raise ValueError(f"Input changed during audit: {path}")
    save_json(output, document)
    print(json.dumps(document["summary"], indent=2))
    return document


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "results/whole_change/controlled/evaluation")
    parser.add_argument("--output", type=Path, default=ROOT / "results/whole_change/controlled/path_audit.json")
    args = parser.parse_args()
    run(args.input, args.output)
