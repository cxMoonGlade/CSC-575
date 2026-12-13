"""Audit saved excursion-study outputs without running any prediction method."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from chordrec.complement_decode import path_intervals
from chordrec.model import LABELS
from chordrec.run import read_intervals
from chordrec.strum_metrics import _chord_reference, evaluate_intervals

EPS = 1e-12
EXPOSED_COUNTS = {"original_development": 16, "original_confirmation_exposed": 16,
                  "onset_confirmation_exposed": 24, "confirmation": 24, "constructed_exposed": 704}
METHODS = ("joint_model", "projection_viterbi8", "relative", "anchored_excursion")
SUM_FIELDS = ("correct_seconds", "scoreable_seconds", "stable_seconds", "stable_switches",
              "change_matches", "change_reference_count", "change_predicted_count",
              "boundary_matches", "boundary_reference_count", "boundary_predicted_count")


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


class Inputs:
    """Record the exact files read and verify any supplied hash manifest."""

    def __init__(self):
        self.hashes = {}

    def track(self, path, expected=None):
        path = Path(path).resolve()
        key = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
        actual = digest(path)
        if expected is not None and actual != expected:
            raise ValueError(f"Hash differs: {key}")
        if key in self.hashes and self.hashes[key] != actual:
            raise ValueError(f"Input changed during audit: {key}")
        self.hashes[key] = actual
        return actual

    def document(self, path):
        self.track(path)
        return json.loads(Path(path).read_text())

    def intervals(self, path):
        self.track(path)
        return read_intervals(path)

    def arrays(self, path):
        self.track(path)
        with np.load(path, allow_pickle=False) as data:
            return {key: data[key].copy() for key in data.files}

    def manifest(self, mapping, base=ROOT):
        for path, expected in mapping.items():
            self.track(Path(base) / path, expected)


def equal(actual, expected, where="value", tolerance=1e-8):
    if isinstance(expected, dict):
        for key, value in expected.items():
            if key not in actual:
                raise AssertionError(f"Missing {where}/{key}")
            equal(actual[key], value, f"{where}/{key}", tolerance)
    elif isinstance(expected, (list, tuple)):
        if len(actual) != len(expected):
            raise AssertionError(f"Length differs: {where}")
        for index, (first, second) in enumerate(zip(actual, expected)):
            equal(first, second, f"{where}/{index}", tolerance)
    elif expected is None or isinstance(expected, (bool, str, int)):
        if actual != expected:
            raise AssertionError(f"Value differs: {where}: {actual!r} != {expected!r}")
    elif not np.isfinite(actual) or abs(actual - expected) > tolerance:
        raise AssertionError(f"Number differs: {where}: {actual!r} != {expected!r}")


def triples(intervals):
    return {(float(right[0]), left[2], right[2]) for left, right in zip(intervals, intervals[1:])
            if left[2] != right[2] and abs(left[1] - right[0]) <= 1e-9}


def match_trace(original, edited, prefix="change"):
    def indexed(metrics):
        rows = metrics[f"{prefix}_pairs"]
        output = {(r["reference_time"], r["before"], r["after"]): r for r in rows}
        if len(output) != len(rows):
            raise AssertionError("Repeated reference-match identity")
        return output

    old, new = indexed(original), indexed(edited)
    return {
        "previous_matches": [{**row, "reference_still_matched": identity in new,
                              "new_prediction_time": new[identity]["prediction_time"] if identity in new else None,
                              "same_prediction_retained": identity in new and new[identity]["prediction_time"] == row["prediction_time"]}
                             for identity, row in old.items()],
        "lost_reference_matches": [old[k] for k in sorted(old.keys() - new.keys())],
        "new_reference_matches": [new[k] for k in sorted(new.keys() - old.keys())],
    }


def verify_observables(arrays, evidence, duration):
    """Recompute saved run evidence; never call the candidate decoder."""
    times, neural, projection = [np.asarray(arrays[k], dtype=float) for k in ("times", "neural", "projection")]
    if (times.ndim != 1 or neural.shape != (len(times), 24) or projection.shape != neural.shape
            or not all(np.isfinite(v).all() for v in (times, neural, projection))
            or np.any(np.diff(times) <= 0) or np.any(times < 0) or np.any(times >= duration)):
        raise AssertionError("Malformed saved acoustic evidence")
    original = np.argmax(neural, axis=1)
    np.testing.assert_array_equal(original, arrays["path_joint_model"])
    equal(evidence, {"event_times": times.tolist(), "original_path": original.tolist(),
                     "duration": duration, "epsilon": EPS, "chord_labels": list(LABELS[:24])})
    ends = np.r_[times[1:], duration] if len(times) else np.array([])
    cuts = np.r_[0, np.flatnonzero(original[1:] != original[:-1]) + 1, len(times)] if len(times) else np.array([0])
    means, run_states = [], []
    if len(evidence["runs"]) != len(cuts) - 1:
        raise AssertionError("Saved run coverage differs")
    for index, (lo, hi) in enumerate(zip(cuts[:-1], cuts[1:])):
        lo, hi = int(lo), int(hi)
        weights = ends[lo:hi] - times[lo:hi]
        mean = np.average(projection[lo:hi], axis=0, weights=weights)
        state, top = int(original[lo]), int(np.argmax(mean))
        means.append(mean)
        run_states.append(state)
        equal(evidence["runs"][index], {
            "run_index": index, "event_start": lo, "event_end_exclusive": hi,
            "event_count": hi - lo, "start": float(times[lo]), "end": float(ends[hi - 1]),
            "duration_seconds": float(ends[hi - 1] - times[lo]), "state": state, "label": LABELS[state],
            "projection_mean": mean.tolist(), "projection_top1_state": top, "projection_top1_label": LABELS[top],
        }, tolerance=1e-12)
    aba_indices = [i for i in range(1, len(run_states) - 1) if run_states[i - 1] == run_states[i + 1]]
    if [r["run_index"] for r in evidence["aba_rows"]] != aba_indices:
        raise AssertionError("Missing, repeated or non-original ABA rows")
    selected = []
    for row in evidence["aba_rows"]:
        i = row["run_index"]
        a, b = run_states[i - 1:i + 1]
        lo, hi = int(cuts[i]), int(cuts[i + 1])
        margins = [float(means[j][b] - means[j][a]) for j in (i - 1, i, i + 1)]
        tops = [int(np.argmax(means[j])) for j in (i - 1, i + 1)]
        agreement = tops == [a, a]
        below = margins[1] < min(margins[0], margins[2]) - EPS
        decision = agreement and below
        equal(row, {"run_index": i, "left_run_index": i - 1, "right_run_index": i + 1,
                    "a_state": a, "b_state": b, "a": LABELS[a], "b": LABELS[b],
                    "event_start": lo, "event_end_exclusive": hi,
                    "start": float(times[lo]), "end": float(ends[hi - 1]),
                    "left_margin": margins[0], "middle_margin": margins[1], "right_margin": margins[2],
                    "left_projection_argmax": tops[0], "right_projection_argmax": tops[1],
                    "anchors_agree": agreement, "inner_below_both": below, "selected": decision}, tolerance=1e-12)
        if decision:
            selected.append(i)
    equal(evidence["selected_run_indices"], selected)
    if any(b == a + 1 for a, b in zip(selected, selected[1:])):
        raise AssertionError("Adjacent selected centres")
    return times, original


def classify_aba(row, original, chord):
    def matched(t, a, b):
        return any(abs(p["prediction_time"] - t) < 1e-8 and p["before"] == a and p["after"] == b
                   for p in original["change_pairs"])
    a, b, start, end = row["a"], row["b"], row["start"], row["end"]
    if matched(start, a, b) and matched(end, b, a):
        return "true_excursion"
    if any(label == a and x + .1 < start and end < y - .1 for x, y, label in chord):
        return "false_excursion"
    return "other_excursion"


def audit_record(identity, arrays, evidence, predictions, reference, duration, saved_metrics):
    times, original_path = verify_observables(arrays, evidence, duration)
    equal(predictions["joint_model"], path_intervals(times, original_path, duration), tolerance=0)
    metrics = {method: evaluate_intervals(reference, prediction, duration, tolerance=.1, stable_margin=.1)
               for method, prediction in predictions.items()}
    for method, saved in saved_metrics.items():
        equal(saved, metrics[method], f"{identity['id']}/{method}")
    before, after = metrics["joint_model"], metrics["anchored_excursion"]
    old_edges, new_edges = triples(predictions["joint_model"]), triples(predictions["anchored_excursion"])
    selected = [r for r in evidence["aba_rows"] if r["selected"]]
    removed = {(t, a, b) for r in selected for t, a, b in
               ((r["start"], r["a"], r["b"]), (r["end"], r["b"], r["a"]))}
    if not new_edges <= old_edges or old_edges - new_edges != removed or len(removed) != 2 * len(selected):
        raise AssertionError(f"Exact transition deletion failed: {identity['id']}")
    if not set(after["stable_switch_times"]) <= set(before["stable_switch_times"]):
        raise AssertionError("New stable-interior switch")
    if after["change_matches"] > before["change_matches"]:
        raise AssertionError("Maximum matching increased for a prediction-edge subset")
    if after["boundary_matches"] > before["boundary_matches"]:
        raise AssertionError("Timing-only maximum matching increased for an edge subset")
    combined = original_path.copy()
    for row in selected:
        combined[row["event_start"]:row["event_end_exclusive"]] = row["a_state"]
    equal(predictions["anchored_excursion"], path_intervals(times, combined, duration), tolerance=0)
    if "path_anchored_excursion" in arrays:
        np.testing.assert_array_equal(arrays["path_anchored_excursion"], combined)
    chord = _chord_reference(reference, duration)
    episodes = []
    for row in evidence["aba_rows"]:
        isolated_path = original_path.copy()
        isolated_path[row["event_start"]:row["event_end_exclusive"]] = row["a_state"]
        isolated = evaluate_intervals(reference, path_intervals(times, isolated_path, duration), duration)
        delta = isolated["correct_seconds"] - before["correct_seconds"]
        support = sum(max(0, min(row["end"], b) - max(row["start"], a)) for a, b, _ in chord)
        episodes.append({**identity, **row, "excursion_category": classify_aba(row, before, chord),
                         "scoreable_middle_seconds": support,
                         "isolated_correct_seconds_delta": delta,
                         "isolated_effect": "improves" if delta > 1e-9 else "harms" if delta < -1e-9 else "neutral",
                         "isolated_stable_switches_delta": isolated["stable_switches"] - before["stable_switches"],
                         "isolated_change_matches_delta": isolated["change_matches"] - before["change_matches"],
                         "isolated_match_trace": match_trace(before, isolated),
                         "isolated_boundary_matches_delta": isolated["boundary_matches"] - before["boundary_matches"],
                         "isolated_boundary_match_trace": match_trace(before, isolated, "boundary")})
    selected_sum = sum(r["isolated_correct_seconds_delta"] for r in episodes if r["selected"])
    delta = after["correct_seconds"] - before["correct_seconds"]
    equal(selected_sum, delta, "isolated/combined correct duration")
    stable_sum = sum(r["isolated_stable_switches_delta"] for r in episodes if r["selected"])
    equal(stable_sum, after["stable_switches"] - before["stable_switches"], "isolated/combined stable switches")
    trace = match_trace(before, after)
    boundary_trace = match_trace(before, after, "boundary")
    result = {**identity, "neural_events": len(times), "aba_rows": len(episodes), "selected_centres": len(selected),
              "new_edges_subset_old": True, "removed_equals_twice_selected": True,
              "removed_edges": [list(t) for t in sorted(removed)], "new_edges": [],
              "original_metrics": before, "edited_metrics": after,
              "correct_seconds_delta": delta, "stable_switches_delta": after["stable_switches"] - before["stable_switches"],
              "change_matches_delta": after["change_matches"] - before["change_matches"],
              "boundary_matches_delta": after["boundary_matches"] - before["boundary_matches"],
              "sum_selected_isolated_correct_seconds_delta": selected_sum,
              "sum_selected_isolated_change_matches_delta": sum(r["isolated_change_matches_delta"] for r in episodes if r["selected"]),
              "match_trace": trace,
              "reassigned_reference_matches": [r for r in trace["previous_matches"]
                                                if r["reference_still_matched"] and not r["same_prediction_retained"]],
              "all_original_reference_identities_preserved": not trace["lost_reference_matches"],
              "boundary_match_trace": boundary_trace,
              "reassigned_boundary_matches": [r for r in boundary_trace["previous_matches"]
                                                if r["reference_still_matched"] and not r["same_prediction_retained"]],
              "all_original_boundary_identities_preserved": not boundary_trace["lost_reference_matches"],
              "correct_duration_preserved": delta >= -1e-9,
              "selected_scoreable_middle_seconds": sum(r["scoreable_middle_seconds"] for r in episodes if r["selected"]),
              "method_match_traces": {method: match_trace(before, metric) for method, metric in metrics.items() if method != "joint_model"},
              "method_boundary_match_traces": {method: match_trace(before, metric, "boundary") for method, metric in metrics.items() if method != "joint_model"}}
    return result, episodes, metrics


def pooled(rows):
    output = {key: sum(r[key] for r in rows) for key in SUM_FIELDS}
    support, stable = output["scoreable_seconds"], output["stable_seconds"]
    hits, refs, preds = [output[k] for k in ("change_matches", "change_reference_count", "change_predicted_count")]
    output.update(audio_files=len(rows), duration_accuracy=output["correct_seconds"] / support if support else None,
                  stable_switches_per_minute=60 * output["stable_switches"] / stable if stable else None,
                  change_recall=hits / refs if refs else None, change_precision=hits / preds if preds else None,
                  change_f1=2 * hits / (refs + preds) if refs + preds else None)
    for key in ("change_mae_seconds", "change_mean_signed_error_seconds"):
        output[key] = sum(r[key] * r["change_matches"] for r in rows if r[key] is not None) / hits if hits else None
    hits, refs, preds = [output[k] for k in ("boundary_matches", "boundary_reference_count", "boundary_predicted_count")]
    output.update(boundary_recall=hits / refs if refs else None,
                  boundary_precision=hits / preds if preds else None,
                  boundary_f1=2 * hits / (refs + preds) if refs + preds else None)
    for key in ("boundary_mae_seconds", "boundary_mean_signed_error_seconds"):
        output[key] = sum(r[key] * r["boundary_matches"] for r in rows if r[key] is not None) / hits if hits else None
    return output


def summarize(records, episodes):
    old = pooled([r["original_metrics"] for r in records])
    new = pooled([r["edited_metrics"] for r in records])
    lost = sum(len(r["match_trace"]["lost_reference_matches"]) for r in records)
    boundary_lost = sum(len(r["boundary_match_trace"]["lost_reference_matches"]) for r in records)
    selected = [r for r in episodes if r["selected"]]
    accuracy = new["correct_seconds"] >= old["correct_seconds"] - 1e-9
    recall = new["change_matches"] >= old["change_matches"]
    lower = new["stable_switches"] < old["stable_switches"]
    zero = not old["scoreable_seconds"]
    return {"files": len(records), "original": old, "edited": new,
            "aba_rows": len(episodes), "selected_centres": len(selected),
            "selected_effect_counts": {k: sum(r["isolated_effect"] == k for r in selected) for k in ("improves", "harms", "neutral")},
            "aba_categories": {k: sum(r["excursion_category"] == k for r in episodes)
                               for k in ("true_excursion", "false_excursion", "other_excursion")},
            "selected_scoreable_middle_seconds": sum(r["scoreable_middle_seconds"] for r in selected),
            "lost_reference_match_identities": lost,
            "gained_reference_match_identities": sum(len(r["match_trace"]["new_reference_matches"]) for r in records),
            "reassigned_reference_matches": sum(len(r["reassigned_reference_matches"]) for r in records),
            "lost_timing_only_reference_identities": boundary_lost,
            "gained_timing_only_reference_identities": sum(len(r["boundary_match_trace"]["new_reference_matches"]) for r in records),
            "reassigned_timing_only_reference_matches": sum(len(r["reassigned_boundary_matches"]) for r in records),
            "files_losing_timing_only_reference_identities": [r["id"] for r in records if not r["all_original_boundary_identities_preserved"]],
            "every_file_timing_only_identity_preserved": boundary_lost == 0,
            "timing_only_boundary_count_preserved": new["boundary_matches"] >= old["boundary_matches"],
            "files_losing_correct_duration": [r["id"] for r in records if not r["correct_duration_preserved"]],
            "files_losing_reference_matches": [r["id"] for r in records if not r["all_original_reference_identities_preserved"]],
            "correct_duration_preserved": accuracy, "every_file_reference_identity_preserved": lost == 0,
            "every_file_correct_duration_preserved": all(r["correct_duration_preserved"] for r in records),
            "lower_stable_switch_count": lower if not zero else None,
            "labelled_change_recall_preserved": recall if not zero else None,
            "passes_joint_criterion": lower and accuracy and recall if not zero else None,
            "has_selected_edit": bool(selected), "has_selected_edit_on_scoreable_material": any(r["scoreable_middle_seconds"] > 0 for r in selected),
            "has_reference_defined_false_excursion": any(r["excursion_category"] == "false_excursion" for r in episodes),
            "zero_support_files": sum(r["original_metrics"]["scoreable_seconds"] == 0 for r in records)}


def group_summaries(records, episodes, keys):
    groups = defaultdict(list)
    for row in records:
        groups[tuple(row[k] for k in keys)].append(row)
    output = []
    for values, group in sorted(groups.items()):
        ids = {r["id"] for r in group}
        part = [r for r in episodes if r["id"] in ids and all(r[k] == v for k, v in zip(keys, values))]
        output.append({**dict(zip(keys, values)), **summarize(group, part)})
    return output


def audit_exposed(inputs, base):
    run = inputs.document(base / "run.json")
    freeze_path = HERE / "anchored_exposed_freeze.json"
    inputs.track(freeze_path, run["freeze_sha256"])
    frozen = inputs.document(freeze_path)
    inputs.manifest(frozen["sources"])
    records = frozen["records"]
    if len(records) != 784 or Counter(r["population"] for r in records) != EXPOSED_COUNTS:
        raise AssertionError("Exposed reconstruction does not cover all fixed populations")
    identities = {(r["population"], r["id"]) for r in records}
    if len(identities) != 784:
        raise AssertionError("Repeated exposed identity")
    real = [r for r in records if r["population"] != "constructed_exposed"]
    channels = defaultdict(list)
    for row in real:
        channels[row["recording"]].append((row["population"], row["channel"]))
    if len(channels) != 40 or any(len(set(s for s, _ in group)) != 1 or sorted(c for _, c in group) != ["line", "phone"]
                                   for group in channels.values()):
        raise AssertionError("The 40 paired performances are incomplete or duplicated")
    saved_rows = inputs.document(base / "per_recording.json")
    by_key = {(r["population"], r["id"]): r for r in saved_rows}
    if len(saved_rows) != 784 or set(by_key) != identities:
        raise AssertionError("Exposed result coverage differs from its freeze")
    expected_controls = inputs.document(HERE / "controlled_protocol.json")
    if {r["id"] for r in records if r["population"] == "constructed_exposed"} != {r["id"] for r in expected_controls["clips"]}:
        raise AssertionError("Constructed controls are incomplete")
    checked, episodes = [], []
    for record in records:
        identity = {k: record[k] for k in ("id", "population", "recording", "channel")}
        saved = by_key[record["population"], record["id"]]
        source, destination = ROOT / record["folder"], base / record["population"] / record["id"]
        arrays = inputs.arrays(source / "evidence.npz")
        evidence = inputs.document(destination / "evidence.json")
        predictions = {"joint_model": inputs.intervals(source / "joint_model.csv"),
                       "anchored_excursion": inputs.intervals(destination / "anchored_excursion.csv")}
        result, aba, _ = audit_record(identity, arrays, evidence, predictions, inputs.intervals(source / "reference.csv"),
                                     record["duration"], {"joint_model": saved["original"], "anchored_excursion": saved["edited"]})
        equal(record["original_metrics"], result["original_metrics"], f"inherited/{record['id']}")
        equal(saved, {"selected_excursions": result["selected_centres"], "removed_edges": result["removed_edges"],
                      "correct_seconds_delta": result["correct_seconds_delta"], "stable_switches_delta": result["stable_switches_delta"],
                      "change_matches_delta": result["change_matches_delta"],
                      "lost_reference_changes": [[p["reference_time"], p["before"], p["after"]]
                                                  for p in result["match_trace"]["lost_reference_matches"]]})
        checked.append(result)
        episodes.extend(aba)
    summaries = group_summaries(checked, episodes, ("population",))
    by_population = {r["population"]: r for r in summaries}
    real_ids = {r["id"] for r in real}
    klangio = summarize([r for r in checked if r["id"] in real_ids], [r for r in episodes if r["id"] in real_ids])
    klangio["performance_groups"] = 40
    by_population["all_40_real_exposed"] = klangio
    saved_summaries = inputs.document(base / "summary.json")
    if len(saved_summaries) != 6 or {r["population"] for r in saved_summaries} != set(by_population):
        raise AssertionError("Exposed summaries do not retain all four strata and the separate controls")
    for saved in saved_summaries:
        computed = by_population[saved["population"]]
        source_groups = (40 if saved["population"] == "all_40_real_exposed" else
                         len({r["recording"] for r in checked if r["population"] == saved["population"]}))
        preservation = computed["correct_duration_preserved"] and computed["every_file_reference_identity_preserved"]
        per_file = computed["every_file_correct_duration_preserved"] and computed["every_file_reference_identity_preserved"]
        primary = bool(computed["passes_joint_criterion"] and computed["every_file_reference_identity_preserved"])
        expected = {"files": computed["files"], "selected_excursions": computed["selected_centres"],
                    "lost_reference_changes": computed["lost_reference_match_identities"], "source_groups": source_groups,
                    "lower_stable_switch_count": computed["lower_stable_switch_count"],
                    "duration_accuracy_preserved": computed["correct_duration_preserved"],
                    "labelled_change_recall_preserved": computed["labelled_change_recall_preserved"],
                    "passes_joint_criterion": computed["passes_joint_criterion"],
                    "original_reference_identities_preserved": computed["every_file_reference_identity_preserved"],
                    "preservation_gate": preservation, "every_file_preservation_gate": per_file,
                    "controls_required_gate": per_file if saved["population"] == "constructed_exposed" else None,
                    "primary_development_gate": primary if saved["population"] == "all_40_real_exposed" else None}
        for name, part in (("original", computed["original"]), ("edited", computed["edited"])):
            expected.update({f"{name}_{k}": part[k] for k in ("correct_seconds", "scoreable_seconds", "stable_switches", "change_matches", "change_reference_count", "duration_accuracy")})
        equal(saved, expected)
    controls = by_population["constructed_exposed"]
    controls["source_pair_groups"] = len({r["recording"] for r in checked if r["population"] == "constructed_exposed"})
    equal(run["cached_decoder_seconds"], sum(r["decoder_seconds"] for r in saved_rows))
    return {"records": checked, "aba_effects": episodes, "stratum_summaries": summaries,
            "performance_summaries": group_summaries(checked, episodes, ("population", "recording")),
            "klangio_all40": klangio, "constructed_controls": controls,
            "costs": {"current_reconstruction": run,
                      "current_audio_to_output_cost": None,
                      "reason": "This stage reuses saved neural and projection evidence; only reconstruction and cached decoding were timed.",
                      "historical_controls": inputs.document(ROOT / "results/whole_change/controlled/evaluation/run.json")},
            "gates": {"primary_klangio_joint_and_every_match_identity": bool(klangio["passes_joint_criterion"] and klangio["every_file_reference_identity_preserved"]),
                      "every_control_preserves_duration_and_match_identity": controls["every_file_correct_duration_preserved"] and controls["every_file_reference_identity_preserved"]}}


def audit_idmt(inputs, base):
    evaluation = base / "evaluation"
    run = inputs.document(evaluation / "run.json")
    manifest = inputs.document(base / "manifest.json")
    frozen = inputs.document(base / "execution_freeze.json")
    inputs.track(base / "manifest.json", frozen["manifest_sha256"])
    inputs.track(base / "execution_freeze.json", run["execution_freeze_sha256"])
    inputs.manifest(frozen["sources"])
    inputs.manifest(frozen["inputs"])
    inputs.manifest(frozen["external_sources"], Path(frozen["external_root"]))
    inputs.track(frozen["checkpoint"], frozen["checkpoint_sha256"])
    for relative, expected in frozen["sources"].items():
        inputs.track(base / "source_snapshot" / relative, expected)
    records = manifest["records"]
    if len(records) != 128 or len({r["id"] for r in records}) != 128:
        raise AssertionError("IDMT file coverage differs")
    pieces = defaultdict(list)
    for record in records:
        if record["id"] != f"idmt_{record['tempo']}_{record['piece_id']}":
            raise AssertionError("IDMT identity differs")
        pieces[record["piece_id"]].append(record["tempo"])
    if len(pieces) != 64 or any(sorted(v) != ["fast", "slow"] for v in pieces.values()):
        raise AssertionError("Both tempi of all 64 pieces are required")
    if sum(r["zero_chord_support"] for r in records) != 13:
        raise AssertionError("Zero-support files were excluded")
    inputs.manifest(inputs.document(evaluation / "inputs.json"))
    for folder in (base / "external", evaluation):
        artifacts = inputs.document(folder / "artifacts.json")
        inputs.manifest(artifacts)
        if folder == evaluation:
            inputs.track(folder / "artifacts.json", run["artifact_manifest_sha256"])
    raw_rows = inputs.document(evaluation / "per_record.json")
    saved_metrics = {(r["id"], r["method"]): r for r in raw_rows}
    expected_pairs = {(r["id"], method) for r in records for method in METHODS}
    if len(raw_rows) != 512 or set(saved_metrics) != expected_pairs:
        raise AssertionError("Missing IDMT method rows")
    saved_aba = inputs.document(evaluation / "aba_effects.json")
    saved_aba_by_key = {(r["id"], r["run_index"]): r for r in saved_aba}
    if len(saved_aba_by_key) != len(saved_aba):
        raise AssertionError("Repeated saved ABA row")
    stored_checks = inputs.document(evaluation / "checks.json")
    checks_by_id = {r["id"]: r for r in stored_checks}
    if len(stored_checks) != 128 or set(checks_by_id) != {r["id"] for r in records}:
        raise AssertionError("Missing per-file checks")
    checked, episodes, all_metrics = [], [], []
    for record in records:
        identity = {k: record[k] for k in ("id", "piece_id", "tempo", "genre")}
        identity["population"] = "idmt_exposed"
        folder = evaluation / "predictions" / record["id"]
        arrays = inputs.arrays(folder / "evidence.npz")
        evidence = inputs.document(folder / "observables_before_reference.json")
        reference = inputs.intervals(folder / "reference.csv")
        equal(reference, record["reference_intervals"], tolerance=0)
        predictions = {method: inputs.intervals(folder / f"{method}.csv") for method in METHODS}
        result, aba, metrics = audit_record(identity, arrays, evidence, predictions, reference, record["duration_seconds"],
                                            {method: saved_metrics[record["id"], method] for method in METHODS})
        equal(predictions["relative"], path_intervals(arrays["times"], arrays["path_relative"], record["duration_seconds"]), tolerance=0)
        equal(record["scoreable_seconds"], metrics["joint_model"]["scoreable_seconds"])
        for row in aba:
            equal(saved_aba_by_key[row["id"], row["run_index"]], {key: value for key, value in row.items()
                  if key not in ("population", "scoreable_middle_seconds", "isolated_boundary_matches_delta", "isolated_boundary_match_trace")})
        old, new = result["original_metrics"], result["edited_metrics"]
        equal(checks_by_id[record["id"]], {
            "new_edges_subset_old": True, "original_edges": len(triples(predictions["joint_model"])),
            "edited_edges": len(triples(predictions["anchored_excursion"])), "removed_edges": result["removed_edges"],
            "selected_centres": result["selected_centres"], "removed_equals_twice_selected": True,
            "combined_correct_seconds_delta": result["correct_seconds_delta"],
            "sum_selected_isolated_correct_seconds_delta": result["sum_selected_isolated_correct_seconds_delta"],
            "combined_stable_switches_delta": new["stable_switches"] - old["stable_switches"],
            "combined_change_matches_delta": new["change_matches"] - old["change_matches"],
            "match_trace": result["match_trace"], "method_match_traces": result["method_match_traces"],
            "neural_events": result["neural_events"], "aba_candidates": len(aba), "scoreable_seconds": old["scoreable_seconds"]})
        checked.append(result)
        episodes.extend(aba)
        all_metrics.extend({**identity, "method": method, **value} for method, value in metrics.items())
    if {(r["id"], r["run_index"]) for r in episodes} != set(saved_aba_by_key):
        raise AssertionError("Saved ABA coverage differs")
    if sum(r["original_metrics"]["scoreable_seconds"] == 0 for r in checked) != 13:
        raise AssertionError("Recomputed zero-support files differ")
    for saved in inputs.document(evaluation / "summary.json"):
        group = [r for r in all_metrics if r["method"] == saved["method"]]
        if saved["scope"] != "overall":
            key = {"tempo": "tempo", "genre": "genre", "piece": "piece_id"}[saved["scope"]]
            group = [r for r in group if r[key] == saved["group"]]
        # Frozen summaries store labelled metrics only; timing-only diagnostics
        # are audited from saved per-file metrics and remain separate below.
        equal(saved, {**{k: v for k, v in pooled(group).items() if not k.startswith("boundary_")}, "piece_groups": len({r["piece_id"] for r in group}),
                      "zero_support_files": sum(r["scoreable_seconds"] == 0 for r in group)})
    costs = inputs.document(evaluation / "costs.json")
    if len(costs) != 128 or {r["id"] for r in costs} != {r["id"] for r in records}:
        raise AssertionError("Missing cost records")
    stage_totals = defaultdict(float)
    for cost in costs:
        metadata = inputs.document(base / "external" / cost["id"] / "metadata.json")
        equal(cost["neural_stages"], {key: metadata[key] for key in cost["neural_stages"]})
        if set(cost["decoder_seconds"]) != set(METHODS):
            raise AssertionError("Decoder costs omit a method")
        for key, value in cost.items():
            if key.endswith("seconds") and isinstance(value, (float, int)):
                if not np.isfinite(value) or value < 0:
                    raise AssertionError("Invalid cost")
                stage_totals[key] += value
        equal(cost["projection_extract_total_seconds"], sum(cost[k] for k in
              ("projection_audio_read_seconds", "projection_resampling_seconds", "projection_feature_compute_seconds")))
    neural_run = inputs.document(base / "external/run.json")
    equal(run["neural_run"], neural_run)
    summary = summarize(checked, episodes)
    equal(run, {"records": 128, "method_rows": 512, "piece_groups": 64, "zero_support_records": 13,
                "aba_candidates": len(episodes), "selected_centres": summary["selected_centres"]})
    return {"records": checked, "aba_effects": episodes, "all_method_metrics": all_metrics,
            "summary": summary, "piece_summaries": group_summaries(checked, episodes, ("piece_id",)),
            "tempo_summaries": group_summaries(checked, episodes, ("tempo",)),
            "genre_summaries": group_summaries(checked, episodes, ("genre",)),
            "zero_support_ids": [r["id"] for r in checked if r["original_metrics"]["scoreable_seconds"] == 0],
            "costs": {"neural_run": neural_run, "evaluation_run": run, "per_file_stage_totals_nested": dict(stage_totals),
                      "decoder_seconds_by_method": {method: sum(r["decoder_seconds"][method] for r in costs) for method in METHODS},
                      "neural_stage_totals_nested": {key: sum(r["neural_stages"][key] for r in costs) for key in costs[0]["neural_stages"]},
                      "serial_stage_internal_wall_sum_seconds": neural_run["command_internal_wall_before_run_write_seconds"] + run["evaluation_command_internal_wall_before_run_write_seconds"],
                      "interpretation": "The serial stage sum excludes process startup, final run-file writes and gaps between commands. Component timers are nested and must not be added to their enclosing totals."},
            "gates": {"idmt_pooled_duration_and_every_file_match_identity": summary["correct_duration_preserved"] and summary["every_file_reference_identity_preserved"]}}


def write(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--population", choices=("exposed", "idmt", "both"), default="both")
    parser.add_argument("--exposed", type=Path, default=ROOT / "results/whole_change/anchored_exposed")
    parser.add_argument("--idmt", type=Path, default=ROOT / "results/whole_change/anchored_idmt")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new audit output directory")
    ready = []
    if args.population in ("exposed", "both"):
        ready.append(args.exposed / "run.json")
    if args.population in ("idmt", "both"):
        ready.append(args.idmt / "evaluation/run.json")
    if any(not path.exists() for path in ready):
        parser.error("Requested evaluations have not finished; no audit outputs written")
    started = time.perf_counter()
    inputs = Inputs()
    inputs.track(__file__)
    inputs.track(HERE / "anchored_excursion_protocol.md")
    results = {}
    if args.population in ("exposed", "both"):
        results["exposed"] = audit_exposed(inputs, args.exposed)
    if args.population in ("idmt", "both"):
        results["idmt"] = audit_idmt(inputs, args.idmt)
    args.output.mkdir(parents=True)
    for name, result in results.items():
        write(args.output / f"{name}.json", result)
    gates = {key: value for result in results.values() for key, value in result["gates"].items()}
    timing_preservation = {}
    if "exposed" in results:
        timing_preservation.update({
            "all40_timing_only_identities_preserved": results["exposed"]["klangio_all40"]["every_file_timing_only_identity_preserved"],
            "controls_every_clip_timing_only_identities_preserved": results["exposed"]["constructed_controls"]["every_file_timing_only_identity_preserved"]})
    if "idmt" in results:
        timing_preservation["idmt_every_file_timing_only_identities_preserved"] = results["idmt"]["summary"]["every_file_timing_only_identity_preserved"]
    write(args.output / "inputs.json", inputs.hashes)
    hashes = {str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path): digest(path)
              for path in sorted(args.output.iterdir()) if path.is_file()}
    write(args.output / "artifacts.json", hashes)
    summary = {"populations_audited": list(results), "verified_files": len(inputs.hashes), "gates": gates,
               "all_required_gates_available": set(results) == {"exposed", "idmt"},
               "all_required_gates_pass": all(gates.values()) if set(results) == {"exposed", "idmt"} else None,
               "frozen_gate_scope": "The original frozen gates preserve labelled changes; they are not changed by this later timing-only audit.",
               "timing_only_preservation": timing_preservation,
               "all_timing_only_identities_preserved": all(timing_preservation.values()) if set(results) == {"exposed", "idmt"} else None,
               "ready_for_fresh_confirmation": bool(all(gates.values()) and all(timing_preservation.values())) if set(results) == {"exposed", "idmt"} else None,
               "readiness_scope": "Passing frozen labelled gates alone does not meet the user's broader true-change preservation objective. Timing-only losses prevent progression to fresh confirmation; no new prediction is run.",
               "audit_wall_before_final_write_seconds": time.perf_counter() - started,
               "prediction_methods_run": False, "new_predictions_persisted": False,
               "scope": "Read-only verification of existing outputs. Isolated ABA effects are evaluator-only counterfactuals; no new selector or score search.",
               "artifact_manifest_sha256": digest(args.output / "artifacts.json")}
    write(args.output / "run.json", summary)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
