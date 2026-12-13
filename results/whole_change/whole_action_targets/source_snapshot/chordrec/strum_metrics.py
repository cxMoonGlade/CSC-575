"""Interval scores, labelled changes and error overlap for guitar strumming."""

from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict

import numpy as np

from .evaluate import _match_boundaries, _normalize
from .regions import intersection, measure, merge, subtract

_EPS = 1e-9


def _validate(duration, tolerance=0.1, stable_margin=0.1):
    values = np.asarray([duration, tolerance, stable_margin], dtype=float)
    if not np.isfinite(values).all() or duration <= 0 or min(tolerance, stable_margin) < 0:
        raise ValueError("duration must be positive; tolerance and stable_margin must be nonnegative")


def _chord_reference(reference, duration):
    return [item for item in _normalize(reference, duration) if item[2] not in (None, "N")]


def _events(intervals):
    return [
        (left[1], left[2], right[2])
        for left, right in zip(intervals, intervals[1:])
        if abs(left[1] - right[0]) <= _EPS and left[2] != right[2]
    ]


def _inside(time, spans):
    return any(start + _EPS < time < end - _EPS for start, end in spans)


def _label_at(intervals, starts, time):
    index = bisect_right(starts, time) - 1
    if index >= 0 and time < intervals[index][1]:
        return intervals[index][2]
    return None


def _atoms(reference, *predictions):
    """Partition the reference at all prediction edges, including missing output."""
    sequences = (reference, *predictions)
    starts = [[item[0] for item in seq] for seq in sequences]
    edges = sorted({edge for seq in sequences for a, b, _ in seq for edge in (a, b)})
    for start, end in zip(edges, edges[1:]):
        if end <= start:
            continue
        midpoint = start + (end - start) / 2
        label = _label_at(reference, starts[0], midpoint)
        if label is not None:
            yield start, end, label, [
                _label_at(seq, times, midpoint)
                for seq, times in zip(predictions, starts[1:])
            ]


def _error_category(reference, prediction):
    if reference == prediction:
        return "correct"
    if prediction is None:
        return "missing_or_unsupported"
    if prediction == "N":
        return "chord_to_n"
    if reference.split(":")[0] == prediction.split(":")[0]:
        return "same_root_wrong_quality"
    return "other_root"


def _change_scores(reference_events, prediction_events, spans, tolerance, labelled):
    pairs, kept_reference, kept_prediction = [], [], []
    for start, end in spans:
        ref = [event for event in reference_events if start + _EPS < event[0] < end - _EPS]
        pred = [event for event in prediction_events if start + _EPS < event[0] < end - _EPS]
        kept_reference.extend(ref)
        kept_prediction.extend(pred)
        groups = sorted({event[1:] for event in ref}) if labelled else [None]
        for group in groups:
            ref_times = [event[0] for event in ref if group is None or event[1:] == group]
            pred_times = [event[0] for event in pred if group is None or event[1:] == group]
            for ref_time, pred_time in _match_boundaries(ref_times, pred_times, tolerance):
                pairs.append({
                    "reference_time": ref_time, "prediction_time": pred_time,
                    "before": group[0] if group else None,
                    "after": group[1] if group else None,
                })
    pairs.sort(key=lambda item: item["reference_time"])
    hits, nref, npred = len(pairs), len(kept_reference), len(kept_prediction)
    errors = [item["prediction_time"] - item["reference_time"] for item in pairs]
    precision = hits / npred if npred else 0.0
    recall = hits / nref if nref else 0.0
    return {
        "matches": hits,
        "reference_count": nref,
        "predicted_count": npred,
        "misses": nref - hits,
        "unmatched_predictions": npred - hits,
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "mae_seconds": float(np.mean(np.abs(errors))) if errors else None,
        "mean_signed_error_seconds": float(np.mean(errors)) if errors else None,
        "timing_errors_seconds": errors,
        "pairs": pairs,
    }


def _strum_regions(reference, atoms, repeated_times, halfwidth):
    spans = merge([(a, b) for a, b, _ in reference])
    boundaries = [event[0] for event in _events(reference)]

    def windows(times):
        return merge([
            (max(a, time - halfwidth), min(b, time + halfwidth))
            for a, b in spans for time in times if a < time < b
        ])

    near_change = windows(boundaries)
    near_repeat = subtract(windows(repeated_times), near_change)
    regions = {
        "near_change": near_change,
        "near_repeated_strum": near_repeat,
        "remaining": subtract(spans, merge(near_change + near_repeat)),
    }
    result = {}
    for name, region in regions.items():
        totals = defaultdict(float)
        for start, end, label, predicted in atoms:
            seconds = measure(intersection([(start, end)], region))
            totals[_error_category(label, predicted[0])] += seconds
        total = measure(region)
        correct = totals["correct"]
        result[name] = {
            "scoreable_seconds": total,
            "correct_seconds": correct,
            "error_seconds": max(0.0, total - correct),
            "duration_accuracy": correct / total if total else None,
            "errors_by_category_seconds": dict(totals),
        }
    return result


def evaluate_intervals(
    reference, prediction, duration, tolerance=0.1, stable_margin=0.1,
    repeated_strum_times=None,
):
    """Evaluate timed labels on supported major/minor reference intervals.

    Reference N, unsupported labels and gaps are excluded. Predicted N,
    missing output and unsupported predictions count as errors. Repeated
    reference labels are merged before measuring changes or stable time.

    Labelled change matches require the same ordered before/after labels.
    Matching maximizes the number of pairs, then minimizes total absolute
    time error, separately inside each contiguous reference span and label
    pair. The boundary diagnostic ignores labels. Empty event denominators
    give zero precision/recall; counts distinguish those cases.

    Stable time trims stable_margin from both ends of every constant-label
    reference interval. Its switch rate counts all prediction changes inside
    the retained time, including transitions to/from N. When repeated strum
    times are supplied, disjoint error regions use 100-ms half-widths, giving
    true changes priority over overlapping repeated-strum neighbourhoods.
    """
    _validate(duration, tolerance, stable_margin)
    ref = _chord_reference(reference, duration)
    pred = _normalize(prediction, duration)
    spans = merge([(a, b) for a, b, _ in ref])
    atoms = list(_atoms(ref, pred))
    totals = dict.fromkeys((
        "correct", "other_root", "same_root_wrong_quality", "chord_to_n",
        "missing_or_unsupported",
    ), 0.0)
    for start, end, label, predicted in atoms:
        totals[_error_category(label, predicted[0])] += end - start
    scoreable = sum(b - a for a, b, _ in ref)
    correct = totals["correct"]
    root_correct = correct + totals["same_root_wrong_quality"]
    reference_events, predicted_events = _events(ref), _events(pred)
    stable = [(a + stable_margin, b - stable_margin) for a, b, _ in ref if b - a > 2 * stable_margin]
    stable_seconds = measure(stable)
    stable_events = [event for event in predicted_events if _inside(event[0], stable)]
    result = {
        "duration_seconds": float(duration),
        "tolerance_seconds": float(tolerance),
        "stable_margin_seconds": float(stable_margin),
        "scoreable_seconds": float(scoreable),
        "excluded_seconds": float(max(0.0, duration - scoreable)),
        "coverage": scoreable / duration,
        "correct_seconds": correct,
        "duration_accuracy": correct / scoreable if scoreable else None,
        "root_correct_seconds": root_correct,
        "root_error_seconds": max(0.0, scoreable - root_correct),
        "root_accuracy": root_correct / scoreable if scoreable else None,
        **{key + "_seconds": value for key, value in totals.items() if key != "correct"},
        "stable_seconds": stable_seconds,
        "stable_switches": len(stable_events),
        "stable_switches_per_minute": len(stable_events) * 60 / stable_seconds if stable_seconds else None,
        "stable_switch_times": [event[0] for event in stable_events],
    }
    for prefix, labelled in (("change", True), ("boundary", False)):
        scores = _change_scores(reference_events, predicted_events, spans, tolerance, labelled)
        result.update({prefix + "_" + key: value for key, value in scores.items()})
    if repeated_strum_times is not None:
        times = np.asarray(repeated_strum_times, dtype=float)
        if times.ndim != 1 or not np.isfinite(times).all() or np.any((times < 0) | (times > duration)):
            raise ValueError("Repeated strum times must be a finite vector within the recording")
        result["strum_region_halfwidth_seconds"] = 0.1
        result["strum_regions"] = _strum_regions(ref, atoms, times.tolist(), 0.1)
    return result


def pair_complementarity(reference, prediction_a, prediction_b, duration):
    """Measure label-error overlap on an identical supported reference mask.

    The reference-guided selection score chooses between the two supplied
    labels at every interval. It diagnoses potential label complementarity;
    it is neither an implemented recognizer nor a bound on segmentation or
    on combinations that can produce other labels.
    """
    _validate(duration)
    ref = _chord_reference(reference, duration)
    a, b = _normalize(prediction_a, duration), _normalize(prediction_b, duration)
    totals = dict.fromkeys(("both_correct", "only_a_correct", "only_b_correct", "both_wrong"), 0.0)
    disagreement = 0.0
    for start, end, label, (pred_a, pred_b) in _atoms(ref, a, b):
        a_correct, b_correct = pred_a == label, pred_b == label
        if a_correct and b_correct:
            category = "both_correct"
        elif a_correct:
            category = "only_a_correct"
        elif b_correct:
            category = "only_b_correct"
        else:
            category = "both_wrong"
        totals[category] += end - start
        if pred_a != pred_b:
            disagreement += end - start
    total = sum(totals.values())
    correct_a = totals["both_correct"] + totals["only_a_correct"]
    correct_b = totals["both_correct"] + totals["only_b_correct"]
    selectable = total - totals["both_wrong"]
    return {
        "scoreable_seconds": total,
        **{key + "_seconds": value for key, value in totals.items()},
        "disagreement_seconds": disagreement,
        "a_accuracy": correct_a / total if total else None,
        "b_accuracy": correct_b / total if total else None,
        "reference_selected_correct_seconds": selectable,
        "reference_selected_accuracy": selectable / total if total else None,
        "reference_selection_gain_over_best_seconds": selectable - max(correct_a, correct_b),
    }
