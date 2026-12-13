"""Duration-weighted errors and labelled transitions for controlled chords."""

from collections import defaultdict
from collections.abc import Mapping

import numpy as np

from .evaluate import _match_boundaries, prediction_intervals
from .model import LABELS, chord_templates


_CHORD_INDEX = {label: index for index, label in enumerate(LABELS[:-1])}
_N_INDEX = LABELS.index("N")
_TOTALS = (
    "scoreable_seconds", "correct_seconds", "other_root_seconds",
    "same_root_wrong_quality_seconds", "chord_to_n_seconds",
    "root_error_seconds", "margin_sum", "positive_margin_seconds",
    "negative_margin_seconds", "quality_tie_seconds", "top_tie_seconds",
    "reference_in_maximizers_seconds",
)


def _frame_grid(times, duration):
    duration = float(duration)
    times = np.asarray(times, dtype=float)
    if not np.isfinite(duration) or duration <= 0:
        raise ValueError("duration must be positive and finite")
    if times.ndim != 1 or not len(times) or not np.isfinite(times).all():
        raise ValueError("times must be a nonempty finite vector")
    if times[0] < 0 or times[-1] > duration or np.any(np.diff(times) <= 0):
        raise ValueError("Frame times must be strictly increasing within the recording")
    edges = np.r_[0.0, times[:-1] + np.diff(times) / 2.0, duration]
    return times, edges, duration


def _prediction_indices(prediction, frames):
    prediction = np.asarray(prediction)
    if prediction.shape != (frames,) or not np.issubdtype(prediction.dtype, np.integer):
        raise ValueError("Predictions must contain one integer label index per frame")
    if np.any(prediction < 0) or np.any(prediction >= len(LABELS)):
        raise ValueError("Prediction indices must refer to LABELS")
    return prediction


def _reference_intervals(reference, duration):
    result = []
    previous_end = 0.0
    for start, end, label in reference:
        start, end = float(start), float(end)
        if not np.isfinite([start, end]).all() or end <= start:
            raise ValueError("Reference intervals must have positive, finite durations")
        if start < previous_end or start < 0 or end > duration:
            raise ValueError("Reference intervals must be ordered, nonoverlapping and within the recording")
        if not isinstance(label, str) or label not in _CHORD_INDEX:
            raise ValueError("References must use canonical major/minor labels from LABELS")
        result.append((start, end, label))
        previous_end = end
    return result


def frame_statistics(
    times, chroma, predictions, reference, duration,
    interior_margin=8192 / (2 * 22050) + 0.03, tie_tolerance=1e-12,
) -> list[dict]:
    """Sum frame-cell overlaps by decoder, reference quality and region.

    Reference boundaries split midpoint cells exactly. The interior region
    removes ``interior_margin`` seconds from both ends of each reference
    interval. Annotation gaps contribute no duration. Absent groups have zero
    totals. Chroma columns are L2-normalized before scoring the 24 templates;
    columns with norm at most 1e-12 are zeroed, as in the decoder.

    ``margin_sum`` is the duration-weighted reference-minus-opposite-quality
    score. Ties use an absolute score tolerance. Membership in the maximizing
    set is reported separately and never changes a predicted-label error.
    N predictions count towards root error, but N has no acoustic template.
    """
    times, edges, duration = _frame_grid(times, duration)
    interior_margin, tie_tolerance = float(interior_margin), float(tie_tolerance)
    if not np.isfinite(interior_margin) or interior_margin < 0:
        raise ValueError("interior_margin must be nonnegative and finite")
    if not np.isfinite(tie_tolerance) or tie_tolerance < 0:
        raise ValueError("tie_tolerance must be nonnegative and finite")
    chroma = np.asarray(chroma, dtype=float)
    if chroma.shape != (12, len(times)) or not np.isfinite(chroma).all() or np.any(chroma < 0):
        raise ValueError("Chroma must be finite, nonnegative and shaped (12, frames)")
    if not isinstance(predictions, Mapping) or any(not isinstance(name, str) for name in predictions):
        raise ValueError("predictions must map decoder names to label-index vectors")
    predictions = {name: _prediction_indices(values, len(times)) for name, values in predictions.items()}
    reference = _reference_intervals(reference, duration)

    # Scaling first keeps normalization finite for large finite activations.
    scale = np.max(chroma, axis=0)
    scaled = np.divide(chroma, scale, out=np.zeros_like(chroma), where=scale > 0)
    norms = np.linalg.norm(scaled, axis=0)
    active = scale > 1e-12 / np.maximum(norms, 1.0)
    normalized = np.divide(scaled, norms, out=np.zeros_like(scaled), where=active)
    scores = chord_templates() @ normalized
    maximizers = np.max(scores, axis=0)[None, :] - scores <= tie_tolerance
    top_ties = np.sum(maximizers, axis=0) > 1
    rows = {
        (name, quality, region): {
            "decoder": name, "reference_quality": quality, "region": region,
            **dict.fromkeys(_TOTALS, 0.0),
        }
        for name in predictions
        for quality in ("maj", "min")
        for region in ("all", "interior")
    }
    for ref_start, ref_end, label in reference:
        ref_index = _CHORD_INDEX[label]
        quality = label.split(":")[1]
        opposite = (ref_index + 12) % 24
        for region, trim in (("all", 0.0), ("interior", interior_margin)):
            start, end = ref_start + trim, ref_end - trim
            if end <= start:
                continue
            first = max(0, int(np.searchsorted(edges, start, side="right")) - 1)
            stop = min(len(times), int(np.searchsorted(edges, end, side="left")))
            frame_slice = slice(first, stop)
            weights = np.maximum(
                0.0, np.minimum(edges[first + 1:stop + 1], end) - np.maximum(edges[first:stop], start),
            )
            margin = scores[ref_index, frame_slice] - scores[opposite, frame_slice]
            shared = {
                "scoreable_seconds": float(weights.sum()),
                "margin_sum": float(weights @ margin),
                "positive_margin_seconds": float(weights @ (margin > tie_tolerance)),
                "negative_margin_seconds": float(weights @ (margin < -tie_tolerance)),
                "quality_tie_seconds": float(weights @ (np.abs(margin) <= tie_tolerance)),
                "top_tie_seconds": float(weights @ top_ties[frame_slice]),
                "reference_in_maximizers_seconds": float(weights @ maximizers[ref_index, frame_slice]),
            }
            for name, prediction in predictions.items():
                predicted = prediction[frame_slice]
                no_chord = predicted == _N_INDEX
                same_root = (predicted % 12 == ref_index % 12) & ~no_chord
                other_root = float(weights @ (~same_root & ~no_chord))
                chord_to_n = float(weights @ no_chord)
                totals = {
                    **shared,
                    "correct_seconds": float(weights @ (predicted == ref_index)),
                    "other_root_seconds": other_root,
                    "same_root_wrong_quality_seconds": float(weights @ (same_root & (predicted != ref_index))),
                    "chord_to_n_seconds": chord_to_n,
                    "root_error_seconds": other_root + chord_to_n,
                }
                row = rows[name, quality, region]
                for key, value in totals.items():
                    row[key] += value
    return list(rows.values())


def _transitions(intervals):
    events = []
    for left, right in zip(intervals[:-1], intervals[1:]):
        if left[1] != right[0] or left[2] == right[2]:
            continue
        before, after = left[2], right[2]
        kind = "quality" if before.split(":")[0] == after.split(":")[0] else "root"
        events.append((left[1], kind, before, after))
    return events


def transition_statistics(times, prediction, reference, duration, tolerance=0.1) -> dict:
    """Count correctly labelled root and same-root quality changes.

    Matches require the same ordered before/after labels within ``tolerance``
    seconds. Matching is one-to-one within each contiguous annotated span.
    Transitions to or from predicted N are unmatched root switches. Annotation
    gaps and their edges contribute no switches or matches.
    """
    times, _, duration = _frame_grid(times, duration)
    prediction = _prediction_indices(prediction, len(times))
    reference = _reference_intervals(reference, duration)
    tolerance = float(tolerance)
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be nonnegative and finite")
    predicted_intervals = prediction_intervals(times, prediction, duration, LABELS)
    reference_events = _transitions(reference)
    predicted_events = _transitions(predicted_intervals)
    spans = []
    for start, end, _ in reference:
        if spans and spans[-1][1] == start:
            spans[-1] = (spans[-1][0], end)
        else:
            spans.append((start, end))
    result = {
        f"{kind}_{key}": 0
        for kind in ("root", "quality")
        for key in ("reference_changes", "predicted_changes", "change_matches", "change_misses", "false_switches")
    }
    for start, end in spans:
        ref_groups, pred_groups = defaultdict(list), defaultdict(list)
        for events, groups, source in (
            (reference_events, ref_groups, "reference"),
            (predicted_events, pred_groups, "predicted"),
        ):
            for time, kind, before, after in events:
                if start < time < end:
                    groups[kind, before, after].append(time)
                    result[f"{kind}_{source}_changes"] += 1
        for (kind, before, after), ref_times in ref_groups.items():
            pred_times = pred_groups[kind, before, after]
            result[f"{kind}_change_matches"] += len(_match_boundaries(ref_times, pred_times, tolerance))
    for kind in ("root", "quality"):
        matches = result[f"{kind}_change_matches"]
        result[f"{kind}_change_misses"] = result[f"{kind}_reference_changes"] - matches
        result[f"{kind}_false_switches"] = result[f"{kind}_predicted_changes"] - matches
    return result
