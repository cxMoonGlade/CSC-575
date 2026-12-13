"""Remove fixed ABA excursions using projection evidence on original runs."""
from __future__ import annotations

import numpy as np

from .model import LABELS

EPS = 1e-12
CHORD_LABELS = tuple(LABELS[:24])


def _real_array(value):
    if np.iscomplexobj(value):
        raise ValueError("Inputs must be real")
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError("Inputs must be numeric arrays") from error
    if not np.isfinite(array).all():
        raise ValueError("Inputs must be finite")
    return array


def anchored_excursion_path(times, neural_scores, projection_scores, duration):
    """Return an edited event path and evidence computed once on original runs.

    Both score arrays have shape (events, 24) in LABELS[:24] order. Projection
    scores are the existing projection_cells output. Run means weight each
    event cell by its duration; the final cell ends at duration.

    Only an original A-B-A run can be deleted. Both flanking projection means
    must have exact np.argmax A, and the middle B-minus-A margin must be below
    both flank margins by more than EPS. Argmax ties use the lowest index.
    All decisions use the original runs, including when two edits share an
    anchor. No recursive pass or confidence/duration cutoff is applied.

    The event path retains its first and last labels. Existing path_intervals
    supplies the initial N interval and the all-N output for empty events.
    This rule can delete correct changes; recall and accuracy are not assured.
    """
    starts = _real_array(times)
    neural = _real_array(neural_scores)
    projection = _real_array(projection_scores)
    total = _real_array(duration)
    if (starts.ndim != 1 or neural.ndim != 2 or neural.shape != (len(starts), 24)
            or projection.shape != neural.shape or total.ndim != 0 or total <= 0):
        raise ValueError("Expected event times, matching event-by-24 scores and positive scalar duration")
    total = float(total)
    if np.any(np.diff(starts) <= 0) or np.any(starts < 0) or np.any(starts >= total):
        raise ValueError("Event times must strictly increase within [0, duration)")
    original = np.argmax(neural, axis=1)
    path = original.copy()
    evidence = {"chord_labels": list(CHORD_LABELS), "duration": total,
                "event_times": starts.tolist(), "original_path": original.tolist(),
                "epsilon": EPS, "runs": [], "aba_rows": [], "selected_run_indices": []}
    if not len(starts):
        return path, evidence

    ends = np.r_[starts[1:], total]
    weights = ends - starts
    cuts = np.r_[0, np.flatnonzero(original[1:] != original[:-1]) + 1, len(starts)]
    means = []
    for index, (lo, hi) in enumerate(zip(cuts[:-1], cuts[1:])):
        lo, hi = int(lo), int(hi)
        with np.errstate(over="ignore", invalid="ignore"):
            mean = np.average(projection[lo:hi], axis=0, weights=weights[lo:hi])
        if not np.isfinite(mean).all():
            raise ValueError("Run projection means must remain finite")
        means.append(mean)
        state, top = int(original[lo]), int(np.argmax(mean))
        evidence["runs"].append({
            "run_index": index, "event_start": lo, "event_end_exclusive": hi,
            "event_count": hi - lo, "start": float(starts[lo]), "end": float(ends[hi - 1]),
            "duration_seconds": float(ends[hi - 1] - starts[lo]), "state": state,
            "label": CHORD_LABELS[state], "projection_mean": mean.tolist(),
            "projection_top1_state": top, "projection_top1_label": CHORD_LABELS[top],
        })

    runs = evidence["runs"]
    for index in range(1, len(runs) - 1):
        left, middle, right = runs[index - 1:index + 2]
        a, b = left["state"], middle["state"]
        if right["state"] != a:
            continue
        with np.errstate(over="ignore", invalid="ignore"):
            margins = np.asarray([means[i][b] - means[i][a] for i in (index - 1, index, index + 1)])
        if not np.isfinite(margins).all():
            raise ValueError("Run projection contrasts must remain finite")
        anchor_agreement = left["projection_top1_state"] == a and right["projection_top1_state"] == a
        below = bool(margins[1] < min(margins[0], margins[2]) - EPS)
        selected = bool(anchor_agreement and below)
        evidence["aba_rows"].append({
            "run_index": index, "left_run_index": index - 1, "right_run_index": index + 1,
            "a_state": a, "b_state": b, "a": CHORD_LABELS[a], "b": CHORD_LABELS[b],
            "event_start": middle["event_start"], "event_end_exclusive": middle["event_end_exclusive"],
            "start": middle["start"], "end": middle["end"],
            "left_margin": float(margins[0]), "middle_margin": float(margins[1]), "right_margin": float(margins[2]),
            "left_projection_argmax": left["projection_top1_state"], "right_projection_argmax": right["projection_top1_state"],
            "anchors_agree": anchor_agreement, "inner_below_both": below, "selected": selected,
        })
        if selected:
            evidence["selected_run_indices"].append(index)

    selected = evidence["selected_run_indices"]
    if any(right == left + 1 for left, right in zip(selected, selected[1:])):
        raise AssertionError("Exact anchor argmax and strict contrasts exclude adjacent candidates")
    for index in selected:
        middle = runs[index]
        path[middle["event_start"]:middle["event_end_exclusive"]] = runs[index - 1]["state"]
    return path, evidence
