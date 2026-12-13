"""Use projection changes to constrain a path through learned chord scores."""
from __future__ import annotations

import numpy as np

from .model import LABELS, chord_templates
from .strum_study import merge_intervals

EPS = 1e-12
MODES = ("relative", "absolute", "neural", "rolled", "unrestricted")


def projection_cells(features, onsets):
    """Average normalized frame chroma within each detected onset interval."""
    times = np.asarray(features["times"], dtype=float)
    chroma = np.asarray(features["chroma"], dtype=float)
    duration = float(features["duration"])
    starts = np.asarray(onsets, dtype=float)
    if (times.ndim != 1 or len(times) < 1 or chroma.shape != (12, len(times))
            or starts.ndim != 1 or not np.isfinite(duration) or duration <= 0):
        raise ValueError("Invalid feature or onset dimensions")
    if (not all(np.isfinite(x).all() for x in (times, chroma, starts))
            or np.any(np.diff(times) <= 0) or np.any(chroma < 0)
            or np.any(np.diff(starts) <= 0) or np.any(starts < 0)
            or np.any(starts >= duration)):
        raise ValueError("Features must be finite; onsets must strictly increase inside the audio")
    edges = np.r_[0.0, (times[:-1] + times[1:]) / 2, duration]
    if np.any(np.diff(edges) <= 0):
        raise ValueError("Frame cells must have positive duration")
    if not len(starts):
        return np.empty((0, 24))
    ends = np.r_[starts[1:], duration]
    cumulative = np.c_[np.zeros(12), np.cumsum(chroma * np.diff(edges), axis=1)]
    integrated = np.array([np.interp(ends, edges, row) - np.interp(starts, edges, row)
                           for row in cumulative])
    means = integrated / (ends - starts)
    return (chord_templates() @ means).T


def transition_mask(previous, current, *, delta=None, absolute=False):
    """Return allowed previous-state by next-state transitions."""
    if absolute:
        before = previous[:, None] - previous[None, :]
        after = current[None, :] - current[:, None]
        allowed = (before >= -EPS) & (after > EPS)
    else:
        change = current - previous if delta is None else delta
        allowed = change[None, :] - change[:, None] > EPS
    np.fill_diagonal(allowed, True)
    return allowed


def constrained_path(neural_scores, projection_scores, mode="relative"):
    """Maximize the sum of event scores over paths with allowed transitions.

    Scores are not treated as probabilities. Each detected event has equal
    weight. Ties prefer staying, then the lowest predecessor index; the final
    state uses the lowest index. No switch penalty is added.
    """
    neural = np.asarray(neural_scores, dtype=float)
    projection = np.asarray(projection_scores, dtype=float)
    if (mode not in MODES or neural.ndim != 2 or neural.shape[1] < 1
            or projection.shape != neural.shape
            or not np.isfinite(neural).all() or not np.isfinite(projection).all()):
        raise ValueError("Expected matching finite event-by-chord score arrays and a known mode")
    events, states = neural.shape
    if not events:
        return np.empty(0, dtype=int)
    if mode == "unrestricted":
        return np.argmax(neural, axis=1)
    evidence = neural if mode == "neural" else projection
    changes = np.diff(evidence, axis=0)
    if mode == "rolled" and len(changes):
        changes = np.roll(changes, len(changes) // 2, axis=0)
    previous = neural[0].copy()
    back = np.zeros((events, states), dtype=int)
    indices = np.arange(states)
    for event in range(1, events):
        allowed = transition_mask(evidence[event - 1], evidence[event],
                                  delta=changes[event - 1], absolute=mode == "absolute")
        candidates = np.where(allowed, previous[:, None], -np.inf)
        predecessors = np.argmax(candidates, axis=0)
        best = candidates[predecessors, indices]
        predecessors = np.where(previous >= best, indices, predecessors)
        back[event] = predecessors
        previous = neural[event] + previous[predecessors]
    path = np.empty(events, dtype=int)
    path[-1] = np.argmax(previous)
    for event in range(events - 1, 0, -1):
        path[event - 1] = back[event, path[event]]
    return path


def path_intervals(onsets, path, duration):
    """Hold event labels until the next onset, retaining initial N."""
    starts = np.asarray(onsets, dtype=float)
    path = np.asarray(path)
    if (starts.ndim != 1 or path.shape != starts.shape or path.dtype.kind not in "iu"
            or not np.isfinite(duration) or duration <= 0 or not np.isfinite(starts).all()
            or np.any(np.diff(starts) <= 0) or np.any(starts < 0)
            or np.any(starts >= duration) or np.any(path < 0) or np.any(path >= 24)):
        raise ValueError("Invalid event times, chord indices or duration")
    if not len(starts):
        return [(0.0, float(duration), "N")]
    intervals = [(0.0, float(starts[0]), "N")] if starts[0] > 0 else []
    intervals.extend((float(a), float(b), LABELS[int(c)])
                     for a, b, c in zip(starts, np.r_[starts[1:], duration], path))
    return merge_intervals(intervals)
