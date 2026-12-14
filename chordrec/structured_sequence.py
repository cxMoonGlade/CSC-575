"""Use changes in projected chroma to score chord changes between strums."""

from itertools import pairwise

import numpy as np
from scipy.spatial.distance import cosine
from scipy.stats import rankdata


def projection_ranks(edges, chroma, starts):
    """Average chroma over each strum interval, then rank adjacent distances."""
    means = []
    for start, end in pairwise(np.r_[starts, edges[-1]]):
        first = np.searchsorted(edges, start, side="right") - 1
        stop = np.searchsorted(edges, end)
        overlap = np.diff(np.clip(edges[first:stop + 1], start, end))
        means.append(np.average(chroma[first:stop], axis=0, weights=overlap))

    distances = np.array([
        cosine(a, b) if a.any() and b.any() else np.nan
        for a, b in pairwise(means)
    ])
    ranks = rankdata(distances, nan_policy="omit")
    return (ranks - 0.5) / max(1, np.isfinite(distances).sum())


def predict(neural, rank, theta, center):
    """Weight chord scores, the base change score and the chroma change cue."""
    alpha, beta, gamma = theta
    scores = alpha * np.asarray(neural, float)
    cue = np.nan_to_num(np.asarray(rank, float) - center, nan=0.0)
    if cue.shape != (max(0, len(scores) - 1),):
        raise ValueError("Expected one rank per adjacent pair of strums")
    if not len(scores):
        return np.empty(0, dtype=int)

    # Each column considers every possible previous chord.
    changed = ~np.eye(scores.shape[1], dtype=bool)
    back = np.empty_like(scores, dtype=int)
    for i, change in enumerate(beta + gamma * cue, 1):
        candidates = scores[i - 1, :, None] + changed * change
        back[i] = candidates.argmax(axis=0)
        scores[i] += candidates.max(axis=0)
        scores[i] -= scores[i].max()
    return backtrack(back, scores[-1].argmax())


def backtrack(back, last):
    """Follow the Viterbi predecessors from the final chord to the first."""
    path = np.empty(len(back), dtype=int)
    path[-1] = last
    for i in range(len(back) - 1, 0, -1):
        path[i - 1] = back[i, path[i]]
    return path
