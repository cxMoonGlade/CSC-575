from itertools import pairwise

import numpy as np
from scipy.spatial.distance import cosine
from scipy.stats import rankdata


def _mean_chroma(edges, chroma, start, end):
    first = np.searchsorted(edges, start, side="right") - 1
    stop = np.searchsorted(edges, end)
    # Weight each frame by its overlap with the strum.
    bounds = np.clip(edges[first:stop + 1], start, end)
    return np.average(chroma[first:stop], axis=0, weights=np.diff(bounds))


def change_ranks(edges, chroma, starts):
    spans = pairwise(np.append(starts, edges[-1]))
    means = [_mean_chroma(edges, chroma, start, end) for start, end in spans]
    # Skip silence when ranking changes.
    distances = [
        cosine(a, b) if a.any() and b.any() else np.nan
        for a, b in pairwise(means)
    ]
    ranks = rankdata(distances, nan_policy="omit")
    count = np.isfinite(distances).sum()
    return (ranks - 0.5) / max(1, count)


def predict(neural, rank, theta, center):
    alpha, beta, gamma = theta
    scores = alpha * np.asarray(neural, float)
    ranks = np.asarray(rank, float)
    if ranks.shape != (max(0, len(scores) - 1),):
        raise ValueError("Expected one rank per adjacent pair of strums")
    if not len(scores):
        return np.empty(0, dtype=int)

    # Missing rank means no adjustment.
    change_scores = beta + gamma * np.nan_to_num(ranks - center, nan=0.0)
    is_switch = ~np.eye(scores.shape[1], dtype=bool)
    back = np.empty_like(scores, dtype=int)
    for i, change in enumerate(change_scores, 1):
        # Rows = current chord, columns = previous chord.
        candidates = scores[i - 1] + is_switch * change
        back[i] = candidates.argmax(axis=1)
        scores[i] += candidates.max(axis=1)
        scores[i] -= scores[i].max()
    return backtrack(back, scores[-1].argmax())


def backtrack(back, last):
    path = np.empty(len(back), dtype=int)
    path[-1] = last
    for i in range(len(back) - 1, 0, -1):
        path[i - 1] = back[i, path[i]]
    return path
