"""Learn chord and switch weights on the neural model's event grid."""
from collections import Counter

import numpy as np
from scipy.optimize import minimize
from scipy.stats import rankdata


def projection_ranks(features, event_times):
    """Rank adjacent cosine distances after pooling chroma by overlap duration."""
    times, chroma, _, duration = features
    chroma = chroma.T
    starts = np.asarray(event_times, float)
    if not np.all(np.diff(starts) > 0) or not np.all((0 <= starts) & (starts < duration)):
        raise ValueError("Expected increasing event times within the recording")
    edges = np.r_[0., (times[:-1] + times[1:]) / 2, duration]
    means = np.zeros((len(starts), 12))
    for i, start in enumerate(starts):
        end = starts[i + 1] if i + 1 < len(starts) else duration
        lo = np.searchsorted(edges, start, side="right") - 1
        hi = np.searchsorted(edges, end, side="left")
        weights = np.diff(np.clip(edges[lo:hi + 1], start, end))
        vector = weights @ chroma[lo:hi] / (end - start)
        norm = np.linalg.norm(vector)
        if norm:
            means[i] = vector / norm

    norms = np.linalg.norm(means, axis=1)
    distance = np.full(max(0, len(starts) - 1), np.nan)
    for i, scale in enumerate(norms[:-1] * norms[1:]):
        if scale:
            distance[i] = 1 - np.clip(means[i] @ means[i + 1] / scale, -1, 1)
    valid = np.isfinite(distance)
    if valid.any():
        distance[valid] = (rankdata(distance[valid]) - .5) / valid.sum()
    return distance


def predict(neural, rank, theta, center):
    """Decode all events. Exact ties select the lowest predecessor index."""
    scores = np.asarray(neural, float) * theta[0]
    x = np.nan_to_num(np.asarray(rank, float) - center, nan=0.)
    if x.shape != (max(0, len(scores) - 1),):
        raise ValueError("Expected one rank per adjacent pair of events")
    path = np.empty(len(scores), int)
    if not len(scores):
        return path
    changed = ~np.eye(scores.shape[1], dtype=bool)
    back = np.empty_like(scores, dtype=int)
    for i, feature in enumerate(x, 1):
        candidates = scores[i - 1, :, None] + changed * (theta[1] + theta[2] * feature)
        back[i] = candidates.argmax(axis=0)
        scores[i] += candidates.max(axis=0)
        scores[i] -= scores[i].max()
    path[-1] = scores[-1].argmax()
    for i in range(len(scores) - 1, 0, -1):
        path[i - 1] = back[i, path[i]]
    return path


def _others(state):
    """Log mass of all predecessors except the current chord, in linear time."""
    left = np.logaddexp.accumulate(np.r_[-np.inf, state[:-1]])
    right = np.logaddexp.accumulate(np.r_[-np.inf, state[:0:-1]])
    return np.logaddexp(left, right[::-1])


def _partition(neural, x, theta):
    """Compute log Z and the expected features by forward-backward recursion."""
    unary = theta[0] * neural
    switch = theta[1] + theta[2] * x
    forward = unary.copy()
    for i, bonus in enumerate(switch):
        forward[i + 1] += np.logaddexp(forward[i], _others(forward[i]) + bonus)
    log_z = np.logaddexp.reduce(forward[-1])
    backward = np.zeros(neural.shape[1])
    changes = np.empty(len(switch))
    identity = 0.
    for i in range(len(neural) - 1, -1, -1):
        identity += np.exp(forward[i] + backward - log_z) @ neural[i]
        if i:
            stay = unary[i] + backward
            change = _others(stay) + switch[i - 1]
            changes[i - 1] = np.exp(forward[i - 1] + change - log_z).sum()
            backward = np.logaddexp(stay, change)
    return log_z, np.array([identity, changes.sum(), changes @ x])


def fit(records, projection=True):
    """Fit training tuples (group, neural, rank, target_seconds). Return theta and center."""
    blocks, counts = [], Counter()
    for group, neural, rank, seconds in records:
        rank = np.asarray(rank, float)
        if seconds.shape != neural.shape or not np.isfinite(seconds).all() or (seconds < 0).any():
            raise ValueError("Expected nonnegative target durations aligned with the neural scores")
        if len(rank) != max(0, len(neural) - 1):
            raise ValueError("Expected one rank per adjacent pair of events")
        support = seconds.sum(axis=1)
        edges = np.flatnonzero(np.diff(np.r_[False, support > 0, False]))
        for lo, hi in edges.reshape(-1, 2):
            q = seconds[lo:hi] / support[lo:hi, None]
            blocks.append((group, np.asarray(neural[lo:hi], float), rank[lo:hi - 1], q))
            counts[group] += hi - lo
    if not blocks:
        raise ValueError("Training requires supported chord labels")
    total = sum(np.nansum(r) / counts[g] for g, _, r, _ in blocks)
    weight = sum(np.isfinite(r).sum() / counts[g] for g, _, r, _ in blocks)
    center = total / weight if weight else .5
    training = []
    for group, neural, rank, q in blocks:
        x = np.nan_to_num(rank - center, nan=0.)
        changes = 1 - (q[:-1] * q[1:]).sum(axis=1)
        target = np.array([(q * neural).sum(), changes.sum(), changes @ x])
        training.append((neural, x, target, counts[group]))

    def objective(theta):
        loss, grad = .5 * (theta @ theta), theta.copy()
        for neural, x, target, count in training:
            log_z, moment = _partition(neural, x, theta)
            loss += (log_z - theta @ target) / count
            grad += (moment - target) / count
        return loss, grad

    bounds = [(0., None), (None, None), (0., None if projection else 0.)]
    result = minimize(objective, [1., 0., 0.], jac=True, bounds=bounds, method="L-BFGS-B",
                      options=dict(ftol=1e-12, gtol=1e-8, maxiter=1000))
    projected = np.maximum(result.x - result.jac, [0., -np.inf, 0.])
    if not projection:
        projected[2] = 0.
    residual = np.max(np.abs(result.x - projected))
    if not result.success or not np.isfinite(residual) or residual > 1e-6:
        raise RuntimeError("Sequence fit failed the projected-gradient check")
    return result.x, center
