"""Learn a chord sequence from neural scores and optional projection changes."""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from .structured_sequence_kernel import expected_features, partition

METHODS = ('E_sequence', 'E_P_sequence')
OPTIONS = dict(ftol=1e-12, gtol=1e-8, maxiter=1000)
EPS = 1e-9


def require(value, message):
    if not value:
        raise ValueError(message)


def projection_ranks(features, event_times):
    """Rank adjacent event changes using the recording's projected chroma."""
    times = np.asarray(features["times"], float)
    chroma = np.asarray(features["harmonic"], np.float64).T
    duration = float(features["duration"])
    starts = np.asarray(event_times, float)
    if (times.ndim != 1 or not len(times) or not np.isfinite(times).all()
            or not np.isfinite(duration) or duration <= 0 or times[0] < 0 or times[-1] > duration
            or np.any(np.diff(times) <= 0) or chroma.shape != (len(times), 12)
            or not np.isfinite(chroma).all() or np.any(chroma < 0)):
        raise ValueError("Invalid projection frames")
    if (starts.ndim != 1 or not np.isfinite(starts).all() or np.any(np.diff(starts) <= 0)
            or np.any(starts < 0) or np.any(starts >= duration)):
        raise ValueError("Expected increasing event times within the recording")

    edges = np.r_[0., (times[:-1] + times[1:]) / 2, duration]
    means = np.zeros((len(starts), 12), dtype=np.float64)
    for i, (start, end) in enumerate(zip(starts, np.r_[starts[1:], duration])):
        lo = np.searchsorted(edges, start, side="right") - 1
        hi = np.searchsorted(edges, end, side="left")
        weights = np.maximum(0, np.minimum(edges[lo + 1:hi + 1], end) - np.maximum(edges[lo:hi], start))
        average = weights @ chroma[lo:hi] / (end - start)
        norm = np.linalg.norm(average)
        if norm:
            means[i] = average / norm

    norms = np.linalg.norm(means, axis=1)
    distance = np.full(max(0, len(starts) - 1), np.nan)
    for i in range(len(distance)):
        if norms[i] and norms[i + 1]:
            cosine = np.dot(means[i], means[i + 1]) / (norms[i] * norms[i + 1])
            distance[i] = 1 - np.clip(cosine, -1, 1)
    valid = np.isfinite(distance)
    ranks = np.full(distance.shape, np.nan)
    if valid.any():
        _, inverse, counts = np.unique(distance[valid], return_inverse=True, return_counts=True)
        smaller = np.cumsum(counts) - counts
        ranks[valid] = (smaller[inverse] + counts[inverse] / 2) / int(valid.sum())
    return ranks


def blocks(support):
    """Return maximal adjacent positive-support cells; do not bridge empty cells."""
    mask = np.asarray(support) > 0
    edges = np.diff(np.r_[False, mask, False].astype(int))
    return list(zip(np.flatnonzero(edges == 1).tolist(), np.flatnonzero(edges == -1).tolist()))


def centered_rank(rank, mean):
    r = np.asarray(rank, float)
    return np.where(np.isfinite(r), r - mean, 0.)


def training_mean(items, group_counts):
    numerator = denominator = 0.
    finite_edges = missing_edges = 0
    for item in items:
        n = group_counts[item['group']]
        for lo, hi in item['blocks']:
            rank = item['rank'][lo:hi-1]
            finite = np.isfinite(rank)
            numerator += float(rank[finite].sum()) / n
            denominator += int(finite.sum()) / n
            finite_edges += int(finite.sum())
            missing_edges += int((~finite).sum())
    mean = numerator / denominator if denominator > 0 else .5
    residual = sum(float(centered_rank(item['rank'][lo:hi-1], mean).sum()) / group_counts[item['group']]
                   for item in items for lo, hi in item['blocks'])
    require(abs(residual) <= 1e-10, 'Training-centered transition feature')
    return dict(mean=mean, weighted_finite_edges=denominator, finite_edges=finite_edges,
                missing_edges=missing_edges, no_finite_edges=denominator == 0,
                weighted_centered_sum=residual)


def max_path(neural, x, theta):
    """All transitions are legal; exact ties choose the lowest predecessor index."""
    e = np.asarray(neural, float)
    x, theta = np.asarray(x, float), np.asarray(theta, float)
    require(e.ndim == 2 and e.shape[1] >= 2 and x.shape == (max(len(e)-1, 0),)
            and theta.shape == (3,) and all(np.isfinite(v).all() for v in (e, x, theta)), 'Path inputs')
    if not len(e):
        return np.empty(0, int)
    k = e.shape[1]
    score = theta[0] * e[0]
    back = np.zeros((len(e), k), int)
    for i in range(1, len(e)):
        transition = np.full((k, k), theta[1] + theta[2] * x[i-1])
        np.fill_diagonal(transition, 0.)
        candidates = score[:, None] + transition
        back[i] = np.argmax(candidates, axis=0)
        score = candidates[back[i], np.arange(k)] + theta[0] * e[i]
        score -= np.max(score)
    path = np.empty(len(e), int)
    path[-1] = np.argmax(score)
    for i in range(len(e)-1, 0, -1):
        path[i-1] = back[i, path[i]]
    return path


def make_training(items, group_counts, mean):
    output = []
    for item in items:
        for lo, hi in item['blocks']:
            e = item['neural'][lo:hi]
            x = centered_rank(item['rank'][lo:hi-1], mean)
            target = expected_features(e, x, item['q'][lo:hi])
            output.append((e, x, target, 1. / group_counts[item['group']]))
    return output


def objective(active_theta, training, method):
    require(method in METHODS, 'Fixed source comparison')
    theta = np.zeros(3)
    theta[:len(active_theta)] = active_theta
    loss, grad = .5 * float(theta @ theta), theta.copy()
    for e, x, target, weight in training:
        logz, moment = partition(e, x, theta)
        loss += weight * (logz - float(theta @ target))
        grad += weight * (moment - target)
    require(np.isfinite(loss) and np.isfinite(grad).all(), 'Finite training objective')
    return loss, grad[:len(active_theta)]


def fit_one(training, method):
    size = 2 if method == METHODS[0] else 3
    start = np.zeros(size)
    start[0] = 1.
    bounds = [(0., None), (None, None)] + ([(0., None)] if size == 3 else [])
    tick = time.perf_counter()
    result = minimize(objective, start, args=(training, method), jac=True,
                      method='L-BFGS-B', bounds=bounds, options=OPTIONS)
    value, gradient = objective(result.x, training, method)
    projected = result.x - gradient
    projected[0] = max(0., projected[0])
    if size == 3:
        projected[2] = max(0., projected[2])
    residual = float(np.max(np.abs(result.x - projected)))
    theta = np.zeros(3)
    theta[:size] = result.x
    accepted = bool(result.success and np.isfinite(theta).all() and theta[0] >= 0
                    and theta[2] >= 0 and residual <= 1e-6)
    return dict(method=method, theta=theta.tolist(), initial=start.tolist(), accepted=accepted,
                success=bool(result.success), status=int(result.status), message=str(result.message),
                iterations=int(result.nit), function_evaluations=int(result.nfev),
                objective=value, data_loss_sum_groups=value - .5 * float(theta @ theta),
                gradient_active=gradient.tolist(), projected_gradient_inf=residual,
                options=OPTIONS, internal_fit_seconds=time.perf_counter()-tick)


def predict(neural, rank, fit):
    """Decode all events using a fitted model and its training-fold center."""
    return max_path(neural, centered_rank(rank, fit['center']['mean']), fit['theta'])


def _observations(study, record):
    with np.load(study / 'observations' / (record['id'] + '.npz'), allow_pickle=False) as data:
        neural, rank = data['neural'], data['rank']
    require(neural.ndim == 2 and neural.shape[1] == 24 and np.isfinite(neural).all(),
            'Expected finite neural scores for 24 chords')
    require(rank.shape == (max(0, len(neural) - 1),) and
            np.all(np.isnan(rank) | ((rank >= 0) & (rank <= 1))), 'Expected an edge rank or NaN')
    return neural, rank


def _training_item(study, record):
    neural, rank = _observations(study, record)
    with np.load(study / 'targets' / (record['id'] + '.npz'), allow_pickle=False) as data:
        target = np.asarray(data['target_seconds'], float)
    require(target.shape == neural.shape and np.isfinite(target).all() and np.all(target >= 0),
            'Expected nonnegative reference seconds for each event and chord')
    support = target.sum(axis=1)
    q = np.divide(target, support[:, None], out=np.zeros_like(target), where=support[:, None] > 0)
    return dict(group=record['fit_group'], neural=neural, rank=rank, q=q, blocks=blocks(support))


def fit_fold(study, fold):
    """Return fits and held-out chord paths by method from prepared event arrays.

    Each manifest.json record gives id, fit_group and fold. observations/<id>.npz
    contains neural scores (events x 24) and one rank per adjacent event pair.
    Training records also need targets/<id>.npz with target_seconds (events x 24).
    """
    study = Path(study)
    records = json.loads((study / 'manifest.json').read_text())['records']
    require(len({r['id'] for r in records}) == len(records), 'Duplicate recording ID')
    train = [r for r in records if r['fold'] != fold]
    heldout = [r for r in records if r['fold'] == fold]
    require(train and heldout, 'Expected both training and held-out recordings')
    require({r['fit_group'] for r in train}.isdisjoint(r['fit_group'] for r in heldout),
            'Keep whole source groups in one fold')

    items = [_training_item(study, r) for r in train]
    counts = Counter()
    for item in items:
        counts[item['group']] += sum(hi - lo for lo, hi in item['blocks'])
    require(sum(counts.values()) > 0, "Training recordings have no supported chord labels")
    center = training_mean(items, counts)
    training = make_training(items, counts, center['mean'])
    fits = {}
    for method in METHODS:
        fit = fit_one(training, method)
        if not fit['accepted']:
            raise RuntimeError(f"{method} failed the numerical acceptance check in fold {fold}")
        fits[method] = dict(fit, fold=fold, center=center)
    paths = {method: {} for method in METHODS}
    for record in heldout:
        neural, rank = _observations(study, record)
        for method, fit in fits.items():
            paths[method][record['id']] = predict(neural, rank, fit)
    return fits, paths


def summarize(rows, groups):
    group_rows = []
    for g in groups:
        members = [r for r in rows if r['group'] == g['group']]
        n = sum(r['positive_cells'] for r in members if r['method'] == METHODS[0])
        loss = {m: sum(r['block_nll'] for r in members if r['method'] == m) / n if n else None for m in METHODS}
        group_rows.append(dict(group=g['group'], dataset=g['dataset'], fold=g['fold'], positive_cells=n,
                               loss=loss, delta=loss[METHODS[1]]-loss[METHODS[0]] if n else None))
    datasets = []
    for dataset in ('klangio', 'idmt'):
        defined = [g for g in group_rows if g['dataset'] == dataset and g['delta'] is not None]
        delta = float(np.mean([g['delta'] for g in defined])) if defined else None
        omissions = [dict(omitted=g['group'], delta=float(np.mean([o['delta'] for o in defined if o['group'] != g['group']])))
                     for g in defined] if len(defined) >= 2 else []
        passed = bool(len(defined) >= 2 and delta < -EPS and all(o['delta'] < -EPS for o in omissions))
        datasets.append(dict(dataset=dataset, valid_groups=len(defined),
                             loss={m: float(np.mean([g['loss'][m] for g in defined])) if defined else None for m in METHODS},
                             delta=delta, omissions=omissions, passes=passed))
    return dict(groups=group_rows, datasets=datasets, primary_passes=all(d['passes'] for d in datasets))
