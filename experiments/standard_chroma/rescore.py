"""Fit a shared, duration-weighted softmax score for 24 chords at each strum."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax

FEATURES = ("network", "log_network", "root", "third", "fifth", "other_third",
            "previous", "next", "previous_similar", "next_similar")


def mean_chroma(edges, chroma, starts):
    """Integrate the piecewise constant frame values over each strum interval."""
    ends = np.r_[starts, edges[-1]]
    if len(edges) != len(chroma) + 1 or np.any(np.diff(ends) <= 0) or ends[0] < edges[0]:
        raise ValueError("Expected ordered strum times within the frame grid")
    areas = np.cumsum(chroma * np.diff(edges)[:, None], axis=0)
    integral = np.vstack([np.zeros(12), areas])
    values = np.column_stack([np.interp(ends, edges, col) for col in integral.T])
    return np.diff(values, axis=0) / np.diff(ends)[:, None]


def candidate_features(network, chroma, rank):
    """Return one feature vector per strum and candidate in major-then-minor order."""
    root = np.arange(24) % 12
    third = np.where(np.arange(24) < 12, 4, 3)
    previous = np.zeros_like(network)
    following = np.zeros_like(network)
    previous[1:] = network[:-1]
    following[:-1] = network[1:]
    similar = 1.0 - np.nan_to_num(rank, nan=0.5)
    left, right = np.zeros_like(network), np.zeros_like(network)
    left[1:] = previous[1:] * similar[:, None]
    right[:-1] = following[:-1] * similar[:, None]
    return np.stack([network, np.log(np.maximum(network, 1e-12)),
                     chroma[:, root], chroma[:, (root + third) % 12],
                     chroma[:, (root + 7) % 12], chroma[:, (root + 7 - third) % 12],
                     previous, following, left, right], axis=-1)


def objective(weights, x, seconds):
    """Sum cross-entropy over covered seconds and add unit L2 regularization."""
    log_p = log_softmax(x @ weights, axis=1)
    loss = -np.sum(seconds * log_p) + 0.5 * (weights @ weights)
    residual = np.exp(log_p) * seconds.sum(axis=1, keepdims=True) - seconds
    grad = np.einsum("nc,nck->k", residual, x) + weights
    return loss, grad


def design(data, key):
    with np.load(data / "stage3/observations" / (key + ".npz")) as obs:
        times, scores, ranks = obs["times"], obs["neural"], obs["rank"]
    with np.load(data / "stage1/population/features" / (key + ".npz")) as frames:
        chroma = mean_chroma(frames["edges"], frames["chroma"], times)
    return candidate_features(scores, chroma, ranks)


def fit_fold(task):
    data, records, fold = task
    train = [r for r in records if r["fold"] != fold]
    test = [r for r in records if r["fold"] == fold]
    groups = sorted({r["fit_group"] for r in train})
    if not train or not test or set(groups).intersection(r["fit_group"] for r in test):
        raise ValueError("Training and held-out source groups must be disjoint")
    features, targets = [], []
    for r in train:
        with np.load(data / "stage3/targets" / (r["id"] + ".npz")) as file:
            y = file["target_seconds"]
        x = design(data, r["id"])
        if x.shape[:2] != y.shape or not np.isfinite(y).all() or np.any(y < 0):
            raise ValueError(r["id"])
        np.testing.assert_allclose(y.sum(), r["event_support_seconds"], rtol=0, atol=1e-7)
        valid = y.sum(axis=1) > 0
        features.append(x[valid])
        targets.append(y[valid])
    x, seconds = np.concatenate(features), np.concatenate(targets)
    result = minimize(objective, np.zeros(len(FEATURES)), args=(x, seconds),
                      jac=True, method="L-BFGS-B", options=dict(ftol=1e-15, gtol=1e-7, maxiter=500))
    grad_inf = float(np.linalg.norm(result.jac, ord=np.inf))
    if not result.success or not np.isfinite(result.fun) or grad_inf / seconds.sum() > 1e-6:
        raise RuntimeError(f"Fold {fold} failed to converge, gradient {grad_inf}")
    return dict(fold=fold, features=FEATURES, weights=result.x.tolist(),
                training_groups=groups, heldout_records=[r["id"] for r in test],
                training_seconds=float(seconds.sum()), iterations=result.nit,
                loss=float(result.fun), gradient_inf=grad_inf, success=bool(result.success))


def fit_all(data, output):
    manifest = json.loads((data / "stage3/manifest.json").read_text())
    records = manifest["records"]
    if len({r["id"] for r in records}) != len(records) or {r["fold"] for r in records} != set(range(5)):
        raise ValueError("Expected unique recordings and the original five folds")
    output.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(5) as pool:
        for fit in pool.map(fit_fold, [(data, records, f) for f in range(5)]):
            path = output / f"fold_{fit['fold']}.json"
            path.write_text(json.dumps(fit, indent=2) + "\n")
            print(path.name, fit["iterations"], fit["gradient_inf"], np.round(fit["weights"], 3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    fit_all(args.data, args.output)
