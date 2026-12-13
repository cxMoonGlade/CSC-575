"""Frozen-feature linear readout kernels; no audio or study orchestration."""
from __future__ import annotations

import time
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits

OPTIONS = {"ftol": 1e-12, "gtol": 1e-8, "maxiter": 1000}
ACCEPT_GRAD_INF = 1e-6


class NumericalFitError(RuntimeError):
    def __init__(self, report):
        self.report = report
        super().__init__(report["failure_kind"])


def _matrix(value, name):
    value = np.asarray(value, dtype=np.float64)
    if value.ndim != 2 or not np.isfinite(value).all():
        raise ValueError(f"Expected finite two-dimensional {name}")
    return value


def _keys(keys):
    result = [str(key) for key in keys]
    if not result or len(result) != len(set(result)):
        raise ValueError("Training group keys must be nonempty and unique")
    return sorted(result)


def group_statistics(x, cell_seconds, group_ids):
    """Return label-free, duration-weighted centred moments for each group."""
    x = _matrix(x, "features")
    seconds = np.asarray(cell_seconds, dtype=np.float64)
    groups = np.asarray(group_ids, dtype=str)
    if (x.shape[1] == 0 or seconds.shape != (len(x),) or groups.shape != seconds.shape
            or not np.isfinite(seconds).all() or np.any(seconds < 0)):
        raise ValueError("Invalid feature, duration or group dimensions")
    result = {}
    with threadpool_limits(limits=1):
        for key in sorted(set(groups.tolist())):
            take = groups == key
            total = float(seconds[take].sum())
            if total <= 0:
                raise ValueError(f"Unlabelled group duration is undefined: {key}")
            weights = seconds[take] / total
            values = x[take]
            mean = weights @ values
            centred = values - mean
            covariance = centred.T @ (weights[:, None] * centred)
            result[key] = {"T": total, "mean": mean,
                           "cov": (covariance + covariance.T) / 2,
                           "rows": int(take.sum())}
    return result


def subset_group_statistics(statistics, columns):
    """Select a fixed feature block from previously computed group moments."""
    columns = np.asarray(columns)
    if columns.ndim != 1 or not len(columns) or columns.dtype.kind not in "iu" or len(set(columns.tolist())) != len(columns):
        raise ValueError("Expected unique integer feature columns")
    return {str(key): {"T": value["T"], "rows": value["rows"],
            "mean": np.asarray(value["mean"])[columns].copy(),
            "cov": np.asarray(value["cov"])[np.ix_(columns, columns)].copy()}
            for key, value in statistics.items()}


def prepare_whitener(statistics, training_groups):
    """Pool only named training groups, each with equal total time weight."""
    keys = _keys(training_groups)
    # Deliberately do not iterate over statistics: held-out entries are untouched.
    selected = [statistics[key] for key in keys]
    d = len(np.asarray(selected[0]["mean"]))
    if d == 0:
        raise ValueError("A feature block must contain at least one column")
    for value in selected:
        if (not np.isfinite(value["T"]) or value["T"] <= 0
                or np.asarray(value["mean"]).shape != (d,)
                or np.asarray(value["cov"]).shape != (d, d)
                or not np.isfinite(value["mean"]).all() or not np.isfinite(value["cov"]).all()):
            raise ValueError("Invalid training-group moments")
    mean = sum(np.asarray(value["mean"], dtype=float) for value in selected) / len(selected)
    covariance = np.zeros((d, d))
    for value in selected:
        shift = np.asarray(value["mean"], dtype=float) - mean
        covariance += np.asarray(value["cov"], dtype=float) + np.outer(shift, shift)
    covariance /= len(selected)
    covariance = (covariance + covariance.T) / 2
    with threadpool_limits(limits=1):
        eigenvalues, vectors = np.linalg.eigh(covariance)
    tolerance = np.finfo(np.float64).eps * d * max(1.0, float(eigenvalues[-1]))
    if not np.isfinite(eigenvalues).all() or eigenvalues[0] < -tolerance:
        raise ValueError("Covariance has a materially negative eigenvalue")
    keep = eigenvalues > tolerance
    return {"mean": mean, "U": vectors[:, keep], "eigenvalues": eigenvalues[keep],
            "all_eigenvalues": eigenvalues, "tol": float(tolerance), "rank": int(keep.sum()),
            "feature_dim": d, "training_groups": keys,
            "training_group_seconds": {key: float(statistics[key]["T"]) for key in keys},
            "training_rows": sum(int(value["rows"]) for value in selected),
            "null_policy": "Discarded training covariance directions have zero readout coefficient; this is an extrapolation convention."}


def transform(x, whitener):
    """Append an intercept after projection onto retained training directions."""
    x = _matrix(x, "features")
    if x.shape[1] != whitener["feature_dim"]:
        raise ValueError("Feature dimension differs from the training whitener")
    with threadpool_limits(limits=1):
        values = (x - whitener["mean"]) @ whitener["U"]
        values /= np.sqrt(whitener["eigenvalues"])
    return np.column_stack((np.ones(len(x)), values))


def prepare_targets(target_seconds, group_ids, expected_training_groups):
    """Scale every supported training group to one unit of data loss."""
    targets = _matrix(target_seconds, "targets")
    groups = np.asarray(group_ids, dtype=str)
    expected = _keys(expected_training_groups)
    if (targets.shape[1] < 2 or groups.shape != (len(targets),) or np.any(targets < 0)
            or sorted(set(groups.tolist())) != expected):
        raise ValueError("Target groups must equal the prescribed training groups")
    scaled = np.zeros_like(targets)
    support = {}
    for key in expected:
        take = groups == key
        total = float(targets[take].sum())
        support[key] = total
        if total > 0:
            scaled[take] = targets[take] / total
    return {"targets": scaled, "mass": scaled.sum(axis=1), "D": support,
            "positive_support_groups": sum(value > 0 for value in support.values()),
            "zero_support_groups": sum(value == 0 for value in support.values())}


def numpy_objective(theta, h, weighted_targets):
    """Return penalized loss and its analytic gradient in whitened coordinates."""
    theta = np.asarray(theta, dtype=np.float64).reshape(h.shape[1], weighted_targets.shape[1])
    logits = h @ theta
    normalizer = logsumexp(logits, axis=1)
    mass = weighted_targets.sum(axis=1)
    probability = np.exp(logits - normalizer[:, None])
    loss = float(mass @ normalizer - np.sum(weighted_targets * logits) + .5 * np.sum(theta * theta))
    gradient = h.T @ (mass[:, None] * probability - weighted_targets) + theta
    return loss, gradient.ravel()


def make_objective(h, weighted_targets, backend="numpy"):
    """Construct one backend for a fit; no backend retry is performed."""
    h, targets = _matrix(h, "whitened features"), _matrix(weighted_targets, "weighted targets")
    if len(h) != len(targets):
        raise ValueError("Features and targets must have the same row count")
    if backend == "numpy":
        return lambda theta: numpy_objective(theta, h, targets)
    if backend != "torch":
        raise ValueError("Expected backend numpy or torch")
    import torch
    if not torch.cuda.is_available():
        raise ValueError("The torch backend requires CUDA")
    torch.set_num_threads(1)
    x_gpu = torch.as_tensor(h, dtype=torch.float64, device="cuda")
    t_gpu = torch.as_tensor(targets, dtype=torch.float64, device="cuda")
    mass_gpu = t_gpu.sum(dim=1)

    def objective(theta):
        with torch.inference_mode():
            weights = torch.as_tensor(np.asarray(theta).reshape(h.shape[1], targets.shape[1]), dtype=torch.float64, device="cuda")
            logits = x_gpu @ weights
            normalizer = torch.logsumexp(logits, dim=1)
            probability = torch.exp(logits - normalizer[:, None])
            loss = (mass_gpu @ normalizer - torch.sum(t_gpu * logits) + .5 * torch.sum(weights * weights))
            gradient = x_gpu.T @ (mass_gpu[:, None] * probability - t_gpu) + weights
            return float(loss.cpu()), gradient.cpu().numpy().ravel().copy()
    return objective


def _safe(value):
    if isinstance(value, dict):
        return {str(key): _safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_safe(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def fit_softmax(h, target_seconds, group_ids, expected_training_groups, backend="numpy"):
    """Fit once from zero and verify the prescribed gate with NumPy arithmetic."""
    started = time.perf_counter()
    h = _matrix(h, "whitened features")
    prepared = prepare_targets(target_seconds, group_ids, expected_training_groups)
    if len(h) != len(prepared["targets"]) or h.shape[1] == 0 or not np.array_equal(h[:, 0], np.ones(len(h))):
        raise ValueError("Whitened rows must align with targets and begin with an intercept")
    shape = h.shape[1], prepared["targets"].shape[1]
    initial = np.zeros(np.prod(shape), dtype=np.float64)
    report = {"backend": backend, "options": dict(OPTIONS), "initialization": "zeros", "shape": list(shape),
              "training_groups": _keys(expected_training_groups), "group_support_seconds": prepared["D"],
              "positive_support_groups": prepared["positive_support_groups"], "zero_support_groups": prepared["zero_support_groups"],
              "accept_grad_inf": ACCEPT_GRAD_INF, "accepted": False}
    try:
        with threadpool_limits(limits=1):
            objective = make_objective(h, prepared["targets"], backend)
            initial_loss, initial_gradient = numpy_objective(initial, h, prepared["targets"])
            result = minimize(objective, initial, method="L-BFGS-B", jac=True, options=dict(OPTIONS))
            report.update(optimizer_success=bool(result.success), optimizer_status=int(result.status),
                          message=str(result.message), iterations=int(result.nit), evaluations=int(result.nfev),
                          optimizer_objective=float(result.fun), candidate_theta=np.asarray(result.x).reshape(shape),
                          initial_objective=initial_loss, initial_grad_inf=float(np.max(np.abs(initial_gradient))))
            if not np.isfinite(result.x).all() or not np.isfinite(result.fun):
                report["failure_kind"] = "nonfinite_optimizer_result"
                raise NumericalFitError(_safe(report))
            loss, gradient = numpy_objective(result.x, h, prepared["targets"])
            backend_loss, backend_gradient = objective(result.x)
            finite = np.isfinite(loss) and np.isfinite(gradient).all() and np.isfinite(backend_loss) and np.isfinite(backend_gradient).all()
            residual = float(np.max(np.abs(gradient)))
            report.update(objective=loss, grad_inf=residual, gradient=gradient.reshape(shape),
                          backend_objective_abs_difference=abs(loss-backend_loss),
                          backend_gradient_max_abs_difference=float(np.max(np.abs(gradient-backend_gradient))),
                          parameter_error_l2_bound=float(np.linalg.norm(gradient)),
                          objective_gap_bound=float(.5*np.sum(gradient*gradient)),
                          strong_convexity="Hessian >= I in retained whitened parameters; exact-arithmetic bounds use the final reference gradient. They do not guarantee unchanged argmax near ties.")
            report["accepted"] = bool(result.success and finite and residual <= ACCEPT_GRAD_INF)
            if not report["accepted"]:
                report["failure_kind"] = "optimizer_failure" if not result.success else "nonfinite_final_evaluation" if not finite else "gradient_gate"
                raise NumericalFitError(_safe(report))
    except NumericalFitError as error:
        error.report["fit_seconds"] = time.perf_counter()-started
        raise
    except Exception as error:
        report.update(failure_kind="solver_exception", exception=type(error).__name__, message=str(error),
                      fit_seconds=time.perf_counter()-started)
        raise NumericalFitError(_safe(report)) from error
    report["fit_seconds"] = time.perf_counter()-started
    return {"theta": result.x.reshape(shape).copy(), "report": _safe(report)}


def predict(h, fitted):
    """Return complete logits, probabilities and first-index exact-tie labels."""
    if fitted["report"].get("accepted") is not True:
        raise ValueError("Prediction requires an accepted fit")
    h, theta = _matrix(h, "whitened features"), _matrix(fitted["theta"], "fitted coefficients")
    if h.shape[1] != len(theta):
        raise ValueError("Readout dimensions differ")
    logits = h @ theta
    if not np.isfinite(logits).all():
        raise ValueError("Prediction logits must be finite")
    log_probabilities = logits - logsumexp(logits, axis=1)[:, None]
    probabilities = np.exp(log_probabilities)
    return {"logits": logits, "probabilities": probabilities,
            "log_probabilities": log_probabilities,
            "path": np.argmax(logits, axis=1), "top_tie_count": (logits == logits.max(axis=1, keepdims=True)).sum(axis=1)}
