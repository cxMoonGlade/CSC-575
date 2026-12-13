"""Stable O(n K) Potts partition and product-target features; no fitting or decoding."""
from __future__ import annotations

import numpy as np
from numba import njit

Q_SUM_ATOL = 1e-12


def _inputs(E, x):
    E = np.ascontiguousarray(E, dtype=np.float64)
    x = np.ascontiguousarray(x, dtype=np.float64)
    if E.ndim != 2 or E.shape[1] < 2 or x.shape != (max(0, len(E) - 1),):
        raise ValueError("Expected E[n,K], K>=2, and x[max(0,n-1)]")
    if not np.isfinite(E).all() or not np.isfinite(x).all():
        raise ValueError("Inputs must be finite")
    return E, x


@njit(cache=False)
def _merge(a, a0, a1, a2, b, b0, b1, b2):
    """Log-add two positive masses and combine their conditional feature means."""
    maximum = max(a, b)
    wa, wb = np.exp(a - maximum), np.exp(b - maximum)
    mass = wa + wb
    return (maximum + np.log(mass), (wa*a0 + wb*b0)/mass,
            (wa*a1 + wb*b1)/mass, (wa*a2 + wb*b2)/mass)


@njit(cache=False)
def _partition(E, x, theta):
    n, K = E.shape
    if n == 0:
        return 0.0, np.zeros(3, dtype=np.float64)
    previous = theta[0] * E[0]
    if not np.isfinite(previous).all():
        raise ValueError("Nonfinite unary energy")
    offset = np.max(previous)
    previous = previous - offset
    gradients = np.zeros((K, 3), dtype=np.float64)
    gradients[:, 0] = E[0]
    prefix = np.empty(K, dtype=np.float64)
    suffix = np.empty(K, dtype=np.float64)
    prefix_g = np.empty((K, 3), dtype=np.float64)
    suffix_g = np.empty((K, 3), dtype=np.float64)
    current = np.empty(K, dtype=np.float64)
    current_g = np.empty((K, 3), dtype=np.float64)
    for i in range(1, n):
        # Exclusive log sums use two inclusive scans, never total minus self.
        prefix[0] = previous[0]
        prefix_g[0] = gradients[0]
        for k in range(1, K):
            z, g0, g1, g2 = _merge(prefix[k-1], prefix_g[k-1, 0], prefix_g[k-1, 1], prefix_g[k-1, 2], previous[k], gradients[k, 0], gradients[k, 1], gradients[k, 2])
            prefix[k] = z
            prefix_g[k, 0], prefix_g[k, 1], prefix_g[k, 2] = g0, g1, g2
        suffix[K-1] = previous[K-1]
        suffix_g[K-1] = gradients[K-1]
        for k in range(K-2, -1, -1):
            z, g0, g1, g2 = _merge(previous[k], gradients[k, 0], gradients[k, 1], gradients[k, 2], suffix[k+1], suffix_g[k+1, 0], suffix_g[k+1, 1], suffix_g[k+1, 2])
            suffix[k] = z
            suffix_g[k, 0], suffix_g[k, 1], suffix_g[k, 2] = g0, g1, g2
        transition = theta[1] + theta[2] * x[i-1]
        if not np.isfinite(transition):
            raise ValueError("Nonfinite transition energy")
        for k in range(K):
            if k == 0:
                z = suffix[1]
                g0, g1, g2 = suffix_g[1, 0], suffix_g[1, 1], suffix_g[1, 2]
            elif k == K-1:
                z = prefix[K-2]
                g0, g1, g2 = prefix_g[K-2, 0], prefix_g[K-2, 1], prefix_g[K-2, 2]
            else:
                z, g0, g1, g2 = _merge(prefix[k-1], prefix_g[k-1, 0], prefix_g[k-1, 1], prefix_g[k-1, 2], suffix[k+1], suffix_g[k+1, 0], suffix_g[k+1, 1], suffix_g[k+1, 2])
            z, g0, g1, g2 = _merge(previous[k], gradients[k, 0], gradients[k, 1], gradients[k, 2], z + transition, g0, g1 + 1.0, g2 + x[i-1])
            current[k] = z + theta[0] * E[i, k]
            current_g[k, 0], current_g[k, 1], current_g[k, 2] = g0 + E[i, k], g1, g2
        if not np.isfinite(current).all() or not np.isfinite(current_g).all():
            raise ValueError("Nonfinite partition recursion")
        shift = np.max(current)
        offset += shift
        previous[:] = current - shift
        gradients[:] = current_g
    z = previous[0]
    g0, g1, g2 = gradients[0, 0], gradients[0, 1], gradients[0, 2]
    for k in range(1, K):
        z, g0, g1, g2 = _merge(z, g0, g1, g2, previous[k], gradients[k, 0], gradients[k, 1], gradients[k, 2])
    result = np.array([g0, g1, g2], dtype=np.float64)
    if not np.isfinite(offset + z) or not np.isfinite(result).all():
        raise ValueError("Nonfinite partition result")
    return offset + z, result


def partition(E, x, theta):
    """Return log Z and its gradient for (identity, changes, x-weighted changes).

    x is supplied already centered; this kernel does not estimate its center.
    Parameter bounds and ridge belong to the caller. Prefix/suffix exclusion
    and conditional-mean propagation use O(n K) time and O(K) scratch memory.
    Numba compilation occurs on first call and is not cached on disk.
    """
    E, x = _inputs(E, x)
    theta = np.ascontiguousarray(theta, dtype=np.float64)
    if theta.shape != (3,) or not np.isfinite(theta).all():
        raise ValueError("Expected three finite coefficients")
    return _partition(E, x, theta)


def expected_features(E, x, q):
    """Expected features of the independent product of supported-cell q rows.

    Rows are checked, never normalized or filled. Fully unknown cells must be
    handled by the caller's fixed block construction; a zero q row is invalid.
    """
    E, x = _inputs(E, x)
    q = np.asarray(q, dtype=np.float64)
    if (q.shape != E.shape or not np.isfinite(q).all() or np.any(q < 0)
            or not np.allclose(q.sum(axis=1), 1.0, atol=Q_SUM_ATOL, rtol=0)):
        raise ValueError("Expected nonnegative finite unit-mass q rows")
    changes = 1.0 - np.sum(q[:-1] * q[1:], axis=1)
    result = np.array([np.sum(q * E), np.sum(changes), np.dot(x, changes)], dtype=np.float64)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite expected target features")
    return result
