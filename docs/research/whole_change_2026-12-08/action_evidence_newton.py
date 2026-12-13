"""Analytically damped Newton for the unchanged two-column readout objective."""
from __future__ import annotations

import time
import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

import cell_identity_head_r3 as original
from cell_identity_head_r3 import (ACCEPT_GRAD_INF, NumericalFitError, group_statistics,
    subset_group_statistics, prepare_whitener, transform, prepare_targets, numpy_objective)

OPTIONS = {"method": "analytic_damped_centered_newton", "maxiter": 1000}


def centered_theta(w):
    w=np.asarray(w,dtype=np.float64)
    if w.ndim!=1 or not np.isfinite(w).all(): raise ValueError("Finite one-dimensional log-odds coefficients required")
    return np.column_stack((-.5*w,.5*w))


def binary_derivatives(w,h,weighted_targets):
    """Exact reduction: common-logit optimum zero; ridge is one quarter ||w||²."""
    w=np.asarray(w,np.float64); h=np.asarray(h,np.float64); y=np.asarray(weighted_targets,np.float64)
    if h.ndim!=2 or w.shape!=(h.shape[1],) or y.shape!=(len(h),2) or np.any(y<0):
        raise ValueError("Binary objective dimensions or targets")
    if not all(np.isfinite(v).all() for v in (w,h,y)): raise ValueError("Nonfinite objective input")
    z=h@w; positive=expit(z); negative=expit(-z)
    value=float(y[:,0]@np.logaddexp(0.,z)+y[:,1]@np.logaddexp(0.,-z)+.25*np.dot(w,w))
    gradient=h.T@(y[:,0]*positive-y[:,1]*negative)+.5*w
    curvature=y.sum(axis=1)*positive*negative
    hessian=h.T@(curvature[:,None]*h)+.5*np.eye(len(w))
    if not np.isfinite(value) or not np.isfinite(gradient).all() or not np.isfinite(hessian).all():
        raise FloatingPointError("Nonfinite binary derivatives")
    return value,gradient,hessian


def newton_step(h,gradient,hessian):
    """Use the analytic Hessian-variation bound, with no loss-difference test."""
    direction=np.linalg.solve(hessian,-gradient)
    if not np.isfinite(direction).all(): raise FloatingPointError("Nonfinite Newton direction")
    descent=float(gradient@direction)
    if not np.isfinite(descent) or descent>=0: raise FloatingPointError("Newton direction is not strict descent")
    radius=float(np.max(np.abs(h@direction))) if len(h) else 0.
    if not np.isfinite(radius) or radius<0: raise FloatingPointError("Nonfinite direction radius")
    alpha=1. if radius==0. else float(np.log1p(radius)/radius)
    if not np.isfinite(alpha) or not 0.<alpha<=1.: raise FloatingPointError("Invalid analytic damping")
    decrement=float(direction@hessian@direction)
    if not np.isfinite(decrement) or decrement<=0: raise FloatingPointError("Invalid Newton decrement")
    return alpha*direction,{"alpha":alpha,"R":radius,"gradient_dot_direction":descent,
                             "newton_decrement_squared":decrement}


def fit_softmax(h,target_seconds,group_ids,expected_training_groups,backend="numpy"):
    """Start from zero once and accept only the original full-matrix CPU gate."""
    started=time.perf_counter(); h=original._matrix(h,"whitened features")
    if backend!="numpy": raise ValueError("The fixed numerical repair uses NumPy only")
    prepared=prepare_targets(target_seconds,group_ids,expected_training_groups)
    if (prepared['targets'].shape[1]!=2 or len(h)!=len(prepared['targets']) or h.shape[1]==0
            or not np.array_equal(h[:,0],np.ones(len(h)))):
        raise ValueError("Two target columns and a leading intercept are required")
    report={"backend":"numpy","options":dict(OPTIONS),"initialization":"zeros","shape":[h.shape[1],2],
        "training_groups":original._keys(expected_training_groups),"group_support_seconds":prepared['D'],
        "positive_support_groups":prepared['positive_support_groups'],"zero_support_groups":prepared['zero_support_groups'],
        "accept_grad_inf":ACCEPT_GRAD_INF,"accepted":False,"solver_success":False,
        "solver_status":"not_started","iterations":0,"evaluations":0,"history":[],
        "common_mode":"Theta[:,0]=-w/2, Theta[:,1]=w/2; the penalized optimum of the common component is zero."}
    w=np.zeros(h.shape[1]); last_step=None
    try:
        with threadpool_limits(limits=1):
            for iteration in range(OPTIONS['maxiter']+1):
                theta=centered_theta(w)
                loss,full_gradient=numpy_objective(theta.ravel(),h,prepared['targets'])
                stable,g,hessian=binary_derivatives(w,h,prepared['targets'])
                finite=np.isfinite(loss) and np.isfinite(full_gradient).all()
                if not finite: raise FloatingPointError("Nonfinite original CPU objective or gradient")
                residual=float(np.max(np.abs(full_gradient)))
                report.update(iterations=iteration,evaluations=iteration+1,objective=loss,solver_objective=stable,
                    candidate_theta=theta,gradient=full_gradient.reshape(theta.shape),grad_inf=residual,
                    backend_objective_abs_difference=abs(loss-stable),
                    backend_gradient_max_abs_difference=float(np.max(np.abs(full_gradient.reshape(theta.shape)-np.column_stack((-g,g))))),
                    parameter_error_l2_bound=float(np.linalg.norm(full_gradient)),
                    objective_gap_bound=float(.5*np.sum(full_gradient*full_gradient)),
                    strong_convexity="Original matrix Hessian >= I; these are exact-arithmetic bounds from the final reference gradient.")
                report['history'].append({"iteration":iteration,"objective":loss,"stable_binary_objective":stable,
                    "matrix_grad_inf":residual,"binary_grad_inf":float(np.max(np.abs(g))),"preceding_step":last_step})
                if iteration==0: report.update(initial_objective=loss,initial_grad_inf=residual)
                if residual<=ACCEPT_GRAD_INF:
                    report.update(accepted=True,solver_success=True,solver_status="converged_original_cpu_gradient")
                    break
                if iteration==OPTIONS['maxiter']:
                    report.update(failure_kind="iteration_limit",solver_status="iteration_limit")
                    raise NumericalFitError(original._safe(report))
                increment,last_step=newton_step(h,g,hessian)
                proposed=w+increment
                if not np.isfinite(proposed).all(): raise FloatingPointError("Nonfinite proposed coefficients")
                if np.array_equal(proposed,w):
                    report.update(failure_kind="coefficient_stall",solver_status="coefficient_stall")
                    raise NumericalFitError(original._safe(report))
                w=proposed
    except NumericalFitError as error:
        error.report['fit_seconds']=time.perf_counter()-started
        raise
    except Exception as error:
        report.update(failure_kind="numerical_failure",solver_status="numerical_failure",exception=type(error).__name__,
                      message=str(error),fit_seconds=time.perf_counter()-started)
        raise NumericalFitError(original._safe(report)) from error
    report['fit_seconds']=time.perf_counter()-started
    return {"theta":theta.copy(),"report":original._safe(report)}
