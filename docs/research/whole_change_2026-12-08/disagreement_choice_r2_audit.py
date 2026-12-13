"""Independent R2 history and full-result audit, without optimization."""
from pathlib import Path
import sys
import numpy as np
from scipy.special import expit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import disagreement_choice_audit as core

SOLVER = dict(method='cyclic_coordinate_brentq', initial_stationarity_check=True,
    coordinate_order='intercept_then_active_E_then_P', max_cycles=1000,
    root_xtol=1e-12, root_rtol=float(8 * np.finfo(float).eps), root_maxiter=256,
    stationarity_tolerance=1e-8, intercept_bracket_padding=1., weight_bracket_padding=1.)
require, compare, array_compare = core.require, core.compare, core.array_compare


def recovery(frozen, manifest):
    require(frozen['schema'] == 'disagreement_choice_r2_freeze_v1', 'R2 separate schema')
    compare(frozen['numerical_solver'], SOLVER, 'fixed coordinate solver')
    require(frozen['numerical_protocol'].endswith('/disagreement_choice_r2_protocol.md') and frozen['base_source'].endswith('/disagreement_choice.py'), 'explicit numerical replacement and original model')
    binding = frozen['recovery']; old = core.ROOT / binding['old_study']
    require(core.sha(old / 'freeze.json') == 'aecb832d7991639d8dd3d03ceb0f16e0e0a39e17983661530a050136ca36478f', 'unchanged failed R1 freeze')
    require(not any((old / n).exists() for n in ('prediction_complete.json', 'evaluation_complete.json', 'evaluation')), 'R1 remains stopped and unevaluated')
    report = core.read(core.ROOT / binding['audit'] / 'run.json')
    require(report['status'] == 'failure_confirmed' and report['partial_outputs_scored'] == 0, 'independent failure audit bound')
    ledger = core.read(core.ROOT / binding['audit'] / 'inputs.json')
    for name, digest in ledger.items(): require(frozen['inputs'].get(name) == digest, 'all retained failed-attempt evidence bound')
    require(report['freeze_sha256'] == core.sha(old / 'freeze.json'), 'R1 failure identity')
    return dict(failed_R1_audit=binding['audit'], retained_R1_ledger_files=len(ledger), retained_primary_failure_process_costs=report['process_costs'],
        inherited_failure_fit_seconds=report['recorded_fit_seconds'], R1_partial_outputs_scored=0,
        distinction='R2 process costs below are additional to the separately retained failed R1 attempt and its audit.')


def numerical_history(fit, data, records, groups):
    active = core.ACTIVE[fit['model']]
    all_x, all_weights = [], []
    for ident in fit['training_record_ids']:
        d = data[ident]; D = groups[records[ident]['fit_group']]['event_support_seconds']
        all_x.append(d['margins'][:, active] * np.asarray([-1., 1.])[active])
        all_weights.append(d['pair'] / D if D else np.zeros_like(d['pair']))
    X, W = np.concatenate(all_x), np.concatenate(all_weights)
    mask = W.sum(axis=1) > 0; x, weights = X[mask], W[mask]; U = weights.sum(axis=1); P = weights[:, 1]
    mass = W.sum(axis=0); center = float(np.log(mass[1]) - np.log(mass[0]))
    initial = np.r_[center, np.zeros(len(active))]

    def values(theta):
        s = theta[0] + np.sum(X * theta[1:], axis=1)
        q, complement = np.exp(-core.softplus(-s)), np.exp(-core.softplus(s))
        residual = W[:, 0] * q - W[:, 1] * complement
        loss = float(np.sum(W[:, 0] * core.softplus(s) + W[:, 1] * core.softplus(-s))) + .5 * float(theta[1:].sum() ** 2)
        g = np.r_[residual.sum(), X.T @ residual + theta[1:].sum()]
        rho = max(abs(g[0]), float(np.max(np.abs(theta[1:] - np.maximum(0., theta[1:] - g[1:])))) if len(active) else 0.)
        return loss, g, rho

    def coordinate_derivative(theta, coordinate, v):
        # Reproduce only the scalar arithmetic to verify exact boundary branches.
        if coordinate == 0:
            s = v + x @ theta[1:]
            return float(np.sum(U * expit(s) - P))
        k = coordinate - 1; other = [i for i in range(len(active)) if i != k]
        offset = theta[0] + x[:, other] @ theta[1:][other]
        residual = U * expit(offset + v * x[:, k]) - P
        return float(x[:, k] @ residual + v + theta[1:][other].sum())

    history = fit['cycle_history']; cycles = fit['cycles']; logs = fit['root_log']
    require(fit['optimizer_success'] and fit['accepted'] and fit['projected_gradient_unit_step_inf'] <= 1e-8, 'R2 strict solver success distinct from outer 1e-6')
    require(cycles == fit['iterations'] == fit['cycles_attempted'] and 0 <= cycles <= 1000, 'complete accepted cycles')
    require(len(history) == cycles + 1 and fit['full_objective_gradient_evaluations'] == cycles + 1, 'initial plus every complete gradient check')
    array_compare(history[0]['active_parameters'], initial, 'R2 original init', atol=1e-12)
    previous_loss = None; largest_root_residual = 0.
    for i, row in enumerate(history):
        require(row['cycle'] == i and row['phase'] == ('initial' if i == 0 else 'full_cycle') and row['completed_cycle'] == (i > 0), 'successful history phases')
        theta = np.asarray(row['active_parameters'])
        loss, _, rho = values(theta)
        compare(row['objective'], loss, 'independent cycle objective', atol=1e-9)
        compare(row['projected_gradient_unit_step_inf'], rho, 'independent cycle gradient residual', atol=1e-9)
        if previous_loss is not None: require(loss <= previous_loss + 1e-12, 'coordinate objective descent up to numerical roundoff')
        previous_loss = loss
        if i < cycles: require(row['projected_gradient_unit_step_inf'] > 1e-8, 'no iterations after prescribed success')
    require(values(np.asarray(history[-1]['active_parameters']))[2] <= 1e-8, 'independently strict final gradient')
    final = np.r_[fit['coefficients'][0], np.asarray(fit['coefficients'])[np.asarray(active, int) + 1]]
    require(np.array_equal(final, history[-1]['active_parameters']), 'final fit is last complete cycle')
    theta = initial.copy(); cursor = boundary_updates = 0
    for cycle in range(1, cycles + 1):
        for coordinate in range(1 + len(active)):
            name = 'intercept' if coordinate == 0 else ('E_margin' if active[coordinate - 1] == 0 else 'P_margin')
            if coordinate == 0:
                h = x @ theta[1:]; lower, upper = center - float(h.max()) - 1., center - float(h.min()) + 1.
            else:
                at_zero = coordinate_derivative(theta, coordinate, 0.)
                if at_zero >= 0:
                    theta[coordinate] = 0.; boundary_updates += 1
                    continue
                lower, upper = 0., float(np.sum(U * np.abs(x[:, coordinate - 1]))) + 1.
            require(cursor < len(logs), 'each nonboundary update has a saved root')
            log = logs[cursor]; cursor += 1
            require(log['cycle'] == cycle and log['coordinate'] == name and log['converged'], 'fixed root order and convergence')
            compare([log['lower'], log['upper']], [lower, upper], 'prescribed analytic bracket', atol=1e-12)
            lo, hi = coordinate_derivative(theta, coordinate, lower), coordinate_derivative(theta, coordinate, upper)
            compare([log['lower_derivative'], log['upper_derivative']], [lo, hi], 'recorded bracket derivatives', atol=1e-10)
            require(lo < 0 < hi and lower <= log['root'] <= upper, 'strict signs and root in bracket')
            root_derivative = abs(coordinate_derivative(theta, coordinate, log['root']))
            largest_root_residual = max(largest_root_residual, root_derivative)
            feature = np.ones(len(U)) if coordinate == 0 else x[:, coordinate - 1]
            curvature = float(np.sum(U * feature ** 2) / 4.) + (coordinate != 0)
            arithmetic_allowance = 64 * np.finfo(float).eps * (1 + float(np.sum(U * (1 + np.abs(feature)))) + float(np.abs(theta).sum()))
            bound = curvature * (1e-12 + 8 * np.finfo(float).eps * abs(log['root'])) + arithmetic_allowance
            require(root_derivative <= bound, 'saved root satisfies position tolerance converted through curvature')
            require(0 <= log['iterations'] <= 256 and log['function_calls'] >= 2, 'bounded reported Brent work')
            theta[coordinate] = log['root']
        require(np.array_equal(theta, np.asarray(history[cycle]['active_parameters'])), 'all coordinate updates recover full-cycle state')
    require(cursor == len(logs) == fit['root_calls'] == fit['root_bracket_attempts'], 'all accepted root attempts accounted')
    require(fit['root_iterations'] == sum(r['iterations'] for r in logs) and fit['root_function_calls'] == sum(r['function_calls'] for r in logs), 'returned root counts')
    expected_derivatives = cycles * len(active) + sum(2 + r['function_calls'] for r in logs)
    require(fit['coordinate_derivative_evaluations'] == expected_derivatives and fit['weight_boundary_updates'] == boundary_updates, 'boundary and bracket calls counted')
    require(fit['function_evaluations'] == expected_derivatives + cycles + 1, 'full numerical work count')
    return dict(cycles=cycles, roots=len(logs), root_iterations=fit['root_iterations'], root_function_calls=fit['root_function_calls'],
        scalar_derivative_evaluations=expected_derivatives, full_gradient_evaluations=cycles + 1,
        largest_recomputed_scalar_root_derivative=largest_root_residual, all_history_and_brackets_checked=True)


core.STUDY = core.ROOT / 'results/whole_change/disagreement_choice_r2'
core.OUT = core.ROOT / 'results/whole_change/disagreement_choice_r2_audit'
core.TIMER_STEM = 'disagreement_choice_r2'
core.SOLVER_OPTIONS = SOLVER
core.EXTRA_FIT_AUDIT = numerical_history
core.EXTRA_FREEZE_AUDIT = recovery
core.AUDIT_SOURCE = __file__

if __name__ == '__main__': core.main()
