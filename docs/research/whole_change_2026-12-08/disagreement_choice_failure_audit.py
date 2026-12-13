"""Audit a stopped fixed fit, without refitting or scoring held-out predictions."""
from collections import Counter
import importlib.metadata
import json
from pathlib import Path
import re
import resource
import sys
import time
import traceback
import numpy as np
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT), str(HERE)]
import anchor_temporal_audit as helpers
import grouped_identity_audit as old_audit

STUDY = ROOT / 'results/whole_change/disagreement_choice'
OUT = ROOT / 'results/whole_change/disagreement_choice_failure_audit'
read, track, sha, rel = helpers.read, helpers.track, helpers.sha, helpers.rel
require, compare, array_compare = helpers.require, helpers.compare, helpers.array_compare


def save(name, value):
    with (OUT / name).open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False); stream.write('\n')


def softplus(x):
    return np.maximum(x, 0.) + np.log1p(np.exp(-np.abs(x)))


def timer(stage, status):
    path = ROOT / f'results/whole_change/disagreement_choice_{stage}_process_time.txt'
    track(path); text = path.read_text(); result = {'path': rel(path)}
    for key, expression in dict(user_seconds=r'User time \(seconds\)', system_seconds=r'System time \(seconds\)',
        wall_seconds=r'Elapsed \(wall clock\) time \(h:mm:ss or m:ss\)', peak_rss_kib=r'Maximum resident set size \(kbytes\)', exit_status=r'Exit status').items():
        found = re.findall(r'^\s*' + expression + r':\s*(\S+)\s*$', text, re.M)
        require(len(found) == 1, 'unique recorded GNU field')
        result[key] = sum(float(v) * 60 ** i for i, v in enumerate(reversed(found[0].split(':'))))
    require(result['exit_status'] == status and f'disagreement_choice.py {stage}' in text, 'actual stage exit status')
    return result


def audit():
    freeze, manifest = read(STUDY / 'freeze.json'), read(STUDY / 'manifest.json')
    for values in (freeze['sources'], freeze['inputs']):
        for name, digest in values.items(): track(ROOT / name, digest)
    for name, digest in freeze['sources'].items(): track(STUDY / 'source_snapshot' / name, digest)
    for package, version in freeze['versions'].items(): require(importlib.metadata.version(package) == version, 'fixed numerical dependency')
    require(not any((STUDY / n).exists() for n in ('prediction_complete.json', 'evaluation_complete.json', 'evaluation')), 'failed run stopped before complete prediction/evaluation')
    failure = read(STUDY / 'fit_failure.json'); fit = read(ROOT / failure['fit'])
    compare(failure['report'], fit, 'preserved exact failed report')
    require(fit['fold'] == 2 and fit['model'] == 'P_margin', 'known stopping point')
    records = {r['id']: r for r in manifest['records']}; groups = {g['group']: g for g in manifest['groups']}
    require(len(records) == 1122 and len(groups) == 145, 'full fixed inventory')
    heldout = {g for g in groups if groups[g]['fold'] == 2}; training = set(groups) - heldout
    ids = {r['id'] for r in records.values() if r['fit_group'] in training}
    predicted = {r['id'] for r in records.values() if r['fit_group'] in heldout}
    require(set(fit['training_groups']) == training and set(fit['heldout_groups']) == heldout and not training & heldout, 'own heldout groups excluded')
    require(set(fit['training_record_ids']) == ids and len(fit['training_record_ids']) == len(ids), 'all training recordings')
    require(set(fit['prediction_record_ids']) == predicted, 'intended heldout records')
    compare(fit['training_target_hashes'], {records[i]['target']: freeze['inputs'][records[i]['target']] for i in ids}, 'training target hashes')
    compare(fit['training_full_group_denominators'], {g: groups[g]['event_support_seconds'] for g in training}, 'full-event group denominators')
    theta = np.asarray(fit['coefficients']); require(theta.shape == (3,) and theta[1] == 0 and theta[2] >= 0, 'P-margin parameter family')
    loss, gradient = 0., np.array([0., theta[2]])
    mass = np.zeros(2); count = Counter(); reconstructed_groups = Counter()
    for ident in fit['training_record_ids']:
        record = records[ident]
        require(record['role'] == 'real_oof' and record['fit_group'] not in heldout, 'no heldout/constructed training labels')
        with np.load(ROOT / record['evidence'], allow_pickle=False) as z:
            e, p, times = z['neural'].astype(float), z['projection'].astype(float), z['times'].astype(float)
        reference = read(ROOT / record['reference'])['reference']
        target, support = old_audit.targets(times, reference, record['duration'])
        with np.load(ROOT / record['target'], allow_pickle=False) as z: array_compare(z['target_seconds'], target, 'independent_training_target')
        reconstructed_groups[record['fit_group']] += support['event_support_seconds']
        a, b = e.argmax(axis=1), p.argmax(axis=1); j = np.arange(len(a)); disagree = a != b
        dP = p[j, b] - p[j, a]
        weight = target[j[:, None], np.column_stack((a, b))].copy(); weight[~disagree] = 0.
        D = groups[record['fit_group']]['event_support_seconds']; weight = weight / D if D else np.zeros_like(weight)
        score = theta[0] + theta[2] * dP
        # Compute the derivative as tE*q - tP*(1-q), independently of U*q-tP.
        q, one_minus_q = np.exp(-softplus(-score)), np.exp(-softplus(score))
        residual = weight[:, 0] * q - weight[:, 1] * one_minus_q
        gradient += np.array([residual.sum(), np.dot(dP, residual)])
        loss += float(np.sum(weight[:, 0] * softplus(score) + weight[:, 1] * softplus(-score)))
        mass += weight.sum(axis=0)
        count.update(all_cells=len(a), disagreement_cells=int(np.count_nonzero(disagree)), candidate_supported_cells=int(np.count_nonzero(weight.sum(axis=1) > 0)))
    compare(dict(reconstructed_groups), {g: groups[g]['event_support_seconds'] for g in training}, 'independent full group target support', atol=1e-9)
    require(np.all(mass > 0), 'both candidate classes present')
    compare(fit['weighted_target_E'], mass[0], 'E mass', atol=1e-10); compare(fit['weighted_target_P'], mass[1], 'P mass', atol=1e-10)
    for key, value in count.items(): require(fit[key] == value, 'training cell count')
    penalty = .5 * float(theta[2] ** 2)
    rho = max(abs(gradient[0]), abs(theta[2] - max(0., theta[2] - gradient[1])))
    compare(fit['data_loss_sum_groups'], loss, 'independent data loss', atol=1e-10)
    compare(fit['penalty'], penalty, 'fixed penalty', atol=1e-12); compare(fit['objective'], loss + penalty, 'independent objective', atol=1e-10)
    array_compare(fit['gradient_active'], gradient, 'independent_failed_gradient', atol=1e-11)
    compare(fit['projected_gradient_unit_step_inf'], rho, 'failed KKT', atol=1e-11)
    require(rho > 1e-6 and not fit['accepted'] and fit['optimizer_success'] and fit['optimizer_called'], 'optimizer success correctly rejected by separate KKT')
    require(fit['message'] == 'CONVERGENCE: RELATIVE REDUCTION OF F <= FACTR*EPSMCH' and fit['iterations'] == 5 and fit['function_evaluations'] == 6, 'recorded stopping reason')
    compare(fit['solver_options'], dict(ftol=1e-12, gtol=1e-8, maxiter=1000), 'unchanged solver')
    compare(fit['initial_active_parameters'], [float(np.log(mass[1]) - np.log(mass[0])), 0.], 'original initialization', atol=1e-12)
    reports = {p.name: read(p) for p in (STUDY / 'fits').glob('*.json')}
    models = ('intercept_only', 'E_margin', 'P_margin', 'both')
    expected_names = {f'{f}_{m}.json' for f in (0, 1) for m in models} | {'2_intercept_only.json', '2_E_margin.json', '2_P_margin.json'}
    require(set(reports) == expected_names and sum(r['accepted'] for r in reports.values()) == 10, 'stopped in fixed fit order')
    expected_files = set()
    for r in reports.values():
        if not r['accepted']: continue
        for ident in r['prediction_record_ids']:
            for suffix in ('npz', 'csv'): expected_files.add(rel(STUDY / 'predictions' / ident / f"{r['model']}.{suffix}"))
    actual_files = {rel(p) for p in (STUDY / 'predictions').rglob('*') if p.is_file()}
    require(actual_files == expected_files and len(actual_files) == 2 * 848, 'only 848 completed partial outputs, no failed-model/control predictions')
    # Hash partial predictions for preservation; their arrays and labels are not read or scored.
    for path in actual_files: track(ROOT / path)
    costs = {stage: timer(stage, status) for stage, status in (('prepare', 0), ('fit_predict', 1))}
    for stage in ('prepare', 'fit_predict'): track(ROOT / f'results/whole_change/disagreement_choice_{stage}_console.log')
    for name, digest in list(helpers.INPUTS.items()): require(sha(ROOT / name) == digest, 'audit inputs unchanged')
    return dict(status='failure_confirmed', freeze_sha256=sha(STUDY / 'freeze.json'), failed_fit=failure['fit'], training_groups=len(training), heldout_groups=len(heldout),
        training_records=len(ids), intended_heldout_records=len(predicted), counts=dict(count), masses=mass.tolist(), objective=loss + penalty, data_loss=loss,
        penalty=penalty, gradient=gradient.tolist(), projected_KKT=rho, acceptance_limit=1e-6, optimizer_success=True, accepted=False,
        preserved_fit_reports=11, accepted_partial_fits=10, partial_prediction_pairs=848, partial_outputs_scored=0,
        prediction_completion_absent=True, evaluation_absent=True, input_files=len(helpers.INPUTS), maximum_numeric_differences=dict(helpers.MAX),
        process_costs=costs, recorded_fit_seconds=sum(r['fit_seconds'] for r in reports.values()),
        cost_limits='Failure preceded the prediction marker, so only stored per-fit times and GNU whole-process costs survive; shared-load/write subphase totals are unavailable and are not reconstructed.',
        conclusion='The declared KKT test rejected an optimizer stop based on relative objective reduction. No held-out outcome was evaluated; this is a numerical execution failure, not evidence for or against the method.',
        scope='Original frozen inputs/sources, failed-fit training targets and groups, objective, independently expressed gradient/KKT, stopped artifacts and measured costs. No optimizer, prediction regeneration or held-out metric computation.')


def main():
    OUT.mkdir(exist_ok=False); started = time.perf_counter()
    for path in (__file__, helpers.__file__, old_audit.__file__): track(path)
    try:
        with threadpool_limits(limits=1): result = audit()
        result.update(audit_source_sha256=sha(__file__), audit_internal_seconds_before_output=time.perf_counter() - started,
            audit_peak_rss_kib_before_output=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        save('inputs.json', helpers.INPUTS); save('run.json', result); print(json.dumps(result), flush=True)
    except BaseException as error:
        save('failure.json', dict(status='audit_failed', error=repr(error), traceback=traceback.format_exc(), elapsed_seconds=time.perf_counter() - started))
        save('inputs_before_failure.json', helpers.INPUTS); raise


if __name__ == '__main__': main()
