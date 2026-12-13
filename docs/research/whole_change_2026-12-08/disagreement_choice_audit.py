"""Independent completed-study audit; no fitting or producer aggregation calls."""
from collections import Counter, defaultdict
import hashlib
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
import grouped_identity_audit as old_audit
import anchor_temporal_audit as helpers
from chordrec.model import LABELS
from chordrec.run import read_intervals
from chordrec.strum_metrics import evaluate_intervals

STUDY = ROOT / 'results/whole_change/disagreement_choice'
OUT = ROOT / 'results/whole_change/disagreement_choice_audit'
LEARNERS = ('intercept_only', 'E_margin', 'P_margin', 'both')
ACTIVE = {'intercept_only': [], 'E_margin': [0], 'P_margin': [1], 'both': [0, 1]}
METHODS = (*LEARNERS, 'n13_restricted', 'n13_full', 'raw_E', 'raw_P')
SOLVER_OPTIONS = dict(ftol=1e-12, gtol=1e-8, maxiter=1000)
TIMER_STEM = 'disagreement_choice'
EXTRA_FIT_AUDIT = None
EXTRA_FREEZE_AUDIT = None
AUDIT_SOURCE = __file__
read, track, sha, rel = helpers.read, helpers.track, helpers.sha, helpers.rel
require, compare, array_compare = helpers.require, helpers.compare, helpers.array_compare
ratio = old_audit.ratio


def save(name, value):
    with (OUT / name).open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')


def softplus(x):
    return np.maximum(x, 0.) + np.log1p(np.exp(-np.abs(x)))


def candidate(e, p):
    a, b = e.argmax(axis=1), p.argmax(axis=1)
    j = np.arange(len(a))
    return a, b, np.column_stack((e[j, a] - e[j, b], p[j, b] - p[j, a]))


def aggregate(rows):
    result = old_audit.aggregate(rows)
    for key in ('ce_numerator', 'group_mean_ce', 'duration_ce', 'defined_ce_groups'):
        del result[key]
    by_group = defaultdict(list)
    for row in rows:
        by_group[row['evaluation_group']].append(row)
    for group in result['group_rows']:
        del group['ce']; del group['ce_numerator']
        members = by_group[group['group']]
        c = sum(r['disagreement_candidate_support_seconds'] for r in members)
        nlls = [r['conditional_binary_ce_numerator'] for r in members]
        require(all(n is None for n in nlls) or all(n is not None for n in nlls), 'uniform binary availability')
        nll = sum(nlls) if nlls[0] is not None else None
        group.update(candidate_support_seconds=c, binary_nll_seconds=nll,
            full_support_choice_risk=ratio(nll, group['event_support_seconds']) if nll is not None else None,
            conditional_binary_ce=ratio(nll, c) if nll is not None else None)
    full = [g['full_support_choice_risk'] for g in result['group_rows'] if g['full_support_choice_risk'] is not None]
    conditional = [g['conditional_binary_ce'] for g in result['group_rows'] if g['conditional_binary_ce'] is not None]
    available = rows[0]['conditional_binary_ce_numerator'] is not None
    nll = sum(r['conditional_binary_ce_numerator'] for r in rows) if available else None
    for key in ('disagreement_cells', 'disagreement_full_support_seconds', 'disagreement_candidate_support_seconds',
                'disagreement_both_wrong_support_seconds', 'disagreement_correct_seconds'):
        result[key] = sum(r[key] for r in rows)
    result.update(binary_probabilities_defined=available, binary_nll_seconds=nll,
        group_mean_full_support_choice_risk=float(np.mean(full)) if full else None,
        defined_full_support_risk_groups=len(full),
        duration_full_support_choice_risk=ratio(nll, result['event_support_seconds']) if available else None,
        group_mean_conditional_binary_ce=float(np.mean(conditional)) if conditional else None,
        defined_conditional_ce_groups=len(conditional),
        pooled_conditional_binary_ce=ratio(nll, result['disagreement_candidate_support_seconds']) if available else None,
        event_supported_groups_without_candidate_support=sum(g['event_support_seconds'] > 0 and g['candidate_support_seconds'] == 0 for g in result['group_rows']),
        disagreement_duration_accuracy=ratio(result['disagreement_correct_seconds'], result['disagreement_full_support_seconds']))
    return result


def process_timer(stage):
    path = ROOT / f'results/whole_change/{TIMER_STEM}_{stage}_process_time.txt'
    track(path)
    text = path.read_text(); result = {'path': rel(path)}
    for key, expression in dict(user_seconds=r'User time \(seconds\)', system_seconds=r'System time \(seconds\)',
        wall_seconds=r'Elapsed \(wall clock\) time \(h:mm:ss or m:ss\)', peak_rss_kib=r'Maximum resident set size \(kbytes\)', exit_status=r'Exit status').items():
        found = re.findall(r'^\s*' + expression + r':\s*(\S+)\s*$', text, re.M)
        require(len(found) == 1, f'GNU field:{stage}:{key}')
        result[key] = sum(float(x) * 60 ** i for i, x in enumerate(reversed(found[0].split(':'))))
        require(np.isfinite(result[key]) and result[key] >= 0, 'finite nonnegative GNU cost')
    require(result['exit_status'] == 0 and f'{TIMER_STEM}.py {stage}' in text, 'successful complete primary stage')
    return result


def audit():
    frozen, manifest = read(STUDY / 'freeze.json'), read(STUDY / 'manifest.json')
    complete, evaluated = read(STUDY / 'prediction_complete.json'), read(STUDY / 'evaluation_complete.json')
    freeze_hash = sha(STUDY / 'freeze.json')
    for marker in (complete, evaluated):
        require(marker['status'] == 'complete' and marker['freeze_sha256'] == freeze_hash, 'complete frozen stages')
    require(complete['heldout_evaluation_performed'] is False, 'all predictions precede scoring')
    require(evaluated['prediction_complete_sha256'] == sha(STUDY / 'prediction_complete.json'), 'evaluation binds predictions')
    require(not (STUDY / 'fit_failure.json').exists(), 'failed fits not accepted as complete')
    for mapping in (frozen['sources'], frozen['inputs']):
        for name, digest in mapping.items(): track(ROOT / name, digest)
    for name, digest in frozen['sources'].items(): track(STUDY / 'source_snapshot' / name, digest)
    for name, version in frozen['versions'].items(): require(importlib.metadata.version(name) == version, f'package:{name}')
    recovery = EXTRA_FREEZE_AUDIT(frozen, manifest) if EXTRA_FREEZE_AUDIT else None
    for dirs, marker in ((('fits', 'predictions'), complete), (('evaluation',), evaluated)):
        actual = {rel(p) for directory in dirs for p in (STUDY / directory).rglob('*') if p.is_file()}
        require(actual == set(marker['artifacts']), f'complete file inventory:{dirs}')
        for name, digest in marker['artifacts'].items(): track(ROOT / name, digest)
    previous = ROOT / manifest['previous_study']
    previous_manifest = read(previous / 'manifest.json')
    previous_index = {(r['id'], r['method']): r for r in read(previous / 'prediction_complete.json')['records']}
    require(sha(previous / 'freeze.json') == '1346adde4bd660d6a5c479ac1696dc2da4717695bf1c511e9de4029442aa0875', 'known original n13 freeze')
    records = {r['id']: r for r in manifest['records']}
    require(len(records) == len(manifest['records']) == 1122, '1122 unique records')
    require(Counter(r['dataset'] for r in records.values()) == {'klangio': 162, 'idmt': 256, 'constructed': 704}, 'all populations')
    require(manifest['methods'] == list(METHODS) and manifest['primary'] == 'both', 'only fixed primary and eight outputs')
    prior_records = {r['id']: r for r in previous_manifest['records']}
    require(records.keys() == prior_records.keys(), 'exact old inventory')
    data, groups = {}, defaultdict(list)
    for ident, record in records.items():
        compare({k: record[k] for k in prior_records[ident]}, prior_records[ident], f'inherited data:{ident}')
        compare(record['previous_predictions'], {m: previous_index[ident, m] for m in ('E_only', 'P_only', 'E_plus_P')}, f'old outputs:{ident}')
        with np.load(ROOT / record['evidence'], allow_pickle=False) as z:
            times, e, p, original = z['times'].astype(float), z['neural'].astype(float), z['projection'].astype(float), z['path_joint_model'].copy()
        require(e.shape == p.shape == (len(times), 24) and np.isfinite(e).all() and np.isfinite(p).all(), 'finite original scores')
        a, b, margins = candidate(e, p)
        require(np.array_equal(a, original) and np.all(margins >= 0), 'original argmax and nonnegative margins')
        reference = read(ROOT / record['reference'])['reference']
        target, support = old_audit.targets(times, reference, record['duration'])
        with np.load(ROOT / record['target'], allow_pickle=False) as z: array_compare(z['target_seconds'], target, f'full_target_overlap:{ident}')
        compare({k: record[k] for k in support}, support, f'full support:{ident}')
        require(record['event_count'] == len(times), 'all original cells')
        prior_metrics = {r['method']: r['metrics'] for r in read(ROOT / record['previous_metrics'])}
        pair = target[np.arange(len(a))[:, None], np.column_stack((a, b))].copy()
        pair[a == b] = 0.
        data[ident] = dict(times=times, e=e, p=p, a=a, b=b, margins=margins, target=target, pair=pair, reference=reference,
            prior_metrics=prior_metrics, **support)
        if record['role'] == 'real_oof':
            require(record['fit_group'] == record['dataset'] + ':' + record['source_group'], 'canonical source group')
            groups[record['fit_group']].append(ident)
        else: require(record['fit_group'] is None and record['fold'] is None, 'constructions never in real folds')
    require(sum(len(d['times']) for d in data.values()) == 43052 and sum(d['full_support_seconds'] == 0 for d in data.values()) == 26, 'all events and zero files')
    canonical = {g['group']: g for g in manifest['groups']}
    require(len(canonical) == len(groups) == 145 and canonical.keys() == groups.keys(), 'all source groups')
    for dataset, n in (('klangio', 81), ('idmt', 64)):
        ordered = sorted((g for g in groups if g.startswith(dataset + ':')), key=lambda g: (hashlib.sha256(('20261208|' + g).encode()).hexdigest(), g))
        require(len(ordered) == n, 'dataset source groups')
        for i, g in enumerate(ordered):
            ids = sorted(groups[g]); row = canonical[g]
            require(len(ids) == (2 if dataset == 'klangio' else 4), 'all related channels and versions')
            require(row['members'] == ids and row['fold'] == i % 5 and all(records[x]['fold'] == i % 5 for x in ids), 'fixed group folds')
            require(row['assignment_sha256'] == hashlib.sha256(('20261208|' + g).encode()).hexdigest(), 'label-free hash assignment')
            compare(row['event_support_seconds'], sum(data[x]['event_support_seconds'] for x in ids), 'full group denominator', atol=1e-9)
    expected_fits = {rel(STUDY / 'fits' / f'{fold}_{model}.json') for fold in (0, 1, 2, 3, 4, 'all_real') for model in LEARNERS}
    require(len(complete['fits']) == 24 and set(complete['fits']) == expected_fits, 'all 24 fixed fits')
    fits, fit_checks = {}, []
    for path in complete['fits']:
        fit = read(ROOT / path); fold, model = fit['fold'], fit['model']; active = ACTIVE[model]
        require(path == rel(STUDY / 'fits' / f'{fold}_{model}.json'), 'fit identity')
        heldout = {g for g in groups if canonical[g]['fold'] == fold} if fold != 'all_real' else set()
        training = set(groups) - heldout
        ids = {x for g in training for x in groups[g]}
        selected = {r['id'] for r in records.values() if r['role'] == 'constructed_mechanism'} if fold == 'all_real' else {x for g in heldout for x in groups[g]}
        require(set(fit['training_groups']) == training and set(fit['heldout_groups']) == heldout and not training & heldout, 'own heldout groups excluded')
        require(len(fit['training_record_ids']) == len(ids) and set(fit['training_record_ids']) == ids, 'training member coverage')
        require(len(fit['prediction_record_ids']) == len(selected) and set(fit['prediction_record_ids']) == selected, 'own prediction groups')
        compare(fit['training_target_hashes'], {records[x]['target']: frozen['inputs'][records[x]['target']] for x in ids}, 'target hashes')
        compare(fit['training_full_group_denominators'], {g: canonical[g]['event_support_seconds'] for g in training}, 'training full Dg')
        theta = np.asarray(fit['coefficients'], float)
        require(theta.shape == (3,) and np.isfinite(theta).all() and np.all(theta[1:] >= 0), 'valid free intercept and weights')
        require(all(theta[k + 1] == 0 for k in set((0, 1)) - set(active)), 'inactive margin weights')
        grad = np.r_[0., np.repeat(theta[1:].sum(), 2)]; loss = 0.; mass = np.zeros(2)
        counts = Counter()
        for ident in fit['training_record_ids']:
            d = data[ident]; D = canonical[records[ident]['fit_group']]['event_support_seconds']
            weights = d['pair'] / D if D > 0 else np.zeros_like(d['pair'])
            score = theta[0] - theta[1] * d['margins'][:, 0] + theta[2] * d['margins'][:, 1]
            prob = np.exp(-softplus(-score))
            loss += float(np.sum(weights[:, 0] * softplus(score) + weights[:, 1] * softplus(-score)))
            residual = weights.sum(axis=1) * prob - weights[:, 1]
            grad += np.array([residual.sum(), np.dot(-d['margins'][:, 0], residual), np.dot(d['margins'][:, 1], residual)])
            mass += weights.sum(axis=0)
            counts.update(all_cells=len(score), disagreement_cells=int(np.count_nonzero(d['a'] != d['b'])), candidate_supported_cells=int(np.count_nonzero(weights.sum(axis=1) > 0)))
        require(np.all(mass > 0), 'two positive class masses')
        compare(fit['weighted_target_E'], mass[0], 'E candidate mass', atol=1e-10); compare(fit['weighted_target_P'], mass[1], 'P candidate mass', atol=1e-10)
        for k, v in counts.items(): require(fit[k] == v, 'training cell denominators')
        penalty = .5 * float(theta[1:].sum() ** 2)
        g = grad[[0, *[k + 1 for k in active]]]
        w = theta[np.array(active, int) + 1]
        rho = max(abs(g[0]), float(np.max(np.abs(w - np.maximum(0., w - g[1:])))) if len(w) else 0.)
        compare(fit['data_loss_sum_groups'], loss, 'full-Dg binary risk', atol=1e-9)
        compare(fit['penalty'], penalty, 'total margin penalty', atol=1e-12); compare(fit['objective'], loss + penalty, 'complete objective', atol=1e-9)
        array_compare(fit['gradient_active'], g, f'analytic_gradient:{path}', atol=1e-9)
        compare(fit['projected_gradient_unit_step_inf'], rho, 'free intercept KKT', atol=1e-9)
        require(fit['accepted'] and fit['optimizer_called'] and fit['optimizer_success'] and rho <= 1e-6, 'fixed fit acceptance')
        compare(fit['solver_options'], SOLVER_OPTIONS, 'solver options')
        array_compare(fit['initial_active_parameters'], [np.log(mass[1]) - np.log(mass[0]), *([0.] * len(active))], 'fixed initial parameters', atol=1e-12)
        require(fit['active_margins'] == active and fit['kkt_acceptance_tolerance'] == 1e-6, 'active model and acceptance')
        require(fit['penalty_definition'] == '0.5 * sum(active_nonnegative_margin_weights)**2; intercept unpenalized', 'fixed objective family')
        extra = EXTRA_FIT_AUDIT(fit, data, records, canonical) if EXTRA_FIT_AUDIT else None
        fits[path] = fit; fit_checks.append(dict(fold=fold, model=model, objective=loss + penalty, projected_KKT=rho, masses=mass.tolist(), numerical_history_audit=extra))
    print(json.dumps(dict(stage='fits_audited_without_refitting', fits=len(fits))), flush=True)
    indices = {(r['id'], r['method']): r for r in complete['records']}
    wanted = {(i, m) for i in records for m in METHODS}
    require(len(indices) == len(complete['records']) == 8976 and indices.keys() == wanted, 'all 8976 predictions')
    rows = read(STUDY / 'evaluation/per_record.json'); actual = {(r['id'], r['method']): r for r in rows}
    require(len(actual) == len(rows) == 8976 and actual.keys() == wanted, 'all 8976 metric rows')
    for number, (ident, record) in enumerate(records.items(), 1):
        d = data[ident]; index = np.arange(len(d['times'])); a, b = d['a'], d['b']; disagree = a != b
        original = evaluate_intervals(d['reference'], old_audit.intervals(d['times'], a, record['duration']), record['duration'])
        compare(original, d['prior_metrics']['joint_model'], f'original full metric:{ident}', atol=1e-9)
        oldfit = record['previous_predictions']['E_plus_P']['fit']; beta = np.array(read(ROOT / oldfit)['beta'])
        logits = beta[0] * d['e'] + beta[1] * d['p']
        odds = logits[index, b] - logits[index, a]
        restricted = np.where((odds > 0) | ((odds == 0) & (b < a)), b, a)
        full = logits.argmax(axis=1)
        with np.load(ROOT / record['previous_predictions']['E_plus_P']['archive'], allow_pickle=False) as z: require(np.array_equal(full, z['path']), 'original n13 full readout')
        local = []
        for method in METHODS:
            entry = indices[ident, method]; fold = record['fold'] if record['role'] == 'real_oof' else 'all_real'
            fitpath = rel(STUDY / 'fits' / f'{fold}_{method}.json') if method in LEARNERS else oldfit if method in ('n13_full', 'n13_restricted') else None
            require(entry['fit'] == fitpath and entry['fold'] == fold and entry['event_count'] == len(a), 'record has own excluded-group model')
            require(entry['archive'] == rel(STUDY / 'predictions' / ident / f'{method}.npz') and entry['intervals'] == rel(STUDY / 'predictions' / ident / f'{method}.csv'), 'owned output paths')
            score = None
            if method in LEARNERS:
                theta = np.array(fits[fitpath]['coefficients'])
                score = theta[0] - theta[1] * d['margins'][:, 0] + theta[2] * d['margins'][:, 1]
                path = np.where(disagree & (score > 0), b, a)
            elif method == 'n13_restricted': path, score = restricted, odds
            else: path = {'raw_E': a, 'raw_P': b, 'n13_full': full}[method]
            keys = {'times', 'path'}
            if score is not None: keys |= {'score', 'log_choose_E', 'log_choose_P', 'score_exact_tie', 'disagreement_exact_tie'}
            if method == 'n13_restricted': keys.add('pair_tie_differs_from_E_priority')
            with np.load(ROOT / entry['archive'], allow_pickle=False) as z:
                require(set(z.files) == keys and np.array_equal(z['times'], d['times']) and np.array_equal(z['path'], path), 'complete saved path archive')
                if score is not None:
                    require(np.array_equal(z['score'], score), 'exact decision score operations')
                    array_compare(z['log_choose_E'], -softplus(score), f'binary_logprob:{ident}:{method}:E')
                    array_compare(z['log_choose_P'], -softplus(-score), f'binary_logprob:{ident}:{method}:P')
                    require(np.array_equal(z['score_exact_tie'], score == 0) and np.array_equal(z['disagreement_exact_tie'], disagree & (score == 0)), 'all exact ties')
                    if method == 'n13_restricted': require(np.array_equal(z['pair_tie_differs_from_E_priority'], disagree & (score == 0) & (b < a)), 'restricted class index ties')
            require(entry['all_exact_score_ties'] == (int(np.count_nonzero(score == 0)) if score is not None else None), 'all tie count')
            require(entry['disagreement_exact_ties'] == (int(np.count_nonzero(disagree & (score == 0))) if score is not None else None), 'disagreement tie count')
            require(entry['restricted_ties_differing_from_E_priority'] == (int(np.count_nonzero(disagree & (score == 0) & (b < a))) if method == 'n13_restricted' else None), 'control tie difference count')
            timed = old_audit.intervals(d['times'], path, record['duration'])
            compare(read_intervals(ROOT / entry['intervals']), timed, f'full intervals:{ident}:{method}')
            metric = evaluate_intervals(d['reference'], timed, record['duration'])
            if method in ('raw_E', 'raw_P', 'n13_full'): compare(metric, d['prior_metrics'][{'raw_E': 'joint_model', 'raw_P': 'P_only', 'n13_full': 'E_plus_P'}[method]], 'unchanged complete existing metrics', atol=1e-9)
            correct = float(d['target'][index, path].sum()); compare(correct, metric['correct_seconds'], 'N prefix correctness', atol=1e-9)
            nll = float(np.sum(d['pair'][:, 0] * softplus(score) + d['pair'][:, 1] * softplus(-score))) if score is not None else None
            C = float(d['pair'].sum()); outside = d['target'].copy(); outside[index, a] = 0.; outside[index, b] = 0.
            identity = {k: record[k] for k in ('id', 'dataset', 'population', 'source_group', 'role', 'fold', 'fit_group', 'channel', 'piece_id', 'tempo')}
            expected = dict(**identity, method=method, evaluation_group=record['fit_group'] or 'constructed:' + record['fingering_group'],
                event_count=record['event_count'], event_support_seconds=d['event_support_seconds'], prefix_seconds=d['prefix_seconds'], prefix_support_seconds=d['prefix_support_seconds'],
                event_correct_seconds=correct, event_supported_accuracy=ratio(correct, d['event_support_seconds']), ce_numerator=None,
                prediction=entry, metrics=metric, original=original, disagreement_cells=int(np.count_nonzero(disagree)),
                disagreement_full_support_seconds=float(d['target'][disagree].sum()), disagreement_candidate_support_seconds=C,
                disagreement_both_wrong_support_seconds=float(outside[disagree].sum()), disagreement_correct_seconds=float(d['target'][index, path][disagree].sum()),
                conditional_binary_ce_numerator=nll, conditional_binary_ce=ratio(nll, C) if nll is not None else None,
                **old_audit.metric_difference(original, metric))
            compare(actual[ident, method], expected, f'complete metrics and identities:{ident}:{method}', atol=1e-9); local.append(expected)
        compare(read(STUDY / 'evaluation/records' / f'{ident}.json'), local, f'local metric copy:{ident}', atol=1e-9)
        if number % 200 == 0: print(json.dumps(dict(stage='all_predictions_and_identities', records=number)), flush=True)
    pools = defaultdict(list)
    for row in rows:
        for key in (('population', row['population'], row['method']), ('source_group', row['evaluation_group'], row['method']),
                    (('dataset', row['dataset'], row['method']) if row['role'] == 'real_oof' else ('constructed', 'all', row['method']))): pools[key].append(row)
    report = read(STUDY / 'evaluation/summaries.json')
    require(report['primary'] == 'both' and report['model_selection_performed'] is False and len(report['rows']) == len(pools), 'all predefined summaries')
    for saved in report['rows']:
        key = saved['level'], saved['name'], saved['method']; require(key in pools, 'summary key exactly once')
        compare(saved, dict(level=key[0], name=key[1], method=key[2], **aggregate(pools.pop(key))), f'independent group and conditional summary:{key}', atol=1e-9)
    require(not pools and evaluated['records'] == 1122 and evaluated['method_rows'] == 8976 and evaluated['zero_full_support_records'] == 26, 'complete evaluation counts')
    process = {stage: process_timer(stage) for stage in ('prepare', 'fit_predict', 'evaluate')}
    costs = complete['costs']; eval_cost = evaluated['costs']
    walls = dict(prepare=frozen['internal_seconds_before_freeze_write'], fit_predict=costs['internal_seconds_before_marker_write'], evaluate=eval_cost['internal_seconds_before_marker_write'])
    for stage in walls: require(0 < walls[stage] <= process[stage]['wall_seconds'] + .02, 'stage timer containment')
    loads = costs['shared_fold_loads']; require(len(loads) == 6 and {r['fold'] for r in loads} == {0, 1, 2, 3, 4, 'all_real'}, 'six shared training loads')
    phase = dict(shared_training_load=sum(r['shared_training_load_seconds'] for r in loads), optimization=sum(r['fit_seconds'] for r in fits.values()),
        output_write=sum(r['write_seconds'] for r in complete['records']), output_hash=sum(r['hash_seconds'] for r in complete['records']))
    phase.update({k: costs[k] for k in ('precheck_seconds', 'postcheck_seconds', 'prediction_input_read_seconds', 'prediction_seconds', 'fit_report_write_seconds', 'fit_report_hash_seconds')})
    require(all(np.isfinite(v) and v >= 0 for v in phase.values()) and sum(phase.values()) <= walls['fit_predict'], 'nonoverlapping prediction costs')
    eval_phases = {k: v for k, v in eval_cost.items() if k.endswith('_seconds')}
    require(all(np.isfinite(v) and v >= 0 for v in eval_phases.values()) and sum(eval_phases.values()) <= walls['evaluate'], 'nonoverlapping evaluation costs')
    for name, digest in list(helpers.INPUTS.items()): require(sha(ROOT / name) == digest, f'unchanged during audit:{name}')
    primary = [{k: r[k] for k in ('name', 'correct_seconds_delta', 'stable_switches_delta', 'labelled_identity_lost', 'timing_identity_lost', 'strong_output_criterion')} for r in report['rows'] if r['level'] == 'dataset' and r['method'] == 'both']
    return dict(status='passed', freeze_sha256=freeze_hash, records=1122, real_records=418, constructions=704, groups=145, events=43052,
        zero_full_support_records=26, fits_without_refitting=fit_checks, predictions=8976, evaluation_rows=8976, summary_rows=len(report['rows']), recovery=recovery,
        maximum_absolute_numeric_differences=dict(helpers.MAX), checked=dict(helpers.CHECKS), input_files=len(helpers.INPUTS),
        primary_dataset_results_verified=primary, primary_process_costs=process, internal_walls=walls, fit_predict_costs_counted_once=phase,
        recorded_failed_fit_artifacts=0, recorded_primary_stage_exit_failures=0,
        scope='All source bindings, group folds, full-cell targets, original 24 objectives and gradients, free-intercept KKT, every prediction/control/tie, complete identity traces, both risk denominators and all group summaries. No optimization or new feature extraction.',
        limitations=['The central interval matcher and previous independent audit helpers are reused.', 'Own-heldout-group exclusion is verified; OOF is not a globally reference-blind process.', 'All material remains exposed; reference disputes are not adjudicated.'])


def main():
    OUT.mkdir(exist_ok=False); started = time.perf_counter()
    for path in (__file__, AUDIT_SOURCE, old_audit.__file__, helpers.__file__): track(path)
    try:
        with threadpool_limits(limits=1): result = audit()
        result.update(audit_source_sha256=sha(AUDIT_SOURCE), audit_internal_seconds_before_output=time.perf_counter() - started,
            audit_peak_rss_kib_before_output=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        save('inputs.json', helpers.INPUTS); save('run.json', result)
        print(json.dumps(result, sort_keys=True), flush=True)
    except BaseException as error:
        save('inputs_before_failure.json', helpers.INPUTS)
        save('failure.json', dict(status='failed', error=repr(error), traceback=traceback.format_exc(), elapsed_seconds=time.perf_counter() - started,
            audit_source_sha256=sha(AUDIT_SOURCE), checked=dict(helpers.CHECKS), maximum_absolute_numeric_differences=dict(helpers.MAX)))
        raise


if __name__ == '__main__':
    main()
