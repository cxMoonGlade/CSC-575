"""One fixed comparison of a neural sequence model and a projection transition term."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import importlib.metadata
from pathlib import Path
import shutil
import time

import numpy as np
from scipy.optimize import minimize

from edge_reliability import Inputs, digest, path_of, read, relative, require, save
from structured_sequence_kernel import partition, expected_features

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASE = ROOT / 'results/whole_change'
DEFAULT = BASE / 'structured_sequence'
PROTOCOL = HERE / 'structured_sequence_protocol.md'
METHODS = ('E_sequence', 'E_P_sequence')
OPTIONS = dict(ftol=1e-12, gtol=1e-8, maxiter=1000)
EPS = 1e-9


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


def source_paths():
    return [Path(__file__), HERE/'structured_sequence_kernel.py', HERE/'edge_reliability.py', PROTOCOL,
            HERE/'structured_sequence_output.py', ROOT/'tests/test_structured_sequence_output.py',
            ROOT/'tests/test_structured_sequence.py', ROOT/'tests/test_structured_sequence_kernel.py',
            ROOT/'tests/test_structured_sequence_independent.py']


def prepare(study):
    require(not study.exists(), 'A new study directory is required')
    sources = {relative(p): digest(p) for p in source_paths()}
    test_path = HERE/'structured_sequence_pre_execution_tests.json'
    test_record = read(test_path)
    require(test_record['status'] == 'passed' and test_record['sources_unchanged']
            and test_record['sources'] == sources, 'Formal tests bound to these exact sources')
    inputs = Inputs()
    process = inputs.document(BASE/'edge_reliability_audit_process_binding.json')
    require(process['status'] == 'passed', 'Completed upstream audit process')
    audit_path = BASE/'edge_reliability_audit/run.json'
    audit = inputs.document(audit_path, process['artifacts'][relative(audit_path)])
    require(audit['status'] == 'passed', 'Upstream audit PASS')
    prior = inputs.document(BASE/'edge_reliability/freeze.json', audit['study_freeze_sha256'])
    manifest = inputs.document(BASE/'edge_reliability/manifest.json', prior['manifest_sha256'])
    grouped_audit = inputs.document(BASE/'grouped_identity_audit/run.json',
                                   prior['inputs'][relative(BASE/'grouped_identity_audit/run.json')])
    require(grouped_audit['status'] == 'passed', 'Audited cell occupancy')
    grouped_ledger = inputs.document(BASE/'grouped_identity_audit/inputs.json',
                                    prior['inputs'][relative(BASE/'grouped_identity_audit/inputs.json')])
    grouped_freeze = inputs.document(BASE/'grouped_identity/freeze.json', grouped_audit['freeze_sha256'])
    for name, sha in grouped_freeze['sources'].items():
        inputs.track(path_of(name), sha)
    gp = BASE/'grouped_identity/manifest.json'
    require(grouped_freeze['inputs'][relative(gp)] == grouped_ledger[relative(gp)], 'Audited fold manifest')
    grouped = inputs.document(gp, grouped_ledger[relative(gp)])
    old = {r['id']: r for r in grouped['records'] if r['role'] == 'real_oof'}
    require(set(old) == {r['id'] for r in manifest['records']}, 'Identical 418-record inventory')
    records = []
    for original in manifest['records']:
        row = dict(original)
        g = old[row['id']]
        for key in ('id', 'dataset', 'fit_group', 'source_group', 'event_count', 'duration', 'audio_sha256', 'evidence_sha256'):
            require(row[key] == g[key], 'Exact source and event ownership: '+key)
        row.update({k: g[k] for k in ('fold', 'target', 'reference', 'prefix_seconds', 'prefix_support_seconds',
                                     'event_support_seconds', 'full_support_seconds', 'zero_support_cells', 'mixed_cells')})
        for key in ('n11_acoustic', 'n12_archive'):
            inputs.track(path_of(row[key]), prior['inputs'][row[key]])
        for key in ('target', 'reference'):
            require(grouped_freeze['inputs'][row[key]] == grouped_ledger[row[key]], 'Target producer/audit agreement')
            inputs.track(path_of(row[key]), grouped_ledger[row[key]])
        records.append(row)
    groups = grouped['groups']
    require(len(records) == 418 and len(groups) == 145 and {g['fold'] for g in groups} == set(range(5)), 'Fixed natural scope')
    study.mkdir(parents=True)
    save(study/'manifest.json', dict(records=records, groups=groups, methods=METHODS, fits=10,
                                    scope='Exposed original five-fold groups; no new confirmation.'))
    for p in source_paths():
        dest = study/'source_snapshot'/relative(p)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, dest)
    save(study/'freeze.json', dict(schema='structured_sequence_v1', sources=sources, inputs=inputs.hashes,
                                  manifest_sha256=digest(study/'manifest.json'),
                                  test_record={relative(test_path): digest(test_path)},
                                  versions={k: importlib.metadata.version(k) for k in ('numpy','scipy','numba','llvmlite')},
                                  input_bytes_hashed=inputs.bytes, input_hash_seconds_nested=inputs.seconds))
    return dict(records=len(records), groups=len(groups), fits=10)


def check(study):
    frozen = read(study/'freeze.json')
    for section in ('sources', 'inputs'):
        for name, sha in frozen[section].items():
            require(digest(path_of(name)) == sha, 'Frozen '+section+': '+name)
    for name, sha in frozen['test_record'].items():
        require(digest(path_of(name)) == sha, 'Formal pre-execution test record')
    for name, sha in frozen['sources'].items():
        require(digest(study/'source_snapshot'/name) == sha, 'Source snapshot')
    for name, version in frozen['versions'].items():
        require(importlib.metadata.version(name) == version, 'Numerical version: '+name)
    require(digest(study/'manifest.json') == frozen['manifest_sha256'], 'Manifest unchanged')
    return read(study/'manifest.json'), frozen


def marker(study, name, files, **extra):
    save(study/(name+'_complete.json'), dict(status='complete', freeze_sha256=digest(study/'freeze.json'),
         artifacts={relative(p): digest(p) for p in files}, **extra))


def verify_marker(study, name):
    m = read(study/(name+'_complete.json'))
    require(m['status'] == 'complete' and m['freeze_sha256'] == digest(study/'freeze.json'), 'Completed '+name)
    for p, sha in m['artifacts'].items():
        require(digest(path_of(p)) == sha, name+' artifact')
    manifest = read(study/'manifest.json')
    records = manifest['records']
    expected, folder = None, None
    if name in ('observation', 'target'):
        folder = study/('observations' if name == 'observation' else 'targets')
        expected = {relative(folder/(r['id']+'.npz')) for r in records} | {relative(folder/'inventory.json')}
    elif name == 'prediction':
        folder = study/'predictions'
        expected = {relative(folder/method/(r['id']+'.npz')) for r in records for method in METHODS}
        expected |= {relative(folder/f'fold_{fold}_{method}.json') for fold in range(5) for method in METHODS}
        require(m['fits'] == 10 and m['output_paths'] == 2*len(records), 'Complete fits and paths')
        for fold in range(5):
            train = [r for r in records if r['fold'] != fold]
            heldout = [r for r in records if r['fold'] == fold]
            for method in METHODS:
                fit = read(folder/f'fold_{fold}_{method}.json')
                theta, gradient = np.asarray(fit['theta']), np.asarray(fit['gradient_active'])
                size = 2 if method == METHODS[0] else 3
                require(theta.shape == (3,) and gradient.shape == (size,) and np.isfinite(theta).all()
                        and np.isfinite(gradient).all() and theta[0] >= 0 and theta[2] >= 0
                        and (method == METHODS[1] or theta[2] == 0), 'Finite permitted model')
                projected = theta[:size] - gradient
                projected[0] = max(0., projected[0])
                if size == 3:
                    projected[2] = max(0., projected[2])
                residual = float(np.max(np.abs(theta[:size] - projected)))
                require(fit['accepted'] and fit['success'] and np.isfinite(fit['objective'])
                        and residual <= 1e-6 and residual == fit['projected_gradient_inf'], 'All fits passed numerical gate')
                require(fit['fold'] == fold and fit['method'] == method and fit['options'] == OPTIONS
                        and fit['training_records'] == [r['id'] for r in train]
                        and fit['heldout_records'] == [r['id'] for r in heldout]
                        and fit['training_groups'] == sorted({r['fit_group'] for r in train})
                        and np.isfinite(fit['center']['mean']) and 0 <= fit['center']['mean'] <= 1,
                        'Every path uses its own excluded-fold model')
    elif name == 'evaluation':
        folder = study/'evaluation'
        expected = {relative(folder/p) for p in ('records.json','summary.json')}
    if expected is not None:
        require(set(m['artifacts']) == expected and {relative(p) for p in folder.rglob('*') if p.is_file()} == expected,
                'Exact complete '+name+' artifact inventory')
    prior_stage = dict(target='observation', prediction='target', evaluation='prediction').get(name)
    if prior_stage:
        require(m[prior_stage+'_complete_sha256'] == digest(study/(prior_stage+'_complete.json')), 'Stage generation linkage')
    return m


def observe(study):
    manifest, _ = check(study)
    output = study/'observations'
    output.mkdir(exist_ok=False)
    files, rows = [], []
    for r in manifest['records']:
        with np.load(path_of(r['n12_archive']), allow_pickle=False) as a:
            times, neural, original = (a[k].copy() for k in ('times', 'neural', 'path'))
        acoustic = read(path_of(r['n11_acoustic']))
        require(acoustic['own_grid'] and acoustic['grid_id'] == acoustic['measured_audio_id'] == r['id']
                and np.array_equal(times, acoustic['times']), 'Own native acoustic grid')
        rank = np.array([np.nan if v is None else v for v in acoustic['signals']['projected_full']['rank']], float)
        require(neural.shape == (len(times), 24) and rank.shape == (max(len(times)-1, 0),)
                and np.isfinite(neural).all() and np.all((rank[np.isfinite(rank)] >= 0) & (rank[np.isfinite(rank)] <= 1)), 'Fixed scores')
        p = output/(r['id']+'.npz')
        np.savez_compressed(p, times=times, neural=neural, original=original, rank=rank)
        files.append(p)
        rows.append(dict(id=r['id'], event_count=len(times), finite_rank_edges=int(np.isfinite(rank).sum()),
                         missing_rank_edges=int((~np.isfinite(rank)).sum())))
    inventory = output/'inventory.json'
    save(inventory, dict(records=rows, reference_contents_read=False))
    marker(study, 'observation', [*files, inventory], reference_contents_read=False)
    return dict(records=len(rows), missing_rank_edges=sum(r['missing_rank_edges'] for r in rows))


def attach(study):
    manifest, _ = check(study)
    verify_marker(study, 'observation')
    output = study/'targets'
    output.mkdir(exist_ok=False)
    files, rows = [], []
    for r in manifest['records']:
        with np.load(path_of(r['target']), allow_pickle=False) as a:
            target = a['target_seconds'].copy()
        require(target.shape == (r['event_count'], 24) and np.isfinite(target).all() and np.all(target >= 0), 'Audited occupancy')
        support = target.sum(axis=1)
        q = np.divide(target, support[:, None], out=np.zeros_like(target), where=support[:, None] > 0)
        spans = blocks(support)
        p = output/(r['id']+'.npz')
        np.savez_compressed(p, target_seconds=target, q=q, blocks=np.array(spans, int).reshape(-1, 2))
        files.append(p)
        rows.append(dict(id=r['id'], group=r['fit_group'], dataset=r['dataset'], fold=r['fold'],
                         positive_cells=int((support > 0).sum()), empty_cells=int((support == 0).sum()),
                         partial_support_cells=int(np.count_nonzero((support > 0) & (support < np.diff(np.r_[
                             read(path_of(r['n11_acoustic']))['times'], r['duration']]) - 1e-9))),
                         blocks=len(spans), support_seconds=float(support.sum()),
                         prefix_support_seconds=r['prefix_support_seconds']))
    group_counts = {g['group']: sum(r['positive_cells'] for r in rows if r['group'] == g['group']) for g in manifest['groups']}
    inventory = output/'inventory.json'
    save(inventory, dict(records=rows, positive_cells_by_group=group_counts,
                        zero_groups=[g for g, n in group_counts.items() if n == 0]))
    marker(study, 'target', [*files, inventory], observation_complete_sha256=digest(study/'observation_complete.json'))
    return dict(records=len(rows), positive_cells=sum(r['positive_cells'] for r in rows),
                blocks=sum(r['blocks'] for r in rows), zero_groups=sum(n == 0 for n in group_counts.values()))


def load_item(study, r, with_target):
    with np.load(study/'observations'/(r['id']+'.npz'), allow_pickle=False) as a:
        item = {k: a[k].copy() for k in a.files}
    item.update(id=r['id'], group=r['fit_group'])
    if with_target:
        with np.load(study/'targets'/(r['id']+'.npz'), allow_pickle=False) as a:
            item['q'], item['blocks'] = a['q'].copy(), a['blocks'].tolist()
    return item


def fit_predict(study):
    manifest, _ = check(study)
    verify_marker(study, 'observation')
    verify_marker(study, 'target')
    output = study/'predictions'
    output.mkdir(exist_ok=False)
    counts = read(study/'targets/inventory.json')['positive_cells_by_group']
    files = []
    warmup = time.perf_counter()
    partition(np.zeros((2, 24)), np.zeros(1), np.zeros(3))
    warmup = time.perf_counter() - warmup
    for fold in range(5):
        train = [r for r in manifest['records'] if r['fold'] != fold]
        heldout = [r for r in manifest['records'] if r['fold'] == fold]
        require({r['fit_group'] for r in train}.isdisjoint(r['fit_group'] for r in heldout), 'Whole groups held out')
        items = [load_item(study, r, True) for r in train]
        center = training_mean(items, counts)
        training = make_training(items, counts, center['mean'])
        for method in METHODS:
            try:
                report = fit_one(training, method)
            except Exception as error:
                p = output/f'fold_{fold}_{method}.json'
                save(p, dict(accepted=False, fold=fold, method=method, exception_type=type(error).__name__,
                             exception_message=str(error), center=center))
                save(study/'fit_failure.json', dict(fold=fold, method=method, report=relative(p),
                     reason='First optimizer/objective exception retained; no completion marker or heldout evaluation.'))
                raise
            report.update(fold=fold, center=center, training_groups=sorted({r['fit_group'] for r in train}),
                          training_records=[r['id'] for r in train], heldout_records=[r['id'] for r in heldout])
            p = output/f'fold_{fold}_{method}.json'
            save(p, report)
            files.append(p)
            if not report['accepted']:
                save(study/'fit_failure.json', dict(fold=fold, method=method, report=relative(p),
                    reason='First numerical failure retained; no complete prediction marker or heldout evaluation.'))
                raise RuntimeError('Fixed fit did not meet its numerical acceptance rule')
            for r in heldout:
                item = load_item(study, r, False)
                path = max_path(item['neural'], centered_rank(item['rank'], center['mean']), report['theta'])
                dest = output/method/(r['id']+'.npz')
                dest.parent.mkdir(exist_ok=True)
                np.savez_compressed(dest, times=item['times'], path=path, theta=report['theta'])
                files.append(dest)
    marker(study, 'prediction', files, fits=10, output_paths=836, jit_warmup_seconds=warmup,
           target_complete_sha256=digest(study/'target_complete.json'), heldout_outcomes_read=False)
    return dict(fits=10, output_paths=836, jit_warmup_seconds=warmup)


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


def evaluate(study):
    manifest, _ = check(study)
    verify_marker(study, 'observation')
    verify_marker(study, 'target')
    verify_marker(study, 'prediction')
    output = study/'evaluation'
    output.mkdir(exist_ok=False)
    rows = []
    for r in manifest['records']:
        item = load_item(study, r, True)
        n = sum(hi-lo for lo, hi in item['blocks'])
        for method in METHODS:
            fit = read(study/'predictions'/f"fold_{r['fold']}_{method}.json")
            require(r['id'] in fit['heldout_records'] and r['id'] not in fit['training_records'], 'Own excluded-group fit')
            theta = np.array(fit['theta'])
            loss = 0.
            for lo, hi in item['blocks']:
                e, x = item['neural'][lo:hi], centered_rank(item['rank'][lo:hi-1], fit['center']['mean'])
                z, _ = partition(e, x, theta)
                loss += z - float(theta @ expected_features(e, x, item['q'][lo:hi]))
            rows.append(dict(id=r['id'], group=r['fit_group'], dataset=r['dataset'], fold=r['fold'], method=method,
                             positive_cells=n, block_nll=loss, nll_per_positive_cell=loss/n if n else None))
    save(output/'records.json', rows)
    summary = summarize(rows, manifest['groups'])
    save(output/'summary.json', summary)
    marker(study, 'evaluation', [output/'records.json', output/'summary.json'],
           prediction_complete_sha256=digest(study/'prediction_complete.json'),
           primary_passes=summary['primary_passes'], complete_output_effect_metrics_computed=False)
    return dict(primary_passes=summary['primary_passes'], datasets=[{k:v for k,v in d.items() if k != 'omissions'} for d in summary['datasets']])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=('prepare','observe','attach','fit','evaluate'))
    parser.add_argument('--study', type=Path, default=DEFAULT)
    args = parser.parse_args()
    result = dict(prepare=prepare, observe=observe, attach=attach, fit=fit_predict, evaluate=evaluate)[args.stage](args.study)
    print(result)


if __name__ == '__main__':
    main()
