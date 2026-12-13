"""Complete-output scoring, accessible only after the fixed loss criterion passes."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PRIOR = HERE.parent / 'whole_change_2026-12-06'
sys.path[:0] = [str(ROOT), str(HERE), str(PRIOR)]

import structured_sequence as sequence
from chordrec.complement_decode import path_intervals
from chordrec.strum_metrics import evaluate_intervals
from third_state_exposed import compare_metrics

ORIGINAL = 'joint_model'
TOTALS = ('correct_seconds', 'scoreable_seconds', 'stable_seconds', 'stable_switches',
          'change_matches', 'change_reference_count', 'boundary_matches', 'boundary_reference_count')


def gate(study):
    """Check bound generations and conditional success before reading references."""
    manifest, frozen = sequence.check(study)
    marks = {name: sequence.verify_marker(study, name)
             for name in ('observation', 'target', 'prediction', 'evaluation')}
    for child, parent in (('target', 'observation'), ('prediction', 'target'), ('evaluation', 'prediction')):
        sequence.require(marks[child][parent+'_complete_sha256'] ==
                         sequence.digest(study/(parent+'_complete.json')), 'Stage generation chain')
    sequence.require(marks['evaluation']['primary_passes'] is True,
                     'Conditional primary criterion did not pass; full-output scoring is forbidden')
    records = manifest['records']
    expected = {
        'observation': [study/'observations'/(r['id']+'.npz') for r in records] + [study/'observations/inventory.json'],
        'target': [study/'targets'/(r['id']+'.npz') for r in records] + [study/'targets/inventory.json'],
        'prediction': [study/'predictions'/m/(r['id']+'.npz') for r in records for m in sequence.METHODS]
                      + [study/'predictions'/f'fold_{f}_{m}.json'
                         for f in sorted({r['fold'] for r in records}) for m in sequence.METHODS],
        'evaluation': [study/'evaluation/records.json', study/'evaluation/summary.json'],
    }
    for name, files in expected.items():
        sequence.require(set(marks[name]['artifacts']) == {sequence.relative(p) for p in files},
                         'Complete '+name+' artifact inventory')
    sequence.require(marks['prediction']['fits'] == manifest['fits']
                     and marks['prediction']['output_paths'] == len(records)*len(sequence.METHODS),
                     'Complete fit and prediction counts')
    summary = sequence.read(study/'evaluation/summary.json')
    sequence.require(summary['primary_passes'] is True, 'Bound conditional summary did not pass')
    return manifest, frozen


def validated_paths(study, manifest):
    """Reproduce every saved full-record path before calling a metric function."""
    records, fits, output = manifest['records'], {}, {}
    for r in records:
        item = sequence.load_item(study, r, False)
        sequence.require(np.array_equal(item['original'], np.argmax(item['neural'], axis=1)),
                         'Original E argmax path')
        paths = {ORIGINAL: item['original']}
        for method in sequence.METHODS:
            key = (r['fold'], method)
            if key not in fits:
                fit = sequence.read(study/'predictions'/f'fold_{r["fold"]}_{method}.json')
                training = [v for v in records if v['fold'] != r['fold']]
                heldout = [v for v in records if v['fold'] == r['fold']]
                sequence.require(fit['fold'] == r['fold'] and fit['method'] == method
                    and sorted(fit['training_records']) == sorted(v['id'] for v in training)
                    and sorted(fit['heldout_records']) == sorted(v['id'] for v in heldout)
                    and fit['training_groups'] == sorted({v['fit_group'] for v in training})
                    and set(fit['training_groups']).isdisjoint(v['fit_group'] for v in heldout),
                    'Own source group excluded from fit')
                theta = np.asarray(fit['theta'], float)
                sequence.require(theta.shape == (3,) and np.isfinite(theta).all()
                    and theta[0] >= 0 and theta[2] >= 0
                    and (method != sequence.METHODS[0] or theta[2] == 0)
                    and fit['accepted'] is True and fit['success'] is True
                    and fit['options'] == sequence.OPTIONS
                    and np.isfinite([fit['objective'], *fit['gradient_active'], fit['center']['mean']]).all()
                    and 0 <= fit['projected_gradient_inf'] <= 1e-6, 'Accepted fixed fit certificate')
                fits[key] = fit
            fit = fits[key]
            with np.load(study/'predictions'/method/(r['id']+'.npz'), allow_pickle=False) as a:
                path = a['path'].copy()
                expected = sequence.max_path(item['neural'], sequence.centered_rank(item['rank'], fit['center']['mean']), fit['theta'])
                sequence.require(path.dtype.kind in 'iu' and np.array_equal(path, expected)
                    and np.array_equal(a['theta'], fit['theta']) and np.array_equal(a['times'], item['times']),
                    'Saved full path differs from its held-out fit')
                paths[method] = path
        output[r['id']] = (item['times'], paths)
    return output


def verify_original(current, prior):
    for key in TOTALS:
        sequence.require(np.isclose(current[key], prior[key], rtol=0, atol=1e-9), 'Inherited original metric: '+key)
    for left, right in ((prior, current), (current, prior)):
        trace = compare_metrics(left, right)
        sequence.require(not trace['labelled_trace']['lost'] and not trace['timing_trace']['lost'],
                         'Inherited original matched reference identities')


def aggregate(rows):
    totals = {k: sum(r['metrics'][k] for r in rows) for k in TOTALS}
    original = {k: sum(r['original'][k] for r in rows) for k in TOTALS}
    traces = {f'{kind}_identity_{op}': sum(len(r[kind+'_trace'][op]) for r in rows)
              for kind in ('labelled', 'timing') for op in ('lost', 'new', 'reassigned')}
    return dict(records=len(rows), groups=len({r['group'] for r in rows}), **totals, original=original,
        duration_accuracy=totals['correct_seconds']/totals['scoreable_seconds'] if totals['scoreable_seconds'] else None,
        zero_support_records=sum(r['metrics']['scoreable_seconds'] == 0 for r in rows), **traces,
        correct_seconds_delta=totals['correct_seconds']-original['correct_seconds'],
        stable_switches_delta=totals['stable_switches']-original['stable_switches'],
        files_losing_labelled_ids=[r['id'] for r in rows if r['labelled_trace']['lost']],
        files_losing_timing_ids=[r['id'] for r in rows if r['timing_trace']['lost']],
        strong_output_criterion=bool(totals['scoreable_seconds'] > 0
            and totals['stable_switches'] < original['stable_switches']
            and totals['correct_seconds'] >= original['correct_seconds']-1e-9
            and traces['labelled_identity_lost'] == traces['timing_identity_lost'] == 0))


def summaries(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[('dataset', row['dataset'], row['method'])].append(row)
        grouped[('source_group', row['group'], row['method'])].append(row)
    result = [dict(level=level, name=name, method=method, **aggregate(members))
              for (level, name, method), members in sorted(grouped.items())]
    passes = {m: all(any(r['level'] == 'dataset' and r['name'] == d and r['method'] == m
                        and r['strong_output_criterion'] for r in result) for d in ('klangio', 'idmt'))
              for m in sequence.METHODS}
    return dict(rows=result, complete_goal_by_method=passes,
                joint_candidate_passes=passes[sequence.METHODS[1]],
                control_cannot_rescue_candidate=True)


def evaluate(study):
    started = time.perf_counter()
    manifest, _ = gate(study)
    paths = validated_paths(study, manifest)
    validation_seconds = time.perf_counter()-started
    destination = study/'full_output'
    destination.mkdir(exist_ok=False)
    rows, files = [], []
    read_seconds = scoring_seconds = writing_seconds = 0.
    for record in manifest['records']:
        tick = time.perf_counter()
        document = sequence.read(sequence.path_of(record['reference']))
        sequence.require(document['id'] == record['id'], 'Reference record identity')
        times, predicted = paths[record['id']]
        intervals = {m: path_intervals(times, p, record['duration']) for m, p in predicted.items()}
        read_seconds += time.perf_counter()-tick
        tick = time.perf_counter()
        original = evaluate_intervals(document['reference'], intervals[ORIGINAL], record['duration'],
                                      tolerance=.1, stable_margin=.1)
        verify_original(original, document['old_joint_metrics'])
        local = []
        for method in (ORIGINAL, *sequence.METHODS):
            metric = original if method == ORIGINAL else evaluate_intervals(
                document['reference'], intervals[method], record['duration'], tolerance=.1, stable_margin=.1)
            local.append(dict(id=record['id'], dataset=record['dataset'], group=record['fit_group'],
                fold=record['fold'], method=method, intervals=intervals[method], metrics=metric,
                original=original, **compare_metrics(original, metric)))
        scoring_seconds += time.perf_counter()-tick
        tick = time.perf_counter()
        p = destination/'records'/(record['id']+'.json')
        sequence.save(p, local)
        files.append(p)
        rows.extend(local)
        writing_seconds += time.perf_counter()-tick
    report = summaries(rows)
    p = destination/'summary.json'
    sequence.save(p, report)
    files.append(p)
    # Recheck the frozen inputs and complete conditional generation before completion.
    gate(study)
    costs = destination/'costs.json'
    sequence.save(costs, dict(validation_seconds_nested=validation_seconds,
        reference_read_seconds_nested=read_seconds, scoring_seconds_nested=scoring_seconds,
        record_write_seconds_nested=writing_seconds,
        internal_seconds_before_marker=time.perf_counter()-started,
        scope='Cached complete-output evaluation only; external process time is recorded separately.'))
    files.append(costs)
    sequence.marker(study, 'full_output', files,
        evaluation_complete_sha256=sequence.digest(study/'evaluation_complete.json'),
        prediction_complete_sha256=sequence.digest(study/'prediction_complete.json'),
        records=len(manifest['records']), method_rows=len(rows),
        joint_candidate_passes=report['joint_candidate_passes'])
    return dict(records=len(manifest['records']), method_rows=len(rows),
                complete_goal_by_method=report['complete_goal_by_method'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--study', type=Path, default=sequence.DEFAULT)
    print(evaluate(parser.parse_args().study))
