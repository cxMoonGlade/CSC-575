"""Summarize the declared onset-mechanism contrasts and verify saved outputs."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np

from .run import read_intervals, save_csv, save_json
from .strum_analysis import bootstrap_accuracy, common_boundaries
from .strum_metrics import evaluate_intervals
from .strum_study import ROOT, file_hash, pooled_metrics

METRICS = ('duration_accuracy', 'stable_switches_per_minute', 'change_precision',
           'change_recall', 'change_f1', 'change_mae_seconds',
           'change_mean_signed_error_seconds')
SOURCES = ('simple', 'learned')
TIMING_METHODS = ('constant_shift', 'snap_simple', 'snap_learned')


def declared_contrasts():
    """List comparisons without selecting them from observed results."""
    pairs = [('timing', 'frame_viterbi', method) for method in TIMING_METHODS]
    pairs.extend(('timing_control', 'constant_shift', f'snap_{source}') for source in SOURCES)
    for source in SOURCES:
        pairs.extend(('pooling', f'{source}_midpoint_{setting}', f'{source}_mean_{setting}')
                     for setting in ('raw', 'shared', 'calibrated'))
        pairs.extend(('normalization', f'{source}_mean_{setting}', f'{source}_normalized_{setting}')
                     for setting in ('shared', 'calibrated'))
        pairs.append(('timing_and_segment_systems', f'snap_{source}', f'{source}_normalized_calibrated'))
    for source in SOURCES:
        for kind in ('midpoint', 'mean', 'normalized'):
            pairs.extend(('continuity', f'{source}_{kind}_raw', f'{source}_{kind}_{setting}')
                         for setting in ('shared', 'calibrated'))
    return pairs


def check_close(actual, expected, context, tolerance=1e-8):
    if isinstance(actual, dict):
        if actual.keys() != expected.keys():
            raise ValueError(f'Different dictionary fields: {context}')
        for key in actual:
            check_close(actual[key], expected[key], f'{context}.{key}', tolerance)
    elif isinstance(actual, (list, tuple)):
        if len(actual) != len(expected):
            raise ValueError(f'Different lengths: {context}')
        for index, (a, b) in enumerate(zip(actual, expected)):
            check_close(a, b, f'{context}[{index}]', tolerance)
    elif isinstance(actual, (int, float)) and not isinstance(actual, bool):
        if not isinstance(expected, (int, float)) or not np.isfinite(actual) or not np.isfinite(expected):
            raise ValueError(f'Invalid numeric comparison: {context}')
        if abs(actual - expected) > tolerance:
            raise ValueError(f'{context}: {actual!r} differs from {expected!r}')
    elif actual != expected:
        raise ValueError(f'Different values: {context}')


def check_freeze(path):
    freeze = json.loads(path.read_text())
    checked = []
    for name, expected in freeze['sources'].items():
        current = file_hash(ROOT / name)
        snapshot = file_hash(path.parent / 'source_snapshot' / name)
        if current != expected or snapshot != expected:
            raise ValueError(f'Frozen source or snapshot differs: {name}')
        checked.append({'path': name, 'sha256': current})
    return freeze, checked


def expected_recordings(freeze, split):
    digest = (freeze['selection']['development_manifest_sha256'] if split == 'development'
              else freeze['confirmation_manifest_sha256'])
    manifests = [ROOT / name for name, sha in freeze['sources'].items()
                 if name.endswith('/manifest.json') and sha == digest]
    if len(manifests) != 1:
        raise ValueError('The split manifest is not uniquely identified by the freeze')
    document = json.loads(manifests[0].read_text())
    return sorted(row['recording'] for row in document['records'] if row['split'] == split)


def exact_accuracy(reference, prediction):
    """Independently integrate canonical major/minor interval intersections."""
    if any(label == 'N' or not label.endswith((':maj', ':min')) for _, _, label in reference):
        raise ValueError('This verification expects canonical major/minor references')
    support = sum(end - start for start, end, _ in reference)
    correct = sum(max(0.0, min(rb, pb) - max(ra, pa))
                  for ra, rb, rl in reference for pa, pb, pl in prediction if rl == pl)
    return support, correct


def independent_pool(rows):
    sums = {key: sum(row[key] for row in rows) for key in (
        'scoreable_seconds', 'correct_seconds', 'stable_seconds', 'stable_switches',
        'change_matches', 'change_reference_count', 'change_predicted_count')}
    matches, refs, preds = (sums[k] for k in ('change_matches', 'change_reference_count', 'change_predicted_count'))
    errors = [error for row in rows for error in row['change_timing_errors_seconds']]
    if len(errors) != matches:
        raise ValueError('Timing-error count differs from matched events')
    return dict(sums, audio_files=len(rows),
                duration_accuracy=sums['correct_seconds']/sums['scoreable_seconds'],
                stable_switches_per_minute=60*sums['stable_switches']/sums['stable_seconds'],
                change_precision=matches/preds if preds else None,
                change_recall=matches/refs if refs else None,
                change_f1=2*matches/(refs+preds) if refs+preds else None,
                change_mae_seconds=float(np.mean(np.abs(errors))) if errors else None,
                change_mean_signed_error_seconds=float(np.mean(errors)) if errors else None)


def identical_intervals(first, second):
    return (len(first) == len(second) and
            all(a[2] == b[2] and abs(a[0]-b[0]) <= 1e-9 and abs(a[1]-b[1]) <= 1e-9
                for a, b in zip(first, second)))


def verify_boundary_methods(predictions, saved_moves, selection):
    indexed = {}
    for row in saved_moves:
        key = (row['recording'], row['channel'], row['method'], row['boundary_id'])
        if key in indexed:
            raise ValueError(f'Duplicate boundary ID: {key}')
        indexed[key] = row
    checks = []
    expected_move_count = 0
    ids = sorted({(recording, channel) for recording, channel, _ in predictions})
    for recording, channel in ids:
        original = predictions[recording, channel, 'frame_viterbi']
        if any(a[2] == b[2] for a, b in zip(original, original[1:])):
            raise ValueError('The frame baseline contains unmerged identical labels')
        boundaries = [original[0][0]] + [row[1] for row in original]
        for method in TIMING_METHODS:
            moved = predictions[recording, channel, method]
            if len(moved) != len(original) or [r[2] for r in moved] != [r[2] for r in original]:
                raise ValueError(f'Timing correction changed the label sequence: {recording}/{channel}/{method}')
            check_close(moved[0][0], original[0][0], 'first endpoint', 1e-12)
            check_close(moved[-1][1], original[-1][1], 'last endpoint', 1e-12)
            if any(b <= a for a, b, _ in moved):
                raise ValueError('Timing correction produced a nonpositive interval')
            shifts = []
            for index in range(1, len(boundaries)-1):
                expected_move_count += 1
                old = boundaries[index]
                new = moved[index-1][1]
                check_close(new, moved[index][0], 'contiguous moved intervals', 1e-12)
                lower, upper = (boundaries[index-1]+old)/2, (old+boundaries[index+1])/2
                if not lower < new < upper:
                    raise ValueError('A moved boundary left its open original cell')
                before, after = original[index-1][2], original[index][2]
                row = indexed[recording, channel, method, index]
                for key, value in dict(before=before, after=after, original_time=old,
                                       adjusted_time=new, shift_seconds=new-old,
                                       cell_start=lower, cell_end=upper).items():
                    check_close(value, row[key], f'boundary movement {key}', 1e-12)
                if 'N' in (before, after):
                    check_close(new, old, 'N transition', 1e-12)
                elif method == 'constant_shift':
                    expected = min(max(old+selection['shift'], np.nextafter(lower, upper)),
                                   np.nextafter(upper, lower))
                    check_close(new, expected, 'clipped shift', 1e-12)
                else:
                    source = method.removeprefix('snap_')
                    if abs(new-old) > selection['radii'][source] + 1e-12:
                        raise ValueError('Onset correction exceeded the selected radius')
                shifts.append(abs(new-old))
            checks.append({'recording': recording, 'channel': channel, 'method': method,
                           'labels_identical': True, 'interval_count': len(moved),
                           'global_transition_count': len(moved)-1,
                           'moved_boundaries': sum(value > 1e-12 for value in shifts),
                           'maximum_absolute_shift_seconds': max(shifts, default=0.0)})
    if len(indexed) != expected_move_count:
        raise ValueError('The movement log contains missing or extra boundaries')
    return checks


def verify_outputs(study, split, freeze):
    directory = study / split
    original = json.loads((directory / 'per_recording.json').read_text())
    recordings = expected_recordings(freeze, split)
    expected_ids = {(recording, channel) for recording in recordings for channel in ('phone', 'line')}
    methods = sorted({row['method'] for row in original})
    if len(methods) != 28:
        raise ValueError('Expected all 28 predefined methods')
    if len(original) != len(methods)*len(expected_ids):
        raise ValueError('The method-by-audio table is incomplete')
    by_method = defaultdict(list)
    predictions, checked_rows = {}, []
    input_hashes = {}
    for row in original:
        key = (row['recording'], row['channel'], row['method'])
        if key in predictions or key[:2] not in expected_ids:
            raise ValueError(f'Duplicate or unexpected prediction row: {key}')
        folder = directory / 'predictions' / f'{key[0]}_{key[1]}'
        ref_path, pred_path = folder/'reference.csv', folder/f'{key[2]}.csv'
        reference, prediction = read_intervals(ref_path), read_intervals(pred_path)
        predictions[key] = prediction
        if len(prediction) != row['whole_recording_intervals']:
            raise ValueError('Stored interval count differs from the prediction CSV')
        support, correct = exact_accuracy(reference, prediction)
        check_close(support, row['scoreable_seconds'], 'independent reference support')
        check_close(correct, row['correct_seconds'], 'independent correct duration')
        measured = evaluate_intervals(reference, prediction, row['duration_seconds'])
        for name, value in measured.items():
            check_close(value, row[name], f'{key}/{name}')
        measured.update(recording=key[0], channel=key[1], method=key[2],
                        whole_recording_intervals=len(prediction))
        by_method[key[2]].append(measured)
        checked_rows.append({'recording': key[0], 'channel': key[1], 'method': key[2],
                             'scoreable_seconds': support, 'correct_seconds': correct,
                             'prediction_sha256': file_hash(pred_path)})
        input_hashes[str(ref_path.relative_to(study))] = file_hash(ref_path)
    for method, rows in by_method.items():
        if {(r['recording'], r['channel']) for r in rows} != expected_ids:
            raise ValueError(f'Audio support differs for {method}')
    summary_checks = []
    with (directory/'summary.csv').open() as handle:
        for row in csv.DictReader(handle):
            subset = [r for r in by_method[row['method']]
                      if row['channel'] == 'pooled' or r['channel'] == row['channel']]
            measured = independent_pool(subset)
            for name, value in measured.items():
                expected = None if row[name] == '' else float(row[name])
                check_close(value, expected, f'summary/{row["method"]}/{row["channel"]}/{name}')
            summary_checks.append({'method': row['method'], 'channel': row['channel'], **measured})
    if len(summary_checks) != len(methods)*3:
        raise ValueError('Missing pooled or channel summary rows')
    if {(r['method'], r['channel']) for r in summary_checks} != {
            (method, channel) for method in methods for channel in ('pooled', 'phone', 'line')}:
        raise ValueError('Duplicate or missing method/channel summaries')
    selection = json.loads((study/'selection.json').read_text())
    check_close(selection, freeze['selection'], 'frozen selection', 0.0)
    movements = verify_boundary_methods(predictions, json.loads((directory/'boundary_moves.json').read_text()), selection)
    normalization = json.loads((directory/'normalization_checks.json').read_text())
    if len(normalization) != len(expected_ids)*len(SOURCES):
        raise ValueError('Duplicate or missing normalization checks')
    if {(r['recording'], r['channel'], r['source']) for r in normalization} != {
            (r, c, source) for r, c in expected_ids for source in SOURCES}:
        raise ValueError('Normalization checks do not cover all recordings and sources')
    raw_checks = []
    for row in normalization:
        if not np.isfinite(row['normalization_identity_error']) or row['normalization_identity_error'] > 1e-9:
            raise ValueError('Normalized and linear emissions violate the scaling identity')
        if not row['mismatches_are_ties']:
            raise ValueError('Raw normalization changed a nontied label ordering')
        r, c, source = row['recording'], row['channel'], row['source']
        same = identical_intervals(predictions[r,c,f'{source}_mean_raw'], predictions[r,c,f'{source}_normalized_raw'])
        if not same and row['raw_argmax_mismatches'] == 0:
            raise ValueError('Raw interval outputs disagree without a recorded tie')
        raw_checks.append(dict(row, raw_interval_predictions_identical=same))
    for name in ('per_recording.json', 'summary.csv', 'boundary_moves.json', 'normalization_checks.json'):
        path = directory/name
        input_hashes[str(path.relative_to(study))] = file_hash(path)
    return by_method, {'recordings': len(recordings), 'audio_files': len(expected_ids),
                       'prediction_files_checked': len(checked_rows), 'summary_rows_checked': len(summary_checks),
                       'prediction_checks': checked_rows, 'summary_checks': summary_checks,
                       'boundary_checks': movements, 'normalization_checks': raw_checks,
                       'raw_normalization_argmax_mismatches': sum(r['raw_argmax_mismatches'] for r in raw_checks),
                       'all_raw_normalization_predictions_identical': all(r['raw_interval_predictions_identical'] for r in raw_checks),
                       'maximum_normalization_identity_error': max(r['normalization_identity_error'] for r in raw_checks),
                       'input_sha256': input_hashes}


def metric_differences(first, second):
    return {name: second[name]-first[name] if first[name] is not None and second[name] is not None else None
            for name in METRICS}


def summarize_comparison(category, first_name, second_name, by_method):
    first, second = by_method[first_name], by_method[second_name]
    a, b = pooled_metrics(first), pooled_metrics(second)
    common = common_boundaries(first, second)
    common['tied_absolute_errors'] = common['matched_by_both']-common['first_closer']-common['second_closer']
    common['mae_delta_seconds'] = (common['second_mae_seconds']-common['first_mae_seconds']
                                  if common['matched_by_both'] else None)
    pairs = []
    for recording in sorted({r['recording'] for r in first}):
        x = [r for r in first if r['recording'] == recording]
        y = [r for r in second if r['recording'] == recording]
        if {r['channel'] for r in x} != {'phone', 'line'} or {r['channel'] for r in y} != {'phone', 'line'}:
            raise ValueError('Paired comparison requires both audio channels')
        pairs.append({'recording': recording, 'deltas': metric_differences(pooled_metrics(x), pooled_metrics(y)),
                      'common_boundaries': common_boundaries(x, y)})
    return {'category': category, 'first': first_name, 'second': second_name,
            'first_metrics': a, 'second_metrics': b, 'deltas': metric_differences(a, b),
            'common_boundaries': common, 'accuracy_resampling': bootstrap_accuracy(first, second),
            'paired_performances': pairs,
            'performances_improved_accuracy': sum(r['deltas']['duration_accuracy'] > 1e-12 for r in pairs),
            'performances_worsened_accuracy': sum(r['deltas']['duration_accuracy'] < -1e-12 for r in pairs),
            'performances_tied_accuracy': sum(abs(r['deltas']['duration_accuracy']) <= 1e-12 for r in pairs)}


def analyse(study, split, freeze_path):
    freeze, before = check_freeze(freeze_path)
    by_method, verification = verify_outputs(study, split, freeze)
    contrasts = [summarize_comparison(category, first, second, by_method)
                 for category, first, second in declared_contrasts()]
    sensitivity = {source: {kind: pooled_metrics(by_method[f'{source}_{kind}_raw'])
                            for kind in ('quarter', 'midpoint', 'three_quarter', 'mean')}
                   for source in SOURCES}
    result = {'split': split, 'contrast_direction': 'Second method minus first; accuracy and F1 are proportions.',
              'interpretation': 'Prespecified operation contrasts, not an additive decomposition of gains. Resampling intervals are descriptive; no significance tests or new method selection are performed.',
              'comparisons': contrasts, 'sampling_sensitivity': sensitivity,
              'method_metrics': {name: pooled_metrics(rows) for name, rows in sorted(by_method.items())}}
    _, after = check_freeze(freeze_path)
    check_close(before, after, 'freeze before/after', 0.0)
    verification.update(status='passed', split=split, frozen_at_utc=freeze['frozen_at_utc'],
                        freeze_sha256=file_hash(freeze_path), frozen_sources_before=before,
                        frozen_sources_after=after, analysis_source_sha256=file_hash(__file__),
                        reused_analysis_source_sha256=file_hash(ROOT/'chordrec/strum_analysis.py'),
                        notes=['Every saved prediction was rescored from its CSV. Duration accuracy was also checked by direct interval intersection.',
                               'Timing corrections retain the global ordered label sequence and transition count. Counts inside reference support may still change.',
                               'Raw normalization agreement is checked separately from its interaction with decoding.',
                               'Both channels remain in the same performance resampling unit. Performer independence has not been established.'])
    directory = study/split
    save_json(directory/'analysis.json', result)
    save_json(directory/'verification.json', verification)
    flattened = []
    pairs = []
    for row in contrasts:
        prefix = {key: row[key] for key in ('category', 'first', 'second')}
        common = row['common_boundaries']
        flattened.append({**prefix, **{'delta_'+key: value for key, value in row['deltas'].items()},
                          'common_matches': common['matched_by_both'],
                          'only_first_matched': common['only_first_matched'],
                          'only_second_matched': common['only_second_matched'],
                          'common_first_mae_seconds': common['first_mae_seconds'],
                          'common_second_mae_seconds': common['second_mae_seconds'],
                          'common_mae_delta_seconds': common['mae_delta_seconds'],
                          'accuracy_resample_2_5': row['accuracy_resampling']['percentile_2_5'],
                          'accuracy_resample_97_5': row['accuracy_resampling']['percentile_97_5']})
        pairs.extend({**prefix, 'recording': pair['recording'],
                      **{'delta_'+key: value for key, value in pair['deltas'].items()}}
                     for pair in row['paired_performances'])
    save_csv(directory/'contrasts.csv', flattened)
    save_csv(directory/'paired_performances.csv', pairs)
    print(json.dumps({'split': split, 'comparisons': len(contrasts),
                      'recordings': verification['recordings'],
                      'predictions_checked': verification['prediction_files_checked'],
                      'raw_normalization_mismatches': verification['raw_normalization_argmax_mismatches'],
                      'frozen_sources_checked': len(before)}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', '--results', dest='study', type=Path,
                        default=ROOT/'results/onset_mechanisms')
    parser.add_argument('--splits', nargs='+', choices=('development', 'confirmation'), default=['development'])
    parser.add_argument('--freeze', type=Path, default=ROOT/'results/onset_mechanisms/freeze.json')
    args = parser.parse_args()
    for split in args.splits:
        analyse(args.study, split, args.freeze)


if __name__ == '__main__':
    main()
