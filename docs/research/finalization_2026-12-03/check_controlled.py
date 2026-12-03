"""Audit a completed controlled study without changing data or selected penalties."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import csv
import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from chordrec.evaluate import evaluate, prediction_intervals
from chordrec.model import LABELS, PITCH_CLASSES, decode

TOTALS = (
    'scoreable_seconds', 'correct_seconds', 'other_root_seconds',
    'same_root_wrong_quality_seconds', 'chord_to_n_seconds', 'root_error_seconds',
    'margin_sum', 'positive_margin_seconds', 'negative_margin_seconds',
    'quality_tie_seconds', 'top_tie_seconds', 'reference_in_maximizers_seconds',
)
ACOUSTIC = TOTALS[6:]
MAIN_KEYS = ('method', 'decoder', 'reference_quality', 'region', 'timbre', 'third', 'seventh')
PAIR_KEYS = ('bank', 'tonic', 'register', 'timbre', 'third', 'method', 'decoder', 'reference_quality', 'region')
RATES = ('mean_margin', 'chord_error_rate', 'root_error_rate', 'quality_error_rate')
MAX_ERRORS = defaultdict(float)
CHECKS = Counter()


def repository_path(path):
    """Use a repository-relative path when the artifact is inside the project."""
    path = Path(path).resolve()
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def read_json(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_csv(path):
    with Path(path).open(newline='') as stream:
        return list(csv.DictReader(stream))


def require(condition, label):
    CHECKS[label] += 1
    if not condition:
        raise AssertionError(label)


def close(actual, expected, label, atol=1e-8):
    actual, expected = float(actual), float(expected)
    error = abs(actual - expected)
    MAX_ERRORS[label] = max(MAX_ERRORS[label], error)
    require(np.isfinite(actual) and np.isfinite(expected) and error <= atol + 1e-12 * abs(expected), label)


def number(row, key):
    return float(row[key])


def key_of(row, keys):
    return tuple(str(row[key]) for key in keys)


def rates(row):
    scored = number(row, 'scoreable_seconds')
    return dict(mean_margin=number(row, 'margin_sum') / scored,
                chord_error_rate=1 - number(row, 'correct_seconds') / scored,
                root_error_rate=number(row, 'root_error_seconds') / scored,
                quality_error_rate=number(row, 'same_root_wrong_quality_seconds') / scored,
                top_tie_rate=number(row, 'top_tie_seconds') / scored)


def check_summary(rows, summary, keys):
    grouped = {}
    for row in rows:
        key = key_of(row, keys)
        target = grouped.setdefault(key, dict.fromkeys(TOTALS, 0.0) | {'sequences': 0})
        target['sequences'] += 1
        for field in TOTALS:
            target[field] += number(row, field)
    require(len(summary) == len(grouped), 'summary group count')
    require(len({key_of(row, keys) for row in summary}) == len(summary), 'summary unique groups')
    for row in summary:
        expected = grouped[key_of(row, keys)]
        require(int(row['sequences']) == expected['sequences'], 'summary sequence count')
        for field in TOTALS:
            close(row[field], expected[field], 'summary totals')
        for field, value in rates(expected).items():
            close(row[field], value, 'summary rates')


def inspect_cache(record, cache, design, config, protocol, selections, by_row):
    folder = cache / record['sequence']
    metadata = read_json(folder / 'metadata.json')
    require(metadata['signature'] == dict(design=protocol['design_sha256'], sources=protocol['sources'],
                                         config=config, record=record), 'sample cache signature')
    reference = metadata['reference']
    require(set(metadata['arrays']) == set(design['methods']), 'sample cache method coverage')
    count = 0
    for method in design['methods']:
        archive = folder / f'{method}.npz'
        require(digest(archive) == metadata['arrays'][method], 'sample cache bytes')
        with np.load(archive, allow_pickle=False) as saved:
            times, chroma, rms = saved['times'], saved['chroma'], saved['rms']
            duration = float(saved['duration'])
        require(np.isfinite(chroma).all() and np.all(chroma >= 0), 'sample finite nonnegative features')
        predictions = {
            'raw': decode(chroma, rms, config, smooth=False),
            'shared': decode(chroma, rms, dict(config, switch_penalty=design['shared_penalty'])),
            'calibrated': decode(chroma, rms, dict(config, switch_penalty=selections[method])),
        }
        for decoder, prediction in predictions.items():
            intervals = prediction_intervals(times, prediction, duration, LABELS)
            for quality in ('maj', 'min'):
                for region in ('all', 'interior'):
                    trim = design['interior_margin_seconds'] if region == 'interior' else 0
                    restricted = [(start + trim, end - trim, label) for start, end, label in reference
                                  if label.endswith(':' + quality) and end - start > 2 * trim]
                    row = by_row[record['sequence'], method, decoder, quality, region]
                    result = evaluate(restricted, intervals, duration)
                    close(row['correct_seconds'], result['correct_seconds'], 'independent interval correct duration')
                    close(row['scoreable_seconds'], result['scoreable_seconds'], 'independent interval scored duration')
                    errors = dict(other_root_seconds=0.0, same_root_wrong_quality_seconds=0.0, chord_to_n_seconds=0.0)
                    for start, end, label in restricted:
                        for pred_start, pred_end, predicted in intervals:
                            overlap = max(0, min(end, pred_end) - max(start, pred_start))
                            if predicted == label or overlap == 0:
                                continue
                            if predicted == 'N':
                                category = 'chord_to_n_seconds'
                            elif predicted.split(':')[0] == label.split(':')[0]:
                                category = 'same_root_wrong_quality_seconds'
                            else:
                                category = 'other_root_seconds'
                            errors[category] += overlap
                    for field, value in errors.items():
                        close(row[field], value, 'independent interval error category')
                    count += 1
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'results/controlled_study',
                        help='Completed experiment directory (default: results/controlled_study).')
    parser.add_argument('--cache', type=Path, default=Path('/tmp/csc575-controlled-cache'),
                        help='Frozen feature cache (default: /tmp/csc575-controlled-cache).')
    parser.add_argument('--audit', type=Path, default=Path(__file__).with_name('controlled_validation.json'),
                        help='Audit JSON destination (default: controlled_validation.json beside this script).')
    args = parser.parse_args()
    output = args.output
    require((output / 'completed.json').exists(), 'confirmation complete before audit')
    completed = read_json(output / 'completed.json')
    protocol = read_json(output / 'protocol.json')
    design = read_json(output / 'design.json')
    config = read_json(output / 'configuration.json')
    selection = read_json(output / 'selection.json')
    started = read_json(output / 'confirmation_started.json')
    manifest = read_json(output / 'manifest.json')
    expected_design_hash = hashlib.sha256(json.dumps(design, sort_keys=True).encode()).hexdigest()
    require(expected_design_hash == protocol['design_sha256'], 'design hash')
    for name in ('configuration', 'manifest'):
        require(digest(output / f'{name}.json') == protocol[f'{name}_sha256'], 'frozen input hash')
    for name, expected in protocol['sources'].items():
        require(digest(ROOT / name) == expected, 'current source hash')
        require(digest(output / 'source_snapshot' / name) == expected, 'source snapshot hash')
    require(selection['protocol_sha256'] == digest(output / 'protocol.json') == completed['protocol_sha256'], 'protocol hash chain')
    require(started['selection_sha256'] == digest(output / 'selection.json') == completed['selection_sha256'], 'selection hash chain')
    require(digest(output / 'confirmation_per_sequence.csv') == completed['result_sha256'], 'confirmation result hash')
    for name, field in [('development_candidates.csv', 'candidate_results_sha256'),
                        ('development_per_sequence.csv', 'per_sequence_results_sha256')]:
        require(digest(output / name) == selection[field], 'development evidence hash')
    moments = [datetime.fromisoformat(value) for value in [protocol['frozen_at_utc'], selection['frozen_at_utc'],
                                                         started['started_at_utc'], completed['completed_at_utc']]]
    require(moments == sorted(moments), 'freeze selection start completion chronology')
    require(len(manifest) == 2592, 'full factorial sequence count')
    require(Counter(row['split'] for row in manifest) == {'development': 864, 'confirmation': 1728}, 'split counts')
    require(len({row['sequence'] for row in manifest}) == len(manifest), 'manifest unique sequence identifiers')
    sources = defaultdict(set)
    for row in manifest:
        sources[row['bank']].add(row['split'])
    require(all(len(values) == 1 for values in sources.values()), 'source bank separation')
    for bank in range(6):
        conditions = {(r['tonic'], r['register'], r['timbre'], r['third'], r['seventh']) for r in manifest if r['bank'] == bank}
        expected_conditions = set(itertools.product(design['tonics'], design['registers'], design['timbres'], design['thirds'], design['sevenths']))
        require(conditions == expected_conditions and len(conditions) == 432, 'factorial coverage per bank')
    development = {row['sequence']: row for row in manifest if row['split'] == 'development'}
    confirmation = {row['sequence']: row for row in manifest if row['split'] == 'confirmation'}
    require(selection['development_banks'] == sorted({row['bank'] for row in development.values()}), 'selected development banks')
    require(completed['sequences'] == len(confirmation), 'completed sequence count')
    candidate_rows = read_csv(output / 'development_candidates.csv')
    development_rows = read_csv(output / 'development_per_sequence.csv')
    require(len(development_rows) == len(development) * len(design['methods']) * len(design['penalties']), 'development row count')
    pooled = defaultdict(lambda: [0.0, 0.0, 0])
    seen_development = set()
    for row in development_rows:
        record = development[row['sequence']]
        require(int(row['bank']) == record['bank'], 'development bank provenance')
        key = row['sequence'], row['method'], number(row, 'penalty')
        require(key not in seen_development, 'development unique candidate per sequence')
        seen_development.add(key)
        target = pooled[row['method'], number(row, 'penalty')]
        target[0] += number(row, 'correct_seconds')
        target[1] += number(row, 'scoreable_seconds')
        target[2] += 1
    require(len(candidate_rows) == len(design['methods']) * len(design['penalties']), 'candidate grid count')
    candidate_scores = defaultdict(dict)
    for row in candidate_rows:
        correct, scored, count = pooled[row['method'], number(row, 'penalty')]
        require(count == len(development), 'candidate development coverage')
        close(row['correct_seconds'], correct, 'development aggregate correct')
        close(row['scoreable_seconds'], scored, 'development aggregate duration')
        candidate_scores[row['method']][number(row, 'penalty')] = correct / scored
    for method in design['methods']:
        scores = candidate_scores[method]
        require(set(scores) == set(design['penalties']), 'selection fixed penalty grid')
        best = max(scores.values())
        expected = min(penalty for penalty, score in scores.items() if best - score <= design['tie_tolerance'])
        require(selection['penalties'][method] == expected, 'independent development selection')
    rows = read_csv(output / 'confirmation_per_sequence.csv')
    require(len(rows) == len(confirmation) * len(design['methods']) * 12, 'confirmation row count')
    by_row = {}
    acoustic = {}
    pairs = defaultdict(dict)
    for row in rows:
        record = confirmation[row['sequence']]
        for field in ('bank', 'seed', 'tonic', 'register', 'third', 'seventh'):
            close(row[field], record[field], 'confirmation manifest numeric provenance', atol=0)
        for field in ('split', 'timbre'):
            require(row[field] == record[field], 'confirmation manifest categorical provenance')
        key = row['sequence'], row['method'], row['decoder'], row['reference_quality'], row['region']
        require(key not in by_row, 'confirmation unique scoring cell')
        by_row[key] = row
        require(row['method'] in design['methods'] and row['decoder'] in ('raw', 'shared', 'calibrated')
                and row['reference_quality'] in ('maj', 'min') and row['region'] in ('all', 'interior'), 'confirmation scoring dimensions')
        scored = number(row, 'scoreable_seconds')
        expected_duration = 4 if row['region'] == 'all' else 4 - 8 * design['interior_margin_seconds']
        close(scored, expected_duration, 'quality and region duration')
        close(number(row, 'correct_seconds') + number(row, 'root_error_seconds') + number(row, 'same_root_wrong_quality_seconds'), scored, 'error duration partition')
        close(number(row, 'other_root_seconds') + number(row, 'chord_to_n_seconds'), number(row, 'root_error_seconds'), 'root error partition')
        close(sum(number(row, field) for field in ('positive_margin_seconds', 'negative_margin_seconds', 'quality_tie_seconds')), scored, 'margin sign partition')
        for field, value in rates(row).items():
            close(row[field], value, 'per-sequence rates')
        akey = row['sequence'], row['method'], row['reference_quality'], row['region']
        values = tuple(number(row, field) for field in ACOUSTIC)
        if akey in acoustic:
            require(values == acoustic[akey], 'acoustic margins and ties independent of decoder')
        else:
            acoustic[akey] = values
        pairs[key_of(row, PAIR_KEYS)][number(row, 'seventh')] = row
        if row['method'] == 'ideal' and row['region'] == 'interior':
            third, seventh = number(row, 'third'), number(row, 'seventh')
            expected_margin = third / np.sqrt(3 * (2 + third**2 + seventh**2))
            close(row['mean_margin'], expected_margin, 'ideal interior theoretical margin')
            expected_tie = scored if row['reference_quality'] == 'min' and seventh == 1 else 0
            close(row['top_tie_seconds'], expected_tie, 'ideal interior minor-seventh maximizer ties')
            close(row['reference_in_maximizers_seconds'], scored, 'ideal interior reference in maximizers')
    for filename, keys in [('confirmation_summary.csv', MAIN_KEYS),
                           ('confirmation_by_register.csv', (*MAIN_KEYS, 'register')),
                           ('confirmation_by_bank.csv', (*MAIN_KEYS, 'bank'))]:
        check_summary(rows, read_csv(output / filename), keys)
    paired = read_csv(output / 'paired_contrasts.csv')
    require(len(paired) == len(pairs) == len(rows) // 2, 'paired contrast count')
    require(len({key_of(row, PAIR_KEYS) for row in paired}) == len(paired), 'paired unique cells')
    for row in paired:
        pair = pairs[key_of(row, PAIR_KEYS)]
        require(set(pair) == {0.0, 1.0}, 'complete paired treatment conditions')
        for field in RATES:
            close(row['delta_' + field], number(pair[1.0], field) - number(pair[0.0], field), 'paired contrast difference')
    ideal = read_csv(output / 'ideal_vectors.csv')
    require(len(ideal) == 144, 'ideal vector count')
    for row in ideal:
        third, seventh = number(row, 'third'), number(row, 'seventh')
        close(row['margin'], third / np.sqrt(3 * (2 + third**2 + seventh**2)), 'static ideal formula')
        if row['reference_quality'] == 'min' and seventh == 1:
            root = PITCH_CLASSES.index(row['root'])
            expected = {row['root'] + ':min', PITCH_CLASSES[(root + 3) % 12] + ':maj'}
            require(set(row['maximizers'].split('|')) == expected, 'static ideal relative-major tie')
    transitions = read_csv(output / 'transitions.csv')
    require(len(transitions) == len(confirmation) * len(design['methods']) * 3, 'transition row count')
    require(len({(r['sequence'], r['method'], r['decoder']) for r in transitions}) == len(transitions), 'transition unique cells')
    for row in transitions:
        require(row['sequence'] in confirmation, 'transition confirmation membership')
        require(int(row['quality_reference_changes']) == 4 and int(row['root_reference_changes']) == 3, 'reference transition counts')
        for kind in ('quality', 'root'):
            matched = int(row[kind + '_change_matches'])
            require(matched + int(row[kind + '_change_misses']) == int(row[kind + '_reference_changes']), 'transition recall partition')
            require(matched + int(row[kind + '_false_switches']) == int(row[kind + '_predicted_changes']), 'transition precision partition')
    chosen = []
    for bank in (2, 5):
        for index, (tonic, register) in enumerate(zip((0, 5, 11), (36, 48, 60))):
            chosen.append(next(row for row in confirmation.values() if row['bank'] == bank and row['tonic'] == tonic
                               and row['register'] == register and row['timbre'] == ('sine' if index % 2 == 0 else 'harmonic')
                               and row['third'] == (1.0, 0.5, 0.25)[index] and row['seventh'] == float(index % 2)))
    sample_checks = sum(inspect_cache(record, args.cache, design, config, protocol, selection['penalties'], by_row)
                        for record in chosen)
    result = dict(
        status='passed', audited_at_utc=datetime.now(timezone.utc).isoformat(),
        experiment=repository_path(output), verifier=repository_path(__file__), verifier_sha256=digest(__file__),
        scope='Completed synthetic experiment; all recorded aggregates and six prespecified cached sequences. No tuning or new feature extraction.',
        counts=dict(manifest=len(manifest), development_sequences=len(development), confirmation_sequences=len(confirmation),
                    development_rows=len(development_rows), confirmation_rows=len(rows), paired_contrasts=len(paired),
                    transition_rows=len(transitions), ideal_vectors=len(ideal), sampled_sequences=len(chosen),
                    sampled_interval_comparisons=sample_checks),
        chronology=dict(protocol=protocol['frozen_at_utc'], selection=selection['frozen_at_utc'],
                        confirmation_started=started['started_at_utc'], confirmation_completed=completed['completed_at_utc']),
        selected_penalties=selection['penalties'], sampled_sequence_ids=[row['sequence'] for row in chosen],
        checked_invariants=dict(CHECKS), maximum_absolute_differences=dict(MAX_ERRORS),
    )
    args.audit.parent.mkdir(parents=True, exist_ok=True)
    args.audit.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'status': result['status'], 'counts': result['counts'], 'audit': str(args.audit)}, indent=2))


if __name__ == '__main__':
    main()
