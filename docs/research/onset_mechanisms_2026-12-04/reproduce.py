"""Reproduce the frozen onset-mechanism comparison in a new directory.

The project environment, external inference environment, source files, checkpoint
and dataset must already be installed. Development repeats the saved parameter
grid; confirmation uses the reproduced development choices. Every feature is
recomputed in a new cache inside the output directory. Existing output, report
or command-log paths are refused. The original results and snapshots are read
only. Recorded runtime fields are not used to judge reproduction.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
ORIGINAL = ROOT / 'results/onset_mechanisms'
MANIFESTS = {
    'development': ROOT / 'docs/datasets/klangio_gst/manifest.json',
    'confirmation': ROOT / 'docs/datasets/klangio_onset_mechanisms/manifest.json',
}
PREVIOUS = ROOT / 'results/strumming_comparison'
EXTERNAL_RESULTS = {'development': PREVIOUS / 'external/development',
                    'confirmation': ORIGINAL / 'external/confirmation'}
THREAD_ENV = {
    'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1',
    'VECLIB_MAXIMUM_THREADS': '1', 'NUMEXPR_NUM_THREADS': '1',
    'BLIS_NUM_THREADS': '1', 'NUMBA_NUM_THREADS': '1', 'PYTHONHASHSEED': '0',
    'MPLBACKEND': 'Agg',
}
TOLERANCE = 1e-9


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def numeric_difference(first, second, context):
    if not math.isfinite(first) or not math.isfinite(second):
        raise ValueError(f'Non-finite comparison: {context}')
    difference = abs(first-second)
    if difference > TOLERANCE:
        raise ValueError(f'{context}: {first!r} differs from {second!r}')
    return difference


def compare_json(first, second, context='root'):
    if isinstance(first, dict):
        if not isinstance(second, dict) or first.keys() != second.keys():
            raise ValueError(f'JSON keys differ: {context}')
        return max((compare_json(first[key], second[key], f'{context}.{key}')
                    for key in first), default=0.0)
    if isinstance(first, list):
        if not isinstance(second, list) or len(first) != len(second):
            raise ValueError(f'JSON lengths differ: {context}')
        return max((compare_json(a, b, f'{context}[{i}]')
                    for i, (a, b) in enumerate(zip(first, second))), default=0.0)
    if isinstance(first, (int, float)) and not isinstance(first, bool):
        if not isinstance(second, (int, float)) or isinstance(second, bool):
            raise ValueError(f'JSON numeric type differs: {context}')
        return numeric_difference(first, second, context)
    if first != second:
        raise ValueError(f'JSON values differ: {context}')
    return 0.0


def compare_csv(original, reproduced):
    with original.open(newline='') as handle:
        expected = list(csv.reader(handle))
    with reproduced.open(newline='') as handle:
        actual = list(csv.reader(handle))
    if len(expected) != len(actual):
        raise ValueError(f'CSV row counts differ: {original}')
    maximum = 0.0
    for row_number, (a, b) in enumerate(zip(expected, actual), 1):
        if len(a) != len(b):
            raise ValueError(f'CSV column counts differ: {original}:{row_number}')
        for column, (x, y) in enumerate(zip(a, b), 1):
            if x == y:
                continue
            try:
                xf, yf = float(x), float(y)
            except ValueError as error:
                raise ValueError(f'CSV text differs: {original}:{row_number}:{column}') from error
            maximum = max(maximum, numeric_difference(xf, yf, f'{original}:{row_number}:{column}'))
    return {'path': str(original.relative_to(ROOT)),
            'rows_including_header': len(expected), 'maximum_numeric_difference': maximum}


def validate_inputs(source, checkpoint):
    freeze = read_json(ORIGINAL / 'freeze.json')
    checks = []
    for name, expected in freeze['sources'].items():
        current = sha256(ROOT / name)
        snapshot = sha256(ORIGINAL / 'source_snapshot' / name)
        if current != expected or snapshot != expected:
            raise ValueError(f'Frozen source or snapshot changed: {name}')
        checks.append({'path': name, 'sha256': current})
    prior_freeze = read_json(PREVIOUS / 'confirmation_freeze.json')
    if sha256(checkpoint) != prior_freeze['checkpoint_sha256']:
        raise ValueError('Checkpoint differs from the saved study')
    external = read_json(EXTERNAL_RESULTS['development'] / 'run.json')
    for name, expected in external['source_sha256'].items():
        if sha256(source / name) != expected:
            raise ValueError(f'External source differs: {name}')
    if sha256(MANIFESTS['confirmation']) != freeze['confirmation_manifest_sha256']:
        raise ValueError('Confirmation manifest differs from the freeze')
    saved_config = read_json(PREVIOUS / 'baseline_selection.json')['config']
    current_config = read_json(ROOT / 'configs/note_projection.json')
    if saved_config != {key: current_config[key] for key in saved_config}:
        raise ValueError('Feature configuration differs from the original study')
    return checks


def compare_outputs(output):
    checks = []
    for split in ('development', 'confirmation'):
        expected = {p.relative_to(ORIGINAL) for p in (ORIGINAL / split).rglob('*.csv')}
        actual = {p.relative_to(output) for p in (output / split).rglob('*.csv')}
        if expected != actual:
            raise ValueError(f'CSV inventory differs for {split}: missing={sorted(expected-actual)}, extra={sorted(actual-expected)}')
        checks.extend(compare_csv(ORIGINAL / name, output / name) for name in sorted(expected))
        for folder in sorted(EXTERNAL_RESULTS[split].iterdir()):
            if folder.is_dir():
                for filename in ('events.csv', 'prediction.csv'):
                    checks.append(compare_csv(folder / filename,
                                              output / 'external' / split / folder.name / filename))
        for filename in ('per_recording.json', 'boundary_moves.json', 'normalization_checks.json', 'analysis.json'):
            name = Path(split) / filename
            delta = compare_json(read_json(ORIGINAL / name), read_json(output / name), str(name))
            checks.append({'path': str(name), 'maximum_numeric_difference': delta})
    delta = compare_json(read_json(ORIGINAL / 'selection.json'), read_json(output / 'selection.json'), 'selection.json')
    checks.append({'path': 'selection.json', 'maximum_numeric_difference': delta})
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path,
                        help='New directory; default is a dated folder under the ignored onset dataset directory')
    parser.add_argument('--main-python', type=Path, default=ROOT / '.venv/bin/python')
    parser.add_argument('--external-python', type=Path, default=ROOT.parent / '.venv-strumming/bin/python')
    parser.add_argument('--source', type=Path, default=ROOT.parent / 'external/strumming-model')
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--report', type=Path, help='Optional new summary JSON outside the output directory')
    parser.add_argument('--command-log', type=Path, help='Optional new command-log JSON outside the output directory')
    args = parser.parse_args()
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    output = (args.output or ROOT / 'docs/datasets/klangio_onset_mechanisms' / f'reproduction_{stamp}').resolve()
    report = (args.report or output / 'reproduction_check.json').absolute()
    command_log = (args.command_log or output / 'commands.json').absolute()
    for original in (ORIGINAL, PREVIOUS):
        if output == original or output in original.parents or original in output.parents:
            parser.error('Use an output directory separate from both previous studies')
    for path in (output, report, command_log):
        if path.exists():
            parser.error(f'Refusing to overwrite {path}')
    if report == command_log:
        parser.error('Report and command log must differ')
    for interpreter in (args.main_python, args.external_python):
        if not interpreter.is_file():
            parser.error(f'Python environment is missing: {interpreter}')
    for split in ('development', 'confirmation'):
        for path in (ORIGINAL / split / 'summary.csv', EXTERNAL_RESULTS[split] / 'run.json',
                     ORIGINAL / split / 'analysis.json'):
            if not path.is_file():
                parser.error(f'The original comparison is not ready: {path}')
    checkpoint = args.checkpoint or args.source / 'checkpoints/wc/step=19000-f1=0.8225.ckpt'
    initial_checks = validate_inputs(args.source, checkpoint)
    audio = {}
    for split, manifest in MANIFESTS.items():
        audio[split] = [ROOT / row[channel + '_audio'] for row in read_json(manifest)['records']
                        if row['split'] == split for channel in ('phone', 'line')]
        expected = 16 if split == 'development' else 24
        if len(audio[split]) != expected or len(set(audio[split])) != expected or not all(p.is_file() for p in audio[split]):
            parser.error(f'{split} requires its {expected} saved audio files')
    output.mkdir(parents=True, exist_ok=False)
    (output / 'logs').mkdir()
    environment = dict(os.environ, **THREAD_ENV, PYTHONPATH=str(ROOT))
    commands = []
    record = {'output': str(output), 'original': str(ORIGINAL), 'status': 'running',
              'scope': 'Complete prediction reproduction with a fresh cache; not a new confirmation sample or timing benchmark.',
              'script_sha256': sha256(Path(__file__)),
              'freeze_sha256': sha256(ORIGINAL / 'freeze.json'),
              'checkpoint_sha256': sha256(checkpoint),
              'frozen_sources_before': initial_checks,
              'thread_environment': THREAD_ENV, 'numeric_tolerance': TOLERANCE,
              'audio_files': {split: len(paths) for split, paths in audio.items()},
              'feature_cache': str(output / 'features'), 'command_log': str(command_log)}

    def run(label, argv):
        argv = [str(value) for value in argv]
        log = output / 'logs' / f'{len(commands)+1:02d}_{label}.log'
        print(f'Running {label}', flush=True)
        entry = {'stage': label, 'argv': argv, 'cwd': str(ROOT), 'stdout_and_stderr': str(log)}
        commands.append(entry)
        write_json(command_log, {'environment': dict(THREAD_ENV, PYTHONPATH=str(ROOT)), 'commands': commands})
        with log.open('w') as handle:
            completed = subprocess.run(argv, cwd=ROOT, env=environment, stdout=handle, stderr=subprocess.STDOUT, check=False)
        entry['returncode'] = completed.returncode
        write_json(command_log, {'environment': dict(THREAD_ENV, PYTHONPATH=str(ROOT)), 'commands': commands})
        if completed.returncode:
            raise RuntimeError(f'{label} failed with code {completed.returncode}; see {log}')

    try:
        for split in ('development', 'confirmation'):
            external = output / 'external' / split
            run(f'{split}_external', [args.external_python, '-m', 'chordrec.strum_external',
                                      '--source', args.source, '--checkpoint', checkpoint,
                                      '--device', args.device, '--threads', '1', '--threshold', '0.3',
                                      '--output', external, '--audio', *audio[split]])
            argv = [args.main_python, '-m', 'chordrec.onset_mechanisms', '--manifest', MANIFESTS[split],
                    '--external', external, '--split', split, '--output', output, '--cache', output / 'features']
            if split == 'confirmation':
                argv.extend(['--freeze', output / 'freeze.json'])
            run(f'{split}_comparison', argv)
            if split == 'development':
                compare_json(read_json(ORIGINAL / 'selection.json'), read_json(output / 'selection.json'), 'selection.json')
                validate_inputs(args.source, checkpoint)
                shutil.copyfile(ORIGINAL / 'freeze.json', output / 'freeze.json')
        run('analysis', [args.main_python, '-m', 'chordrec.onset_analysis', '--study', output,
                         '--splits', 'development', 'confirmation'])
        run('presentation', [args.main_python, '-m', 'chordrec.onset_presentation', '--study', output,
                             '--development-manifest', MANIFESTS['development'],
                             '--confirmation-manifest', MANIFESTS['confirmation'],
                             '--splits', 'development', 'confirmation', '--output', output / 'presentation'])
        checks = compare_outputs(output)
        write_json(output / 'comparison_details.json', checks)
        predictions = list(output.glob('*/predictions/*/*.csv'))
        cache_files = list((output / 'features').glob('*/features.npz'))
        if len(cache_files) != 40:
            raise ValueError(f'Expected 40 fresh feature archives, found {len(cache_files)}')
        record.update(status='passed', checked_files=len(checks),
                      prediction_csv_files=sum(p.name != 'reference.csv' for p in predictions),
                      reference_csv_files=sum(p.name == 'reference.csv' for p in predictions),
                      feature_archives_computed=len(cache_files),
                      maximum_numeric_difference=max(row['maximum_numeric_difference'] for row in checks),
                      selection=read_json(output / 'selection.json'),
                      comparison_details=str(output / 'comparison_details.json'),
                      presentation=str(output / 'presentation/index.html'))
    except Exception as error:
        record.update(status='failed', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        try:
            record['frozen_sources_after'] = validate_inputs(args.source, checkpoint)
        except Exception as error:
            record.update(status='failed', frozen_input_error=str(error))
            raise
        finally:
            write_json(report, record)
    print(json.dumps({'status': record['status'], 'report': str(report),
                      'output': str(output), 'checked_files': record['checked_files']}, indent=2))


if __name__ == '__main__':
    main()


