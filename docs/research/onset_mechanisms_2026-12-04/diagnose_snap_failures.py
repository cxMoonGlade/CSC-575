"""Inspect timing failures after confirmation without changing predictions.

The diagnostic follows original boundary IDs for reference changes matched by
constant shift but missed by onset snapping. Annotation proximity describes the
saved rule's choices; it does not establish the acoustic cause of an error.
"""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

from chordrec.strum_data import read_strums

ROOT = Path(__file__).resolve().parents[3]
STUDY = ROOT / 'results/onset_mechanisms'
DIRECTORY = STUDY / 'confirmation'
TOLERANCE = .1


def main():
    rows = json.loads((DIRECTORY/'per_recording.json').read_text())
    movements = json.loads((DIRECTORY/'boundary_moves.json').read_text())
    selection = json.loads((STUDY/'selection.json').read_text())
    manifest = json.loads((ROOT/'docs/datasets/klangio_onset_mechanisms/manifest.json').read_text())
    annotations = {row['recording']: ROOT/row['annotation'] for row in manifest['records']}
    input_paths = [DIRECTORY/'per_recording.json', DIRECTORY/'boundary_moves.json',
                   STUDY/'selection.json',
                   ROOT/'docs/datasets/klangio_onset_mechanisms/manifest.json',
                   *annotations.values()]
    metrics = {(row['recording'], row['channel'], row['method']): row for row in rows}
    move_by_id = {(row['recording'], row['channel'], row['method'], row['boundary_id']): row
                  for row in movements}
    outputs = {}
    for source in ('simple', 'learned'):
        method = 'snap_'+source
        cases = []
        for recording, channel in sorted({(r['recording'], r['channel']) for r in rows}):
            a = metrics[recording, channel, 'constant_shift']
            b = metrics[recording, channel, method]
            key = lambda pair: (pair['reference_time'], pair['before'], pair['after'])
            missing = {key(pair) for pair in a['change_pairs']} - {key(pair) for pair in b['change_pairs']}
            events = read_strums(annotations[recording])
            move_rows = [row for row in movements if row['recording'] == recording
                         and row['channel'] == channel and row['method'] == 'constant_shift']
            detected = None
            if source == 'learned':
                path = STUDY/'external/confirmation'/f'{recording}_{channel}'/'events.csv'
                input_paths.append(path)
                with path.open() as handle:
                    detected = [float(row['time']) for row in csv.DictReader(handle)]
            for pair in a['change_pairs']:
                if key(pair) not in missing:
                    continue
                candidates = [row for row in move_rows
                              if abs(row['adjusted_time']-pair['prediction_time']) <= 1e-9
                              and row['before'] == pair['before'] and row['after'] == pair['after']]
                if len(candidates) != 1:
                    raise ValueError('Matched change does not identify one original boundary')
                shifted = candidates[0]
                snapped = move_by_id[recording, channel, method, shifted['boundary_id']]
                nearest = min(range(len(events)), key=lambda i: abs(events[i].time-snapped['adjusted_time']))
                event = events[nearest]
                distance = abs(event.time-snapped['adjusted_time'])
                repeat = (nearest > 0 and event.label is not None
                          and event.label == events[nearest-1].label
                          and event.time-events[nearest-1].time <= 2)
                if distance > TOLERANCE:
                    category = 'no_annotated_event_within_100ms'
                elif repeat:
                    category = 'near_annotated_repeated_strum'
                else:
                    category = 'near_annotated_change_or_span_edge'
                row = {'recording': recording, 'channel': channel,
                       'boundary_id': shifted['boundary_id'], 'before': pair['before'], 'after': pair['after'],
                       'reference_time': pair['reference_time'],
                       'original_time': shifted['original_time'],
                       'shift_time': shifted['adjusted_time'], 'snap_time': snapped['adjusted_time'],
                       'shift_error_seconds': shifted['adjusted_time']-pair['reference_time'],
                       'snap_error_seconds': snapped['adjusted_time']-pair['reference_time'],
                       'snap_displacement_seconds': snapped['shift_seconds'],
                       'nearest_annotation_time': event.time, 'nearest_annotation_label': event.label,
                       'annotation_distance_seconds': distance, 'annotation_category': category,
                       'within_target_tolerance_but_not_matched': abs(snapped['adjusted_time']-pair['reference_time']) <= TOLERANCE+1e-12}
                if detected is not None:
                    eligible = [time for time in detected
                                if snapped['cell_start'] < time < snapped['cell_end']
                                and abs(time-snapped['original_time']) <= selection['radii'][source]]
                    target = [time for time in eligible if abs(time-pair['reference_time']) <= TOLERANCE]
                    row.update(eligible_onsets=eligible, eligible_onsets_near_target=target,
                               target_alternative_available=bool(target))
                    if eligible:
                        nearest_detected = min(eligible, key=lambda time: (abs(time-snapped['original_time']), time))
                        if abs(nearest_detected-snapped['adjusted_time']) > 1e-9:
                            raise ValueError('Saved snap differs from its nearest eligible detected onset')
                cases.append(row)
        counts = Counter(row['annotation_category'] for row in cases)
        outputs[source] = {'shift_only_matched_changes': len(cases),
                           'annotation_categories': dict(counts),
                           'snap_unchanged': sum(abs(row['snap_displacement_seconds']) <= 1e-12 for row in cases),
                           'within_target_tolerance_but_not_matched': sum(row['within_target_tolerance_but_not_matched'] for row in cases),
                           'cases': cases}
        if source == 'learned':
            outputs[source]['target_alternative_available'] = sum(row['target_alternative_available'] for row in cases)
            outputs[source]['near_repeat_with_target_alternative'] = sum(
                row['annotation_category'] == 'near_annotated_repeated_strum' and row['target_alternative_available']
                for row in cases)
    result = {'scope': 'Post-confirmation descriptive diagnosis. No new predictions, parameter selection or primary-contrast changes.',
              'selection': 'Reference changes matched within 100 ms by constant shift but not matched by the corresponding snapping method.',
              'annotation_rule': 'The closest annotated event is a repeated strum when it retains the preceding supported chord label across a gap no longer than 2 s. Events more than 100 ms away are reported separately.',
              'interpretation': 'Proximity to an annotated repeated strum describes which event the saved nearest-onset rule selected. Annotation correctness and the acoustic cause are not resolved by this comparison.',
              'sources': outputs,
              'input_sha256': {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                               for path in sorted(set(input_paths))},
              'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (DIRECTORY/'snap_failure_diagnostic.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({source:{k:v for k,v in value.items() if k!='cases'}
                      for source,value in outputs.items()},indent=2))


if __name__ == '__main__':
    main()
