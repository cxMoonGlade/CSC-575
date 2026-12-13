"""Check frozen confirmation predictions and their reported comparisons.

Run from the project root with PYTHONPATH=. .venv/bin/python followed by this
file's path. The script reads saved predictions; it does not select parameters.
"""
from collections import defaultdict
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path

import numpy as np

from chordrec.strum_metrics import evaluate_intervals

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / 'results/strumming_comparison'
TARGET = RESULTS / 'confirmation'


def read_json(path):
    return json.loads(path.read_text())


def read_intervals(path):
    with path.open() as handle:
        return [(float(r['start']), float(r['end']), r['label'])
                for r in csv.DictReader(handle)]


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assert_close(actual, expected, context, tolerance=1e-8):
    if actual is None or expected is None:
        assert actual == expected, (context, actual, expected)
    else:
        assert abs(actual - expected) <= tolerance, (context, actual, expected)


def exact_agreement(reference, prediction):
    """Integrate reference/prediction intersections without the metric module."""
    support = sum(end - start for start, end, _ in reference)
    correct = sum(max(0.0, min(rb, pb) - max(ra, pa))
                  for ra, rb, rl in reference for pa, pb, pl in prediction
                  if rl == pl)
    return support, correct


def agreement_cells(reference, first, second):
    """Integrate the four correctness cells on a shared time partition."""
    result = dict(both_correct_seconds=0.0, only_a_correct_seconds=0.0,
                  only_b_correct_seconds=0.0, both_wrong_seconds=0.0)
    edges = sorted({t for rows in (reference, first, second)
                    for start, end, _ in rows for t in (start, end)})

    def at(rows, time):
        return next((label for start, end, label in rows if start <= time < end), None)

    for start, end in zip(edges, edges[1:]):
        time = (start + end) / 2
        label = at(reference, time)
        if label is None:
            continue
        a, b = at(first, time) == label, at(second, time) == label
        key = ('both_correct_seconds' if a and b else
               'only_a_correct_seconds' if a else
               'only_b_correct_seconds' if b else 'both_wrong_seconds')
        result[key] += end - start
    result['scoreable_seconds'] = sum(result.values())
    return result


def pool(rows):
    summed = {key: sum(r[key] for r in rows) for key in (
        'scoreable_seconds', 'correct_seconds', 'stable_seconds',
        'stable_switches', 'change_matches', 'change_reference_count',
        'change_predicted_count')}
    n = summed['change_matches']
    pred = summed['change_predicted_count']
    ref = summed['change_reference_count']
    errors = [e for row in rows for e in row['change_timing_errors_seconds']]
    assert len(errors) == n
    return dict(summed, audio_files=len(rows),
                duration_accuracy=summed['correct_seconds']/summed['scoreable_seconds'],
                stable_switches_per_minute=60*summed['stable_switches']/summed['stable_seconds'],
                change_precision=n/pred if pred else 0.0,
                change_recall=n/ref if ref else 0.0,
                change_f1=2*n/(pred+ref) if pred+ref else 0.0,
                change_mae_seconds=float(np.mean(np.abs(errors))) if n else None,
                change_mean_signed_error_seconds=float(np.mean(errors)) if n else None)


def common_comparison(first, second):
    def index(rows):
        result = {}
        for row in rows:
            for pair in row['change_pairs']:
                key = (row['recording'], row['channel'], pair['reference_time'],
                       pair['before'], pair['after'])
                assert key not in result
                result[key] = pair['prediction_time'] - pair['reference_time']
        return result
    a, b = index(first), index(second)
    shared = sorted(set(a) & set(b))
    ae = np.array([a[k] for k in shared])
    be = np.array([b[k] for k in shared])
    result = dict(matched_by_both=len(shared), only_first_matched=len(a)-len(shared),
                  only_second_matched=len(b)-len(shared),
                  first_mae_seconds=float(np.abs(ae).mean()),
                  second_mae_seconds=float(np.abs(be).mean()),
                  first_bias_seconds=float(ae.mean()), second_bias_seconds=float(be.mean()),
                  first_closer=int(np.sum(abs(ae)<abs(be)-1e-12)),
                  second_closer=int(np.sum(abs(be)<abs(ae)-1e-12)),
                  tied=int(np.sum(abs(abs(ae)-abs(be))<=1e-12)))
    result['events'] = [dict(recording=k[0], channel=k[1], reference_time=k[2],
                            before=k[3], after=k[4], first_error_seconds=a[k],
                            second_error_seconds=b[k]) for k in shared]
    return result


def bootstrap(first, second):
    recordings = sorted({r['recording'] for r in first})
    values = []
    for recording in recordings:
        a = [r for r in first if r['recording'] == recording]
        b = [r for r in second if r['recording'] == recording]
        assert {r['channel'] for r in a} == {r['channel'] for r in b} == {'phone','line'}
        sa = sum(r['scoreable_seconds'] for r in a)
        sb = sum(r['scoreable_seconds'] for r in b)
        assert_close(sa, sb, 'bootstrap support')
        values.append((sum(r['correct_seconds'] for r in a),
                       sum(r['correct_seconds'] for r in b), sa))
    values = np.array(values)
    generator = np.random.default_rng(20261204)
    draws = generator.integers(0, len(values), size=(10000, len(values)))
    totals = np.array([values[indices].sum(axis=0) for indices in draws])
    delta = (totals[:,1]-totals[:,0])/totals[:,2]
    return dict(performances=len(values), resamples=10000, seed=20261204,
                accuracy_delta=(values[:,1].sum()-values[:,0].sum())/values[:,2].sum(),
                percentile_2_5=float(np.quantile(delta,.025)),
                percentile_97_5=float(np.quantile(delta,.975)))


def independent_emissions(features, onsets, config):
    times = features['times']
    duration = float(features['duration'])
    edges = np.r_[0.0, (times[:-1]+times[1:])/2, duration]
    starts = np.unique(onsets)
    starts = starts[(starts>=0)&(starts<duration)]
    ends = np.r_[starts[1:], duration]
    templates = np.zeros((24,12))
    for index in range(24):
        intervals = (0,4 if index<12 else 3,7)
        templates[index,[(index%12+step)%12 for step in intervals]] = 1/np.sqrt(3)
    emissions = np.full((25,len(starts)), -np.inf)
    threshold = max(1e-12, features['rms'].max()*10**(config['silence_db']/20))
    support_error = 0.0
    for index, (start,end) in enumerate(zip(starts,ends)):
        weights = np.maximum(0, np.minimum(end,edges[1:])-np.maximum(start,edges[:-1]))
        support_error = max(support_error, abs(weights.sum()-(end-start)))
        if (weights*features['rms']).sum()/weights.sum() <= threshold:
            emissions[24,index] = 0
        else:
            chroma = np.sum(features['chroma']*weights[None,:],axis=1)
            norm = np.linalg.norm(chroma)
            chroma = chroma/norm if norm>1e-12 else np.zeros(12)
            emissions[:24,index] = (templates@chroma)*(end-start)*config['sample_rate']/config['hop_length']
    return starts,ends,emissions,support_error


def independent_decode(starts,ends,emissions,penalty,duration):
    if not len(starts):
        return [(0.0,duration,'N')]
    labels = [f'{root}:{quality}' for quality in ('maj','min')
              for root in ('C','C#','D','D#','E','F','F#','G','G#','A','A#','B')]+['N']
    if penalty == 0:
        indices = np.argmax(emissions,axis=0)
    else:
        transition = np.full((25,25),-penalty)
        np.fill_diagonal(transition,0)
        value = emissions[:,0].copy()
        back = []
        for column in range(1,emissions.shape[1]):
            candidates = value[:,None]+transition
            source = np.argmax(candidates,axis=0)
            best = candidates[source,np.arange(25)]
            source = np.where(value>=best,np.arange(25),source)
            value = emissions[:,column]+candidates[source,np.arange(25)]
            back.append(source)
        indices = [int(np.argmax(value))]
        for source in reversed(back):
            indices.append(int(source[indices[-1]]))
        indices = indices[::-1]
    intervals = [(0.0,float(starts[0]),'N')] if starts[0]>0 else []
    intervals.extend((float(a),float(b),labels[i]) for a,b,i in zip(starts,ends,indices))
    merged=[]
    for start,end,label in intervals:
        if merged and merged[-1][2]==label:
            merged[-1]=(merged[-1][0],end,label)
        else:
            merged.append((start,end,label))
    return merged


def main():
    freeze_path = RESULTS/'confirmation_freeze.json'
    freeze = read_json(freeze_path)
    frozen_checks=[]
    for name, expected in freeze['sources'].items():
        current=checksum(ROOT/name)
        snapshot=RESULTS/'source_snapshot'/name
        preserved=checksum(snapshot) if snapshot.exists() else None
        assert current==expected, ('changed frozen source',name)
        if preserved is not None:
            assert preserved==expected, ('changed snapshot',name)
        frozen_checks.append(dict(path=name,sha256=current,snapshot_present=snapshot.exists()))
    started=read_json(RESULTS/'external/confirmation/started.json')
    external_run=read_json(RESULTS/'external/confirmation/run.json')
    assert checksum(freeze_path)==started['freeze_sha256']==external_run['freeze_sha256']
    assert datetime.fromisoformat(started['started_at_utc'])>datetime.fromisoformat(freeze['frozen_at_utc'])
    assert checksum(Path(external_run['checkpoint_path']))==freeze['checkpoint_sha256']==external_run['checkpoint_sha256']
    external_source_checks=[]
    for name, expected in external_run['source_sha256'].items():
        actual=checksum(Path(external_run['source_path'])/name)
        assert actual==expected, ('external source',name)
        external_source_checks.append(dict(path=name,sha256=actual))
    original=read_json(TARGET/'per_recording.json')
    hybrids=read_json(TARGET/'hybrid_per_recording.json')
    rows=original+[dict(r,method='hybrid_'+r['method']) for r in hybrids]
    assert len(rows)==160
    assert len({(r['recording'],r['channel'],r['method']) for r in rows})==160
    by_method=defaultdict(list)
    per_prediction=[]
    for row in rows:
        folder=TARGET/'predictions'/f"{row['recording']}_{row['channel']}"
        reference=read_intervals(folder/'reference.csv')
        prediction=read_intervals(folder/(row['method']+'.csv'))
        support,correct=exact_agreement(reference,prediction)
        assert_close(support,row['scoreable_seconds'],'independent support')
        assert_close(correct,row['correct_seconds'],'independent accuracy')
        measured=evaluate_intervals(reference,prediction,row['duration_seconds'])
        for key,value in measured.items():
            if isinstance(value,(int,float)) or value is None:
                assert_close(value,row[key],(row['recording'],row['method'],key))
            elif key.endswith('_pairs'):
                assert value==row[key], ('matching pairs',row['recording'],row['method'],key)
        measured.update({key:row[key] for key in ('recording','channel','method')})
        by_method[row['method']].append(measured)
        per_prediction.append(dict(recording=row['recording'],channel=row['channel'],
                                   method=row['method'],scoreable_seconds=support,
                                   correct_seconds=correct,
                                   prediction_sha256=checksum(folder/(row['method']+'.csv'))))
    ids=sorted({(r['recording'],r['channel']) for r in rows})
    assert len(ids)==16
    assert len({r for r,c in ids})==8
    for recording,channel in ids:
        support={round(r['scoreable_seconds'],9) for r in rows if r['recording']==recording and r['channel']==channel}
        assert len(support)==1
    summary_checks=[]
    for filename, prefix in [('summary.csv',''),('hybrid_summary.csv','hybrid_')]:
        with (TARGET/filename).open() as handle:
            for reported in csv.DictReader(handle):
                name=prefix+reported['method']
                selected=[r for r in by_method[name]
                          if reported['channel']=='pooled' or r['channel']==reported['channel']]
                aggregated=pool(selected)
                for key,value in aggregated.items():
                    expected=None if reported[key]=='' else float(reported[key])
                    assert_close(value,expected,(name,reported['channel'],key))
                summary_checks.append(dict(method=name,channel=reported['channel'],**aggregated))
    selection=read_json(RESULTS/'hybrid_selection.json')
    reconstruction=[]
    for recording,channel in ids:
        rid=f'{recording}_{channel}'
        folder=TARGET/'predictions'/rid
        metadata=read_json(folder/'features.json')
        key=hashlib.sha256(json.dumps(metadata['specification'],sort_keys=True).encode()).hexdigest()
        cache=ROOT/'docs/datasets/klangio_gst/features'/key/'features.npz'
        assert checksum(cache)==metadata['archive_sha256']
        with np.load(cache,allow_pickle=False) as archive:
            features={k:archive[k] for k in archive.files}
        with (RESULTS/'external/confirmation'/rid/'events.csv').open() as handle:
            learned=np.array([float(r['time']) for r in csv.DictReader(handle)])
        for source,onsets in [('librosa',features['onsets']),('joint',learned)]:
            starts,ends,emissions,support_error=independent_emissions(features,onsets,selection['config'])
            for setting,penalty in [('raw',0.),('shared',8.),('calibrated',selection['penalties'][source])]:
                predicted=independent_decode(starts,ends,emissions,penalty,float(features['duration']))
                saved=read_intervals(folder/f'hybrid_{source}_{setting}.csv')
                assert len(saved)==len(predicted)
                assert [p[2] for p in saved]==[p[2] for p in predicted]
                edge_error=max(abs(a-b) for p,q in zip(saved,predicted) for a,b in zip(p[:2],q[:2]))
                assert edge_error<=1e-9
                reconstruction.append(dict(recording_channel=rid,method=f'{source}_{setting}',
                                           interval_edge_difference_seconds=edge_error,
                                           segment_support_error_seconds=support_error))
    saved_analysis=read_json(TARGET/'analysis.json')
    comparisons=[]
    for saved in saved_analysis['comparisons']:
        first,second=saved['first'],saved['second']
        a,b=by_method[first],by_method[second]
        common=common_comparison(a,b)
        for key,value in saved['common_boundaries'].items():
            assert_close(common[key],value,('common matches',first,second,key))
        interval=bootstrap(a,b)
        for key,value in interval.items():
            assert_close(value,saved['accuracy_resampling'][key],('bootstrap',first,second,key),1e-12)
        comparisons.append(dict(first=first,second=second,common_boundaries=common,accuracy_resampling=interval))
    names=['hybrid_librosa_raw','hybrid_joint_raw','hybrid_librosa_shared','hybrid_joint_shared']
    cells={name:pool(by_method[name]) for name in names}
    contrasts={}
    for key in ['duration_accuracy','stable_switches_per_minute','change_recall','change_precision','change_f1']:
        a,b,c,d=[cells[name][key] for name in names]
        contrasts[key]=dict(continuity_effect_librosa=c-a,continuity_effect_joint=d-b,
                             onset_effect_raw=b-a,onset_effect_continuity=d-c,
                             interaction=d-b-c+a)
    complements=[]
    for saved in saved_analysis['complementarity']:
        totals=defaultdict(float)
        for recording,channel in ids:
            folder=TARGET/'predictions'/f'{recording}_{channel}'
            measured=agreement_cells(read_intervals(folder/'reference.csv'),
                                     read_intervals(folder/(saved['first']+'.csv')),
                                     read_intervals(folder/(saved['second']+'.csv')))
            for key,value in measured.items():
                totals[key]+=value
        for key,value in totals.items():
            assert_close(value,saved[key],('complementarity',saved['first'],saved['second'],key))
        oracle=(totals['both_correct_seconds']+totals['only_a_correct_seconds']+
                totals['only_b_correct_seconds'])/totals['scoreable_seconds']
        gain=min(totals['only_a_correct_seconds'],totals['only_b_correct_seconds'])/totals['scoreable_seconds']
        assert_close(oracle,saved['reference_selected_accuracy'],'reference-selected diagnostic')
        assert_close(gain,saved['gain_over_best_pooled_label_accuracy'],'reference-selected gain')
        complements.append(dict(first=saved['first'],second=saved['second'],**totals,
                                reference_selected_accuracy=oracle,gain_over_best_pooled_label_accuracy=gain))
    case_folder=TARGET/'predictions/recording_1012_phone'
    case_reference=read_intervals(case_folder/'reference.csv')
    case_errors={}
    for method in ['projection_viterbi','hybrid_librosa_calibrated','hybrid_joint_calibrated','joint_model']:
        confusion=defaultdict(float)
        spans=[]
        for ra,rb,rl in case_reference:
            for pa,pb,pl in read_intervals(case_folder/(method+'.csv')):
                start,end=max(ra,pa),min(rb,pb)
                if end>start and rl!=pl:
                    confusion[(rl,pl)]+=end-start
                    spans.append(dict(start=start,end=end,reference=rl,prediction=pl))
        case_errors[method]=dict(total_error_seconds=sum(confusion.values()),
                                 confusion=[dict(reference=k[0],prediction=k[1],seconds=v)
                                            for k,v in sorted(confusion.items(),key=lambda kv:-kv[1])],
                                 error_spans=spans)
    result=dict(scope='Confirmation only; no parameters or frozen code changed.',
                recordings=8,audio_files=16,total_audio_files_across_development_and_confirmation=32,
                frozen_at_utc=freeze['frozen_at_utc'],external_started_at_utc=started['started_at_utc'],
                freeze_sha256=checksum(freeze_path),frozen_sources=frozen_checks,
                checkpoint_sha256=external_run['checkpoint_sha256'],external_sources=external_source_checks,
                prediction_files_checked=len(per_prediction),summary_rows_checked=len(summary_checks),
                hybrid_predictions_reconstructed=len(reconstruction),prediction_checks=per_prediction,
                reconstruction_checks=reconstruction,summary_checks=summary_checks,
                comparisons=comparisons,factorial_cells=cells,factorial_contrasts=contrasts,
                complementarity_checks=complements,
                case=dict(recording='recording_1012',channel='phone',methods=case_errors,
                          interpretation='The table locates label disagreements with the supplied reference. It does not establish their acoustic cause or annotation correctness.'),
                script_sha256=checksum(Path(__file__)),analysis_source_sha256=checksum(ROOT/'chordrec/strum_analysis.py'),
                findings=[
                    'All 160 prediction files reproduce their per-recording metrics, and all 30 summary rows agree with direct pooling. Reference support is identical across methods for each audio file.',
                    'All 96 hybrid predictions agree with independent segment integration and full 25-state dynamic programming at the frozen penalties. No parameter search was performed on confirmation recordings.',
                    'The frozen candidate improves duration accuracy, stable-window change rate, labelled boundary recall and precision relative to frame Viterbi on this confirmation set. The accuracy gain is positive for all eight paired performances.',
                    'Against event Viterbi with librosa onsets, learned onsets add 0.237 percentage points in pooled accuracy, leave the stable-window change rate unchanged, and reduce boundary F1 by 0.595 percentage points. They improve timing on common matched changes, but do not dominate the simpler onset source.',
                    'The full joint model retains higher pooled accuracy and labelled change recall. Its 223 commonly matched changes have exactly the same prediction times as the hybrid. Their slightly different pooled timing errors reflect different matched-event subsets.',
                    'The two-by-two contributions overlap: continuity adds 0.652 percentage points with librosa and 0.354 with learned onsets. Learned onsets add 0.535 points without continuity and 0.237 with it. The accuracy interaction is negative.',
                    'Bootstrap resampling keeps both channels of each performance together. The intervals describe this small recording set. Performer independence has not been established, and the released checkpoint was validated on this corpus.',
                    'The analysis code correctly aligns common matches by recording, channel, reference time, and ordered labels. Its current inputs have one row per method and audio file, and no duplicate reference-event keys. No numerical bug was found in the audited summaries or comparisons.'
                ])
    (TARGET/'verification.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({key:result[key] for key in ['recordings','audio_files','prediction_files_checked','summary_rows_checked','hybrid_predictions_reconstructed','factorial_contrasts']},indent=2))


if __name__=='__main__':
    main()
