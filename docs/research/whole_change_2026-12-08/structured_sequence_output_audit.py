"""Independent complete-output metrics after audited conditional sequence success."""
from __future__ import annotations
import argparse
from collections import defaultdict
from datetime import datetime
import importlib.util
import importlib.metadata
import json
from pathlib import Path
import time
import traceback
import numpy as np

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];BASE=ROOT/'results/whole_change'
spec=importlib.util.spec_from_file_location('sequence_output_audit_io',HERE/'whole_action_targets_audit.py')
io=importlib.util.module_from_spec(spec);spec.loader.exec_module(io)
from chordrec.complement_decode import path_intervals
from chordrec.strum_metrics import evaluate_intervals
require=io.require
METHODS=('joint_model','E_sequence','E_P_sequence')
TOTALS=('correct_seconds','scoreable_seconds','stable_seconds','stable_switches','change_matches','change_reference_count','boundary_matches','boundary_reference_count')
NUMERIC_DIFFERENCES=[]


def compare(actual,expected,where):
    """Strict structure/flags/counts; only floating scalar metrics have a 1e-9 allowance."""
    if isinstance(expected,dict):
        require(isinstance(actual,dict) and actual.keys()==expected.keys(),where+' fields')
        for k,v in expected.items():compare(actual[k],v,where+'/'+k)
    elif isinstance(expected,(list,tuple)):
        require(isinstance(actual,(list,tuple)) and len(actual)==len(expected),where+' length')
        for i,(a,b) in enumerate(zip(actual,expected)):compare(a,b,where+'/'+str(i))
    elif expected is None or isinstance(expected,bool):require(actual is expected,where)
    elif isinstance(expected,float):NUMERIC_DIFFERENCES.append(io.close(actual,expected,where,atol=1e-9))
    else:require(actual==expected,where)


def baseline(current,prior):
    for key,value in current.items():
        require(key in prior,'Original metric field '+key);compare(prior[key],value,'Original metric/'+key)
    for key in ('change_pairs','boundary_pairs','stable_switch_times'):
        require(current[key]==prior[key],'Exact original assignment/'+key)


def identity_trace(before,after,kind):
    result=io.trace(before,after,kind)
    key='change_pairs' if kind=='labelled' else 'boundary_pairs'
    old=sorted(before[key],key=lambda p:io.identity(p,kind));new={io.identity(p,kind):p for p in after[key]}
    result['previous_matches']=[{**p,'reference_still_matched':io.identity(p,kind) in new,
        'new_prediction_time':new[io.identity(p,kind)]['prediction_time'] if io.identity(p,kind) in new else None} for p in old]
    return result


def comparison(original,metric):
    labelled=identity_trace(original,metric,'labelled');timing=identity_trace(original,metric,'timing')
    return dict(correct_seconds_delta=metric['correct_seconds']-original['correct_seconds'],stable_switches_delta=metric['stable_switches']-original['stable_switches'],
        labelled_matches_delta=metric['change_matches']-original['change_matches'],timing_matches_delta=metric['boundary_matches']-original['boundary_matches'],
        labelled_trace=labelled,timing_trace=timing,duration_preserved=metric['correct_seconds']>=original['correct_seconds']-1e-9,
        labelled_identities_preserved=not labelled['lost'],timing_identities_preserved=not timing['lost'])


def score_record(record,times,paths,reference,old_metric):
    intervals={m:path_intervals(times,paths[m],record['duration']) for m in METHODS}
    original=evaluate_intervals(reference,intervals['joint_model'],record['duration'],tolerance=.1,stable_margin=.1)
    baseline(original,old_metric);rows=[]
    for method in METHODS:
        metric=original if method=='joint_model' else evaluate_intervals(reference,intervals[method],record['duration'],tolerance=.1,stable_margin=.1)
        rows.append(dict(id=record['id'],dataset=record['dataset'],group=record['fit_group'],fold=record['fold'],method=method,
            intervals=intervals[method],metrics=metric,original=original,**comparison(original,metric)))
    return rows


def summary_from_rows(rows):
    partitions=defaultdict(list)
    for row in rows:
        for level,name in (('dataset',row['dataset']),('source_group',row['group'])):partitions[level,name,row['method']].append(row)
    output=[]
    for (level,name,method),selected in sorted(partitions.items()):
        totals={k:sum(r['metrics'][k] for r in selected) for k in TOTALS};prior={k:sum(r['original'][k] for r in selected) for k in TOTALS}
        traces={kind+'_identity_'+operation:sum(len(r[kind+'_trace'][operation]) for r in selected) for kind in ('labelled','timing') for operation in ('lost','new','reassigned')}
        safe=not any(r['labelled_trace']['lost'] or r['timing_trace']['lost'] for r in selected)
        strict=bool(totals['scoreable_seconds']>0 and totals['stable_switches']<prior['stable_switches'] and totals['correct_seconds']>=prior['correct_seconds']-1e-9 and safe)
        output.append(dict(level=level,name=name,method=method,records=len(selected),groups=len({r['group'] for r in selected}),**totals,original=prior,
            duration_accuracy=totals['correct_seconds']/totals['scoreable_seconds'] if totals['scoreable_seconds'] else None,
            zero_support_records=sum(r['metrics']['scoreable_seconds']==0 for r in selected),**traces,
            correct_seconds_delta=totals['correct_seconds']-prior['correct_seconds'],stable_switches_delta=totals['stable_switches']-prior['stable_switches'],
            files_losing_labelled_ids=[r['id'] for r in selected if r['labelled_trace']['lost']],files_losing_timing_ids=[r['id'] for r in selected if r['timing_trace']['lost']],strong_output_criterion=strict))
    passes={m:all(any(r['level']=='dataset' and r['name']==d and r['method']==m and r['strong_output_criterion'] for r in output) for d in ('klangio','idmt')) for m in METHODS[1:]}
    return dict(rows=output,complete_goal_by_method=passes,joint_candidate_passes=passes['E_P_sequence'],control_cannot_rescue_candidate=True)


def verify_marker(inputs,study,name,expected,folder,freeze_sha):
    result=inputs.read(study/(name+'_complete.json'))
    require(result['status']=='complete' and result['freeze_sha256']==freeze_sha,'Completed frozen stage '+name)
    require(set(result['artifacts'])==expected=={io.relative(p) for p in folder.rglob('*') if p.is_file()},'Exact '+name+' files')
    inputs.verify(result['artifacts']);return result


def audit(study,output):
    started=time.perf_counter();inputs=io.Inputs();NUMERIC_DIFFERENCES.clear()
    for p in (Path(__file__),ROOT/'tests/test_structured_sequence_output_audit.py',HERE/'whole_action_targets_audit.py'):inputs.track(p)
    own=inputs.read(HERE/'structured_sequence_output_audit_pre_execution_tests.json');inputs.verify(own['sources'])
    require(own['status']=='passed' and own['sources_unchanged'] and own['errors']==own['failures']==0
        and own['sources'].get(io.relative(Path(__file__)))==io.digest(Path(__file__))
        and own['sources'].get('tests/test_structured_sequence_output_audit.py')==io.digest(ROOT/'tests/test_structured_sequence_output_audit.py'),'Formal independent source-bound tests')
    frozen=inputs.read(study/'freeze.json');freeze_sha=io.digest(study/'freeze.json')
    require(frozen['schema']=='structured_sequence_v1','Correct study generation')
    inputs.verify(frozen['sources']);inputs.verify(frozen['inputs']);inputs.verify(frozen['test_record'])
    require(frozen['versions']=={k:importlib.metadata.version(k) for k in frozen['versions']},'Fixed numerical versions')
    for name,sha in frozen['sources'].items():inputs.track(study/'source_snapshot'/name,sha)
    manifest=inputs.read(study/'manifest.json',frozen['manifest_sha256']);records=manifest['records']
    require(len(records)==418 and len({r['id'] for r in records})==418 and len(manifest['groups'])==145 and manifest['fits']==10,'All original natural records/groups')
    marks={}
    for name,folder,names in (
        ('observation',study/'observations',[r['id']+'.npz' for r in records]+['inventory.json']),
        ('target',study/'targets',[r['id']+'.npz' for r in records]+['inventory.json']),
        ('prediction',study/'predictions',[m+'/'+r['id']+'.npz' for r in records for m in METHODS[1:]]+[f'fold_{f}_{m}.json' for f in range(5) for m in METHODS[1:]]),
        ('evaluation',study/'evaluation',['records.json','summary.json']),
        ('full_output',study/'full_output',['records/'+r['id']+'.json' for r in records]+['summary.json','costs.json'])):
        marks[name]=verify_marker(inputs,study,name,{io.relative(folder/p) for p in names},folder,freeze_sha)
    for child,parent in (('target','observation'),('prediction','target'),('evaluation','prediction'),('full_output','evaluation')):
        require(marks[child][parent+'_complete_sha256']==io.digest(study/(parent+'_complete.json')),'Same stage lineage')
    require(marks['evaluation']['primary_passes'] is True and inputs.read(study/'evaluation/summary.json')['primary_passes'] is True,'Primary criterion passed before output evaluation')
    require(marks['full_output']['prediction_complete_sha256']==io.digest(study/'prediction_complete.json') and marks['prediction']['fits']==10 and marks['prediction']['output_paths']==836,'Same complete prediction generation')
    # The separately audited chain calculations and MAP supply numerical evidence;
    # this auditor deliberately does not optimize or replay that model.
    conditional=bind_conditional_audit(inputs,study,freeze_sha)
    rows=[]
    for rec in records:
        observed=inputs.arrays(study/'observations'/(rec['id']+'.npz'));times=observed['times'];paths={'joint_model':observed['original']}
        require(len(times)==rec['event_count'] and np.array_equal(paths['joint_model'],np.argmax(observed['neural'],axis=1)),'Original E labels and event geometry')
        for method in METHODS[1:]:
            array=inputs.arrays(study/'predictions'/method/(rec['id']+'.npz'));fit=inputs.read(study/'predictions'/f"fold_{rec['fold']}_{method}.json")
            require(np.array_equal(array['times'],times) and np.array_equal(array['theta'],fit['theta']) and rec['id'] in fit['heldout_records']
                and rec['fit_group'] not in fit['training_groups'] and fit['accepted'] is True,'Own audited held-out path')
            paths[method]=array['path']
        require(rec['reference'] in frozen['inputs'],'Frozen original reference')
        reference=inputs.read(io.path_of(rec['reference']),frozen['inputs'][rec['reference']]);require(reference['id']==rec['id'],'Reference ownership')
        fresh=score_record(rec,times,paths,reference['reference'],reference['old_joint_metrics'])
        saved=inputs.read(study/'full_output/records'/(rec['id']+'.json'));compare(saved,fresh,'Complete per-file output')
        for actual,expected in zip(saved,fresh):
            for key in ('labelled_trace','timing_trace'):require(actual[key]==expected[key],'Exact complete reference ID trace')
            for key in ('change_pairs','boundary_pairs','stable_switch_times'):require(actual['metrics'][key]==expected['metrics'][key],'Exact current matching assignments')
        rows.extend(fresh)
    require(len(rows)==1254 and marks['full_output']['records']==418 and marks['full_output']['method_rows']==1254,'All three full paths per recording')
    summary=summary_from_rows(rows);compare(inputs.read(study/'full_output/summary.json'),summary,'Independent full-output summaries')
    require(marks['full_output']['joint_candidate_passes']==summary['joint_candidate_passes'],'Exact joint-only goal decision')
    costs=inputs.read(study/'full_output/costs.json')
    process_path=BASE/'structured_sequence_full_output_time.txt';inputs.track(process_path);inputs.track(BASE/'structured_sequence_full_output.log');process=io.timer(process_path)
    require(process['exit_status']==0,'Completed actual full-output process')
    io.save(output/'recomputed_summary.json',summary);io.save(output/'input_hashes.json',inputs.hashes)
    result=dict(status='passed',source_sha256=io.digest(Path(__file__)),study_freeze_sha256=freeze_sha,records=418,groups=145,method_rows=1254,verified_files=len(inputs.hashes),
        conditional_audit_run_sha256=conditional,joint_candidate_passes=summary['joint_candidate_passes'],complete_goal_by_method=summary['complete_goal_by_method'],
        scope='Canonical interval/matcher recomputation and independent identity traces/aggregation only. No optimizer, feature extraction, target repair or MAP recomputation.',
        exact_baseline_assignments=True,continuous_metric_atol=1e-9,identity_or_decision_tolerance=0.,full_output_process=process,producer_phase_seconds_nested=costs,formal_tests=own,
        max_continuous_metric_difference=max(NUMERIC_DIFFERENCES,default=0.),
        wall_seconds_before_final_write=time.perf_counter()-started)
    result['artifacts']={io.relative(p):io.digest(p) for p in output.iterdir() if p.is_file()};io.save(output/'run.json',result);return result


def bind_conditional_audit(inputs,study,freeze_sha):
    folder=study.parent/'structured_sequence_audit'
    process_path=study.parent/'structured_sequence_audit_process_binding.json'
    prerequisites=inputs.read(study.parent/'structured_sequence_full_output_prerequisites.json')
    required={io.relative(p) for p in (folder/'run.json',process_path,study/'freeze.json',study/'prediction_complete.json',study/'evaluation_complete.json',study.parent/'structured_sequence_environment_binding.json')}
    require(prerequisites['status']=='passed' and prerequisites['primary_passes'] is True and prerequisites['full_output_started'] is False
        and set(prerequisites['artifacts'])==required and datetime.fromisoformat(prerequisites['recorded_utc']).tzinfo is not None,'Recorded audited prerequisites before full-output execution')
    inputs.verify(prerequisites['artifacts'])
    process=inputs.read(process_path)
    require(process['status']=='passed','Completed independent conditional audit process')
    inputs.verify(process['artifacts'])
    for path in (folder/'run.json',folder/'input_hashes.json'):
        require(io.relative(path) in process['artifacts'],'Process-bound conditional audit artifact')
    run=inputs.read(folder/'run.json',process['artifacts'][io.relative(folder/'run.json')])
    require(run['status']=='passed' and run['primary_passes'] is True and run['study_freeze_sha256']==freeze_sha
        and run['manifest_sha256']==io.digest(study/'manifest.json') and run['prediction_complete_sha256']==io.digest(study/'prediction_complete.json')
        and run['evaluation_complete_sha256']==io.digest(study/'evaluation_complete.json')
        and run['counts']['records']==418 and run['counts']['groups']==145 and run['counts']['fits']==10 and run['counts']['paths']==836
        and run['optimization_called'] is False and run['full_output_effect_metrics_computed'] is False,'Audited same complete conditional generation')
    inputs.verify(run['sources']);inputs.verify(run['test_record']);inputs.verify(run['artifacts'])
    ledger=inputs.read(folder/'input_hashes.json',run['artifacts'][io.relative(folder/'input_hashes.json')])
    require(process['artifacts'][io.relative(folder/'input_hashes.json')]==run['artifacts'][io.relative(folder/'input_hashes.json')],'Same audited input ledger')
    for name in ('observation','target','prediction','evaluation'):
        marker_path=study/(name+'_complete.json');require(ledger.get(io.relative(marker_path))==io.digest(marker_path),'Conditional audit bound stage marker')
        marker=inputs.read(marker_path)
        require(all(ledger.get(p)==value for p,value in marker['artifacts'].items()),'Every scored artifact belongs to audited conditional generation')
    environment_path=study.parent/'structured_sequence_environment_binding.json'
    environment=inputs.read(environment_path,ledger[io.relative(environment_path)])
    require(environment['status']=='passed' and environment['study_freeze_sha256']==freeze_sha,'Bound supplementary environment')
    for name,value in environment['versions'].items():require(importlib.metadata.version(name)==value,'Current supplementary metric environment')
    old=inputs.read(BASE/'grouped_identity/freeze.json',environment['audited_source_freeze_sha256'])
    require(environment['versions']['mir_eval']==old['versions']['mir_eval'],'Original metric normalization dependency')
    return io.digest(folder/'run.json')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--study',type=Path,default=BASE/'structured_sequence');parser.add_argument('--output',type=Path,default=BASE/'structured_sequence_output_audit');args=parser.parse_args();started=time.perf_counter();args.output.mkdir(parents=True,exist_ok=False)
    try:
        result=audit(args.study,args.output);print(json.dumps({k:result[k] for k in ('status','records','method_rows','verified_files','joint_candidate_passes')}))
    except Exception as error:
        io.save(args.output/'run.json',dict(status='failed',error=str(error),traceback=traceback.format_exc(),source_sha256=io.digest(Path(__file__)),wall_seconds=time.perf_counter()-started));raise
