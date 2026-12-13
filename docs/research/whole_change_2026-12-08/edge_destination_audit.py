"""Independent interval-based recount of frozen cell, edge and matched-ID destinations."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import time
import traceback
import numpy as np

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];BASE=ROOT/'results/whole_change'
spec=importlib.util.spec_from_file_location('edge_destination_io',HERE/'whole_action_targets_audit.py')
io=importlib.util.module_from_spec(spec);spec.loader.exec_module(io)
require=io.require
METHODS=('E_sequence','E_P_sequence');OLD='joint_model'
LABELS=tuple(f'{p}:{q}' for q in ('maj','min') for p in ('C','C#','D','D#','E','F','F#','G','G#','A','A#','B'))
STATES=('stay_stay','stay_change','change_stay','change_change_same_pair','change_change_changed_pair')
DESTINATIONS=('retained_same_time','retained_different_time','lost')
DIFFERENCES=[]


def exact_or_close(actual,expected,where='value'):
    if isinstance(expected,dict):
        require(isinstance(actual,dict) and actual.keys()==expected.keys(),where+' keys')
        for k,v in expected.items():exact_or_close(actual[k],v,where+'/'+k)
    elif isinstance(expected,(list,tuple)):
        require(isinstance(actual,(list,tuple)) and len(actual)==len(expected),where+' length')
        for i,(a,b) in enumerate(zip(actual,expected)):exact_or_close(a,b,where+'/'+str(i))
    elif expected is None or isinstance(expected,bool):require(actual is expected,where)
    elif isinstance(expected,float):DIFFERENCES.append(io.close(actual,expected,where,atol=1e-9))
    else:require(actual==expected,where)


def interval_labels(times,intervals,duration):
    """Recover each whole native cell from a right-continuous, complete interval path."""
    t=np.asarray(times,float);require(t.ndim==1 and np.isfinite(t).all() and np.all(np.diff(t)>0)
        and np.all((t>=0)&(t<duration)) and duration>0,'Native clock')
    require(bool(intervals) and intervals[0][0]==0 and intervals[-1][1]==duration,'Interval extent')
    changes={}
    for j,(a,b,c) in enumerate(intervals):
        require(0<=a<b<=duration and c in (*LABELS,'N'),'Canonical interval')
        if j:
            previous=intervals[j-1];require(previous[1]==a and previous[2]!=c,'Merged contiguous intervals')
            changes[a]=[previous[2],c]
    if not len(t):
        require(intervals==[[0.,duration,'N']],'Empty native path is N');return [],changes
    require((t[0]==0 and intervals[0][2]!='N') or (t[0]>0 and intervals[0]==[0.,float(t[0]),'N']),'Exact N prefix')
    labels=[];j=0
    for a,b in zip(t,np.r_[t[1:],duration]):
        while intervals[j][1]<=a:j+=1
        lo,hi,c=intervals[j]
        require(lo<=a<b<=hi and c in LABELS,'A saved interval covers the complete native cell')
        labels.append(c)
    allowed=set(t[1:])|({float(t[0])} if t[0]>0 else set())
    require(set(changes)<=allowed,'No off-grid change');return labels,changes


def physical_status(old,new):
    if old[0]==old[1]:return 'stay_stay' if new[0]==new[1] else 'stay_change'
    if new[0]==new[1]:return 'change_stay'
    return 'change_change_same_pair' if old==new else 'change_change_changed_pair'


def assignments(metric,kind,changes):
    by_id={};by_time={}
    for row in metric['change_pairs' if kind=='labelled' else 'boundary_pairs']:
        ident=io.identity(row,kind);t=row['prediction_time']
        require(ident not in by_id and t not in by_time and t in changes,'One-to-one saved assignment')
        require(([row['before'],row['after']]==changes[t] and row['before'] in LABELS and row['after'] in LABELS)
            if kind=='labelled' else row['before'] is row['after'] is None,'Assignment kind/ordered identity')
        by_id[ident]=row;by_time[t]=ident
    return by_id,by_time


def location(t,times):
    if len(times) and times[0]>0 and t==times[0]:return dict(kind='prefix',edge_index=None)
    indices=np.flatnonzero(times[1:]==t);require(len(indices)==1,'Exact native time identity')
    return dict(kind='native',edge_index=int(indices[0]))


def identity_inventory(oldmetric,newmetric,oldchanges,newchanges,times,states,prefix_status,kind,saved_trace):
    old,ot=assignments(oldmetric,kind,oldchanges);new,nt=assignments(newmetric,kind,newchanges)
    oldids=set(old);newids=set(new);shared=oldids&newids
    trace=io.trace(oldmetric,newmetric,kind)
    trace['previous_matches']=[{**old[k],'reference_still_matched':k in new,'new_prediction_time':new[k]['prediction_time'] if k in new else None} for k in sorted(old)]
    require(trace==saved_trace,'Exact complete inherited trace')
    rows=[]
    for ident in sorted(old):
        t=old[ident]['prediction_time'];destination=new.get(ident);u=None if destination is None else destination['prediction_time'];key=location(t,times)
        state=prefix_status if key['kind']=='prefix' else states[key['edge_index']]
        rows.append(dict(reference_id=list(ident),original_prediction_time=t,original_edge_key=key,observable_edge_status=state,
            destination_status='lost' if ident not in new else 'retained_same_time' if u==t else 'retained_different_time',
            new_prediction_time=u,new_edge_key=None if u is None else location(u,times),original_time_new_reference_id=list(nt[t]) if t in nt else None))
    added=[dict(reference_id=list(k),prediction_time=new[k]['prediction_time'],edge_key=location(new[k]['prediction_time'],times)) for k in sorted(newids-oldids)]
    denominator=oldmetric['change_reference_count' if kind=='labelled' else 'boundary_reference_count']
    require(denominator==newmetric['change_reference_count' if kind=='labelled' else 'boundary_reference_count'] and denominator>=len(oldids|newids),'Unchanged full reference denominator')
    require(len(shared)+len(trace['lost'])==len(old) and len(shared)+len(added)==len(new),'Identity conservation')
    return dict(old_matched=rows,new_only_matches=added,reference_count=denominator,unmatched_in_both_count=denominator-len(oldids|newids)),ot,nt


def reconstruct(record,times,full,target):
    """No model, matcher, producer observation or producer arithmetic is invoked."""
    times=np.asarray(times,float);n=len(times);require(n==record['event_count'],'All original cells')
    documents={r['method']:r for r in full};require(set(documents)=={OLD,*METHODS} and len(full)==3,'Three audited interval outputs')
    labels={};changes={}
    for m,row in documents.items():
        require(row['id']==record['id'] and row['group']==record['fit_group'] and row['dataset']==record['dataset'],'Output ownership')
        labels[m],changes[m]=interval_labels(times,row['intervals'],record['duration'])
    metadata={k:record[k] for k in ('id','dataset','source_group','fit_group','fold','duration','event_count')}
    cells=[]
    for i,(a,b) in enumerate(zip(times,np.r_[times[1:],record['duration']] if n else [])):
        cells.append(dict(cell_index=i,start=float(a),end=float(b),cell_seconds=float(b-a),original_label=labels[OLD][i],outputs={m:labels[m][i] for m in METHODS}))
    edges=[]
    for j,t in enumerate(times[1:]):
        old=labels[OLD][j:j+2];outputs={m:dict(pair=labels[m][j:j+2],status=physical_status(old,labels[m][j:j+2])) for m in METHODS}
        edges.append(dict(edge_index=j,time=float(t),left_cell=j,right_cell=j+1,original_pair=old,outputs=outputs))
    prefix_exists=bool(n and times[0]>0)
    prefix=dict(prefix_seconds=float(times[0]) if n else float(record['duration']),has_transition=prefix_exists,
        time=float(times[0]) if prefix_exists else None,left_cell=None,right_cell=0 if n else None,
        original_pair=['N',labels[OLD][0]] if prefix_exists else None,outputs={})
    if prefix_exists:
        prefix['outputs']={m:dict(pair=['N',labels[m][0]],status=physical_status(prefix['original_pair'],['N',labels[m][0]])) for m in METHODS}
    observed=dict(**metadata,cells=cells,native_edges=edges,prefix=prefix,target_contents_read=False)
    oldmetric=documents[OLD]['metrics'];identities={};time_ids={m:{} for m in documents}
    for m,row in documents.items():
        require(row['original']==oldmetric and set(row['metrics']['stable_switch_times'])<=set(changes[m]),'Original witness/stable changes')
        for kind in ('labelled','timing'):time_ids[m][kind]=assignments(row['metrics'],kind,changes[m])[1]
    for m in METHODS:
        identities[m]={}
        for kind in ('labelled','timing'):
            result,_,_=identity_inventory(oldmetric,documents[m]['metrics'],changes[OLD],changes[m],times,
                [e['outputs'][m]['status'] for e in edges],prefix['outputs'][m]['status'] if prefix_exists else None,kind,documents[m][kind+'_trace'])
            identities[m][kind]=result
        require(len(changes[m])-len(changes[OLD])==sum(e['outputs'][m]['status']=='stay_change' for e in edges)-sum(e['outputs'][m]['status']=='change_stay' for e in edges),'Physical change conservation')
    t=np.asarray(target['target_seconds'],float);require(t.shape==(n,24) and np.isfinite(t).all() and (t>=0).all(),'Fixed full-cell target seconds')
    support=t.sum(axis=1);q=np.zeros_like(t);positive=support>0;q[positive]=t[positive]/support[positive,None]
    require(np.array_equal(q,target['q']),'Inherited q untouched')
    block_ids=[];blocks=[];b=-1;open_block=False
    for i,s in enumerate(support):
        if s>0:
            if not open_block:b+=1;blocks.append([i,i+1])
            else:blocks[-1][1]=i+1
            block_ids.append(b);open_block=True
        else:block_ids.append(None);open_block=False
    require(np.array_equal(np.asarray(blocks,dtype=int).reshape(-1,2),target['blocks']),'Original maximal positive blocks')
    annotated_cells=[];delta={m:0. for m in METHODS}
    for cell in cells:
        i=cell['cell_index'];old=t[i,LABELS.index(cell['original_label'])];new={m:float(t[i,LABELS.index(cell['outputs'][m])]) for m in METHODS}
        differences={m:float(new[m]-old) for m in METHODS}
        for m in METHODS:delta[m]+=differences[m]
        annotated_cells.append(dict(**cell,support_seconds=float(support[i]),positive_support=bool(positive[i]),full_support=bool(positive[i] and abs(support[i]-cell['cell_seconds'])<=1e-9),
            positive_block_index=block_ids[i],original_correct_seconds=float(old),outputs_correct_seconds=new,correct_seconds_delta=differences))
    def attached(edge):
        t=edge['time'];left=edge['left_cell'];right=edge['right_cell'];old_assignments={k:list(time_ids[OLD][k][t]) if t in time_ids[OLD][k] else None for k in ('labelled','timing')}
        return dict(**edge,original_assignments=old_assignments,original_stable_switch=t in oldmetric['stable_switch_times'],
            original_unmatched={k:t in changes[OLD] and old_assignments[k] is None for k in old_assignments},
            output_assignments={m:{k:list(time_ids[m][k][t]) if t in time_ids[m][k] else None for k in old_assignments} for m in METHODS},
            output_stable_switch={m:t in documents[m]['metrics']['stable_switch_times'] for m in METHODS},
            left_positive_block=None if left is None else block_ids[left],right_positive_block=None if right is None else block_ids[right],
            same_positive_block=left is not None and right is not None and block_ids[left] is not None and block_ids[left]==block_ids[right])
    annotated_edges=[attached(e) for e in edges];annotated_prefix=attached(prefix) if prefix_exists else dict(prefix)
    annotated_prefix.update(support_seconds=record['prefix_support_seconds'],correct_seconds_delta={m:0. for m in METHODS})
    stable_delta={}
    for m in METHODS:
        stable_delta[m]=len(documents[m]['metrics']['stable_switch_times'])-len(oldmetric['stable_switch_times'])
        require(stable_delta[m]==documents[m]['stable_switches_delta'],'Saved stable delta')
        accounted=sum(int(e['output_stable_switch'][m])-int(e['original_stable_switch']) for e in annotated_edges)
        if prefix_exists:accounted+=int(annotated_prefix['output_stable_switch'][m])-int(annotated_prefix['original_stable_switch'])
        require(accounted==stable_delta[m],'Exact stable edge accounting')
        DIFFERENCES.append(io.close(delta[m],documents[m]['correct_seconds_delta'],'Exact-once cell duration accounting',atol=1e-9))
        for shared_time in changes[OLD].keys()&changes[m].keys():
            require((shared_time in oldmetric['stable_switch_times'])==(shared_time in documents[m]['metrics']['stable_switch_times']),'Stable membership depends on time, not changed identity')
    annotation=dict(**metadata,cells=annotated_cells,native_edges=annotated_edges,prefix=annotated_prefix,identity_destinations=identities,correct_seconds_delta=delta,stable_switches_delta=stable_delta,
        block_count=len(blocks),all_cells_positive_support=bool(n and positive.all()),all_cells_full_support=bool(n and all(c['full_support'] for c in annotated_cells)),
        all_positive_one_block=bool(n and positive.all() and len(blocks)==1),zero_event_support=bool(not positive.any()),full_reference_support_seconds=record['full_support_seconds'])
    return observed,annotation,labels


def summarize(records,groups):
    partitions=defaultdict(list)
    for r in records:
        for level,name in (('dataset',r['dataset']),('source_group',r['fit_group'])):partitions[level,name].append(r)
    for g in groups:partitions['source_group',g['group']]
    rows=[]
    for (level,name),selected in sorted(partitions.items()):
        for m in METHODS:
            edge_list=[e for r in selected for e in r['native_edges']];prefixes=[r['prefix'] for r in selected if r['prefix']['has_transition']]
            states=Counter(e['outputs'][m]['status'] for e in edge_list)
            identities={k:[v for r in selected for v in r['identity_destinations'][m][k]['old_matched']] for k in ('labelled','timing')}
            cross={k:Counter((v['original_edge_key']['kind'],v['observable_edge_status'],v['destination_status']) for v in values) for k,values in identities.items()}
            control={flag:dict.fromkeys(STATES,0) for flag in ('original_stay','stable_switch','labelled_matched','timing_matched','labelled_unmatched','timing_unmatched')}
            for e in edge_list:
                flags={'original_stay':e['original_pair'][0]==e['original_pair'][1],'stable_switch':e['original_stable_switch']}
                for k in ('labelled','timing'):flags[k+'_matched']=e['original_assignments'][k] is not None;flags[k+'_unmatched']=e['original_unmatched'][k]
                for flag,value in flags.items():control[flag][e['outputs'][m]['status']]+=int(value)
            rows.append(dict(level=level,name=name,method=m,records=len(selected),cells=sum(len(r['cells']) for r in selected),native_edges=len(edge_list),native_status={s:states[s] for s in STATES},
                prefix_transitions=len(prefixes),prefix_status=dict(Counter(p['outputs'][m]['status'] for p in prefixes)),
                old_identity_destination={k:[dict(edge_kind=a,edge_status=b,destination=c,count=cross[k][a,b,c]) for a in ('native','prefix') for b in STATES for c in DESTINATIONS] for k in identities},
                new_only_matches={k:sum(len(r['identity_destinations'][m][k]['new_only_matches']) for r in selected) for k in identities},
                unmatched_in_both_count={k:sum(r['identity_destinations'][m][k]['unmatched_in_both_count'] for r in selected) for k in identities},
                original_control_by_status=control,control_flags_overlap=True,stable_switches_delta=sum(r['stable_switches_delta'][m] for r in selected),correct_seconds_delta=sum(r['correct_seconds_delta'][m] for r in selected),
                all_positive_one_block_files=sum(r['all_positive_one_block'] for r in selected),all_cells_full_support_files=sum(r['all_cells_full_support'] for r in selected),
                zero_event_support_files=sum(r['zero_event_support'] for r in selected),zero_full_reference_support_files=sum(r['full_reference_support_seconds']==0 for r in selected)))
    return rows


def audit(study,output):
    start=time.perf_counter();inputs=io.Inputs();DIFFERENCES.clear()
    sources={io.relative(p):io.digest(p) for p in (Path(__file__),ROOT/'tests/test_edge_destination_audit.py',HERE/'whole_action_targets_audit.py')}
    inputs.verify(sources);formal=inputs.read(HERE/'edge_destination_audit_pre_execution_tests.json')
    require(formal['status']=='passed' and formal['sources_unchanged'] and formal['sources']==sources and formal['failures']==formal['errors']==0,'Source-bound focused audit tests')
    frozen=inputs.read(study/'freeze.json');freeze_sha=io.digest(study/'freeze.json')
    require(frozen['schema']=='edge_destination_v1','Fixed ledger generation')
    for section in ('sources','inputs','test_record'):inputs.verify(frozen[section])
    for p,sha in frozen['sources'].items():inputs.track(study/'source_snapshot'/p,sha)
    require(frozen['versions']=={k:importlib.metadata.version(k) for k in frozen['versions']},'Numerical environment')
    manifest=inputs.read(study/'manifest.json',frozen['manifest_sha256']);records=manifest['records'];counts=dict(records=418,groups=145,cells=38567,native_edges=38149)
    require(manifest['counts']==counts and len(records)==418 and len({r['id'] for r in records})==418 and len(manifest['groups'])==145,'Complete natural inventory')
    parent=BASE/'structured_sequence';parent_sha=io.digest(parent/'freeze.json');ledgers={}
    for name in ('structured_sequence_audit','structured_sequence_output_audit'):
        binding_path=BASE/(name+'_process_binding.json');require(io.relative(binding_path) in frozen['inputs'],'Prior audit explicitly bound')
        binding=inputs.read(binding_path,frozen['inputs'][io.relative(binding_path)]);runpath=BASE/name/'run.json';ledgerpath=BASE/name/'input_hashes.json'
        require(binding['status']=='passed','Completed prior process')
        run=inputs.read(runpath,binding['run_sha256']);require(run['status']=='passed' and run['study_freeze_sha256']==parent_sha,'Same audited interval generation')
        ledger=inputs.read(ledgerpath,run['artifacts'][io.relative(ledgerpath)]);require(binding['artifacts'][io.relative(ledgerpath)]==run['artifacts'][io.relative(ledgerpath)],'Audited ledger binding');ledgers[name]=ledger
    oldmanifest=inputs.read(parent/'manifest.json',inputs.read(parent/'freeze.json')['manifest_sha256'])
    require(manifest['groups']==oldmanifest['groups'] and [r['id'] for r in records]==[r['id'] for r in oldmanifest['records']],'Exact inherited records/groups')
    prior_byid={r['id']:r for r in oldmanifest['records']}
    for r in records:
        for k,v in r.items():
            if k!='paths':require(v==prior_byid[r['id']][k],'Original record metadata')
        for key,p in r['paths'].items():
            require(p in frozen['inputs'] and frozen['inputs'][p]==ledgers['structured_sequence_output_audit'][p],'Audited path/target binding')
            if key!='full_output':require(frozen['inputs'][p]==ledgers['structured_sequence_audit'][p],'Audited model/target agreement')
    markers={}
    for stage in ('observation','annotation'):
        folder=study/('observations' if stage=='observation' else 'annotations');expected={io.relative(folder/(r['id']+'.json')) for r in records}
        if stage=='annotation':expected.add(io.relative(folder/'summary.json'))
        marker=inputs.read(study/(stage+'_complete.json'));require(marker['status']=='complete' and marker['freeze_sha256']==freeze_sha and marker['counts']==counts,'Complete own '+stage)
        require(set(marker['artifacts'])==expected=={io.relative(p) for p in folder.rglob('*') if p.is_file()},'Exact '+stage+' inventory');inputs.verify(marker['artifacts']);markers[stage]=marker
    require(markers['observation']['target_contents_read'] is False and markers['annotation']['new_matching_called'] is markers['annotation']['new_predictions_generated'] is False
        and markers['annotation']['observation_complete_sha256']==io.digest(study/'observation_complete.json'),'Observation-before-attachment generation')
    recomputed=[]
    for r in records:
        a=inputs.arrays(io.path_of(r['paths']['observation']));full=inputs.read(io.path_of(r['paths']['full_output']));targets=inputs.arrays(io.path_of(r['paths']['target']))
        obs,ann,labels=reconstruct(r,a['times'],full,targets)
        require(np.array_equal(np.array([LABELS.index(c) for c in labels[OLD]],int),a['original']),'Interval-derived original labels')
        for m in METHODS:
            saved=inputs.arrays(io.path_of(r['paths'][m]));require(np.array_equal(saved['times'],a['times']) and np.array_equal(saved['path'],[LABELS.index(c) for c in labels[m]]),'Interval-derived fixed output labels')
        require(inputs.read(study/'observations'/(r['id']+'.json'))==obs,'Exact complete prediction-only observation')
        actual=inputs.read(study/'annotations'/(r['id']+'.json'));exact_or_close(actual,ann,'Annotation/'+r['id'])
        require(actual['identity_destinations']==ann['identity_destinations'] and actual['native_edges']==ann['native_edges'] and actual['prefix']==ann['prefix'],'Exact identity/time/edge/support flags')
        recomputed.append(ann)
    require(sum(len(r['cells']) for r in recomputed)==38567 and sum(len(r['native_edges']) for r in recomputed)==38149,'Every native cell/edge recounted')
    summary=inputs.read(study/'annotations/summary.json');rows=summarize(recomputed,manifest['groups']);exact_or_close(summary['rows'],rows,'Full dataset/source-group summary')
    require(len(rows)==294,'Two fixed outputs for two datasets and 145 groups')
    processes={}
    for stage in ('prepare','observe','annotate'):
        timer=BASE/f'edge_destination_{stage}_time.txt';inputs.track(timer);inputs.track(BASE/f'edge_destination_{stage}.log');processes[stage]=io.timer(timer);require(processes[stage]['exit_status']==0,'Completed actual '+stage)
    io.save(output/'recomputed_summary.json',dict(rows=rows));io.save(output/'input_hashes.json',inputs.hashes)
    run=dict(status='passed',source_sha256=io.digest(Path(__file__)),study_freeze_sha256=freeze_sha,counts=counts,summary_rows=len(rows),verified_files=len(inputs.hashes),
        exact_identity_and_edge_joins=True,continuous_recount_atol=1e-9,max_continuous_difference=max(DIFFERENCES,default=0.),
        scope='Independent saved-interval cell/edge reconstruction and exact matched-ID recount; cached cell coverage only. No model, new matching, reference repair, new prediction or causal attribution.',
        stage_processes=processes,stage_GNU_seconds=sum(v['elapsed_seconds'] for v in processes.values()),producer_phase_seconds_nested={k:v['internal_seconds_before_marker'] for k,v in markers.items()},
        formal_tests=formal,wall_seconds_before_final_write=time.perf_counter()-start)
    run['artifacts']={io.relative(p):io.digest(p) for p in output.iterdir() if p.is_file()};io.save(output/'run.json',run);return run


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--study',type=Path,default=BASE/'edge_destination');parser.add_argument('--output',type=Path,default=BASE/'edge_destination_audit');args=parser.parse_args();started=time.perf_counter();args.output.mkdir(parents=True,exist_ok=False)
    try:
        result=audit(args.study,args.output);print(json.dumps({k:result[k] for k in ('status','counts','verified_files','max_continuous_difference')}))
    except Exception as error:
        io.save(args.output/'run.json',dict(status='failed',error=str(error),traceback=traceback.format_exc(),source_sha256=io.digest(Path(__file__)),wall_seconds=time.perf_counter()-started));raise
