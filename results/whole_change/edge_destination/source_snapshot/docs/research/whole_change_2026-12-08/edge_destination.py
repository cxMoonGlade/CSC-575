"""Complete frozen cell/edge and matched-reference destination accounting."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import importlib.metadata
from pathlib import Path
import shutil
import time
import numpy as np
from edge_reliability import Inputs,digest,path_of,read,relative,require,save

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
BASE=ROOT/'results/whole_change'
PARENT=BASE/'structured_sequence'
DEFAULT=BASE/'edge_destination'
METHODS=('E_sequence','E_P_sequence')
ORIGINAL='joint_model'
# The inherited chordrec.model ordering; validated against every saved interval.
LABELS=tuple(f'{p}:{q}' for q in ('maj','min') for p in ('C','C#','D','D#','E','F','F#','G','G#','A','A#','B'))
STATES=('stay_stay','stay_change','change_stay','change_change_same_pair','change_change_changed_pair')
DESTINATIONS=('retained_same_time','retained_different_time','lost')
EPS=1e-9
AUDITS={'structured_sequence_audit':'d485a79b0a7552c74bfcf5fc3b5db6db7db381905114b03af10ff782ff1b300e',
        'structured_sequence_output_audit':'d25b42ecd07fbd3ac3a5c9facbef0d9df5a892f51edb6d259c4b0b1bccee0e1f'}


def read_npz(path):
    with np.load(path,allow_pickle=False) as data:return {k:data[k].copy() for k in data.files}


def edge_state(before,after):
    original=before[0]!=before[1];edited=after[0]!=after[1]
    if not original:return 'stay_change' if edited else 'stay_stay'
    if not edited:return 'change_stay'
    return 'change_change_same_pair' if before==after else 'change_change_changed_pair'


def observe_record(record,times,original,paths):
    times=np.asarray(times,float);original=np.asarray(original);n=len(times);duration=record['duration']
    require(n==record['event_count'] and times.shape==original.shape==(n,) and np.isfinite(times).all()
            and np.all(np.diff(times)>0) and np.all((times>=0)&(times<duration)) and duration>0,'Original event clock')
    require(set(paths)==set(METHODS),'Both frozen outputs')
    allpaths={ORIGINAL:original,**paths}
    for p in allpaths.values():
        require(p.shape==(n,) and p.dtype.kind in 'iu' and np.all((p>=0)&(p<24)),'Original-grid 24-state labels')
    labels={m:[LABELS[int(c)] for c in p] for m,p in allpaths.items()};ends=np.r_[times[1:],duration] if n else np.empty(0)
    cells=[dict(cell_index=i,start=float(times[i]),end=float(ends[i]),cell_seconds=float(ends[i]-times[i]),
                original_label=labels[ORIGINAL][i],outputs={m:labels[m][i] for m in METHODS}) for i in range(n)]
    edges=[]
    for i in range(max(n-1,0)):
        pair=labels[ORIGINAL][i:i+2]
        edges.append(dict(edge_index=i,time=float(times[i+1]),left_cell=i,right_cell=i+1,original_pair=pair,
                          outputs={m:dict(pair=labels[m][i:i+2],status=edge_state(pair,labels[m][i:i+2])) for m in METHODS}))
    prefix=dict(prefix_seconds=float(times[0]) if n else float(duration),has_transition=bool(n and times[0]>0),
                time=float(times[0]) if n and times[0]>0 else None,left_cell=None,right_cell=0 if n else None,
                original_pair=['N',labels[ORIGINAL][0]] if n and times[0]>0 else None,outputs={})
    if prefix['has_transition']:
        prefix['outputs']={m:dict(pair=['N',labels[m][0]],status=edge_state(prefix['original_pair'],['N',labels[m][0]])) for m in METHODS}
    return {**{k:record[k] for k in ('id','dataset','source_group','fit_group','fold','duration','event_count')},
            'cells':cells,'native_edges':edges,'prefix':prefix,'target_contents_read':False}


def edge_map(observation,method):
    mapping={}
    for row in observation['native_edges']:
        pair=row['original_pair'] if method==ORIGINAL else row['outputs'][method]['pair']
        if pair[0]!=pair[1]:mapping[row['time']]={'kind':'native','edge_index':row['edge_index'],'pair':pair}
    p=observation['prefix']
    if p['has_transition']:mapping[p['time']]={'kind':'prefix','edge_index':None,'pair':p['original_pair'] if method==ORIGINAL else p['outputs'][method]['pair']}
    return mapping


def interval_changes(intervals,duration):
    require(bool(intervals) and intervals[0][0]==0 and intervals[-1][1]==duration,'Complete frozen interval extent')
    mapping={}
    for i,(a,b,label) in enumerate(intervals):
        require(0<=a<b<=duration and label in (*LABELS,'N'),'Valid saved label interval')
        if i:
            prev=intervals[i-1];require(prev[1]==a and prev[2]!=label,'Exactly adjacent merged intervals')
            mapping[a]=[prev[2],label]
    return mapping


def assignments(metric,kind,changes):
    pairs=metric['change_pairs' if kind=='labelled' else 'boundary_pairs'];ids={};bytime={}
    for p in pairs:
        ident=(p['reference_time'],p['before'],p['after']) if kind=='labelled' else (p['reference_time'],)
        time=p['prediction_time']
        require(ident not in ids and time not in bytime and time in changes,'Unique exact saved reference/prediction assignment')
        if kind=='labelled':require([p['before'],p['after']]==changes[time]['pair'] and p['before'] in LABELS and p['after'] in LABELS,'Matched ordered identity')
        else:require(p['before'] is None and p['after'] is None,'Timing-only identity')
        ids[ident]=p;bytime[time]=ident
    return ids,bytime


def key_of(change):return {k:change[k] for k in ('kind','edge_index')}


def destination_rows(old,new,old_bytime,new_bytime,oldmap,newmap,observation,method):
    rows=[]
    for ident,p in sorted(old.items()):
        time=p['prediction_time'];q=new.get(ident);newtime=None if q is None else q['prediction_time'];edge=oldmap[time]
        status=observation['prefix']['outputs'][method]['status'] if edge['kind']=='prefix' else observation['native_edges'][edge['edge_index']]['outputs'][method]['status']
        rows.append(dict(reference_id=list(ident),original_prediction_time=time,original_edge_key=key_of(edge),observable_edge_status=status,
                         destination_status='lost' if q is None else 'retained_same_time' if newtime==time else 'retained_different_time',
                         new_prediction_time=newtime,new_edge_key=None if q is None else key_of(newmap[newtime]),
                         original_time_new_reference_id=list(new_bytime[time]) if time in new_bytime else None))
    added=[dict(reference_id=list(ident),prediction_time=p['prediction_time'],edge_key=key_of(newmap[p['prediction_time']])) for ident,p in sorted(new.items()) if ident not in old]
    retained=old.keys()&new.keys()
    trace=dict(original_count=len(old),retained_count=len(retained),lost=[old[k] for k in sorted(old.keys()-new.keys())],new=[new[k] for k in sorted(new.keys()-old.keys())],
               reassigned=[dict(original=old[k],edited=new[k]) for k in sorted(retained) if old[k]['prediction_time']!=new[k]['prediction_time']],
               previous_matches=[{**old[k],'reference_still_matched':k in new,'new_prediction_time':new[k]['prediction_time'] if k in new else None} for k in sorted(old)])
    return rows,added,trace


def annotate_record(record,observed,target,full):
    require(observed['id']==record['id'] and observed['target_contents_read'] is False,'Own target-free observation')
    documents={r['method']:r for r in full};require(set(documents)=={ORIGINAL,*METHODS} and len(full)==3,'All canonical outputs')
    for m,r in documents.items():require(r['id']==record['id'] and r['group']==record['fit_group'] and r['dataset']==record['dataset'],'Output ownership')
    maps={m:edge_map(observed,m) for m in documents}
    for m,r in documents.items():
        require(interval_changes(r['intervals'],record['duration'])=={t:c['pair'] for t,c in maps[m].items()},'Native changes plus prefix reproduce canonical intervals')
        initial='N' if not observed['cells'] or observed['prefix']['has_transition'] else (observed['cells'][0]['original_label'] if m==ORIGINAL else observed['cells'][0]['outputs'][m])
        require(r['intervals'][0][2]==initial,'Initial label plus complete changes identifies every constant region')
    oldmetric=documents[ORIGINAL]['metrics'];pairs={}
    for m,r in documents.items():
        require(r['original']==oldmetric,'Exact original metric witness')
        pairs[m]={kind:assignments(r['metrics'],kind,maps[m]) for kind in ('labelled','timing')}
        require(set(r['metrics']['stable_switch_times'])<=set(maps[m]),'Stable switches are actual exact changes')
    t=np.asarray(target['target_seconds'],float);n=record['event_count'];support=t.sum(axis=1)
    require(t.shape==(n,24) and np.isfinite(t).all() and np.all(t>=0),'Inherited cell coverage')
    expected_q=np.divide(t,support[:,None],out=np.zeros_like(t),where=support[:,None]>0)
    require(np.array_equal(expected_q,target['q']),'Original conditional occupancy, unchanged')
    cuts=np.diff(np.r_[False,support>0,False].astype(int));expected_blocks=np.column_stack((np.flatnonzero(cuts==1),np.flatnonzero(cuts==-1)))
    require(np.array_equal(target['blocks'],expected_blocks),'Maximal original positive-support blocks')
    block_ids=[None]*n
    for j,(lo,hi) in enumerate(target['blocks']):
        require(0<=lo<hi<=n and np.all(support[lo:hi]>0),'Original positive-support block')
        for i in range(lo,hi):require(block_ids[i] is None,'Nonoverlapping blocks');block_ids[i]=j
    require(all((b is not None)==(s>0) for b,s in zip(block_ids,support)),'Blocks cover all and only positive cells')
    cells=[];totals={m:0. for m in METHODS}
    for cell in observed['cells']:
        i=cell['cell_index'];old=LABELS.index(cell['original_label']);delta={m:float(t[i,LABELS.index(cell['outputs'][m])]-t[i,old]) for m in METHODS}
        for m in METHODS:totals[m]+=delta[m]
        cells.append({**cell,'support_seconds':float(support[i]),'positive_support':bool(support[i]>0),
                      'full_support':bool(support[i]>0 and abs(support[i]-cell['cell_seconds'])<=EPS),'positive_block_index':block_ids[i],
                      'original_correct_seconds':float(t[i,old]),'outputs_correct_seconds':{m:float(t[i,LABELS.index(cell['outputs'][m])]) for m in METHODS},'correct_seconds_delta':delta})
    for m in METHODS:require(abs(totals[m]-documents[m]['correct_seconds_delta'])<=EPS,'Cell sum reconciles saved correct-duration delta')
    def attach_edge(row,prefix=False):
        time=row['time'];oldchange=time in maps[ORIGINAL];result=dict(row)
        result['original_assignments']={kind:list(pairs[ORIGINAL][kind][1][time]) if time in pairs[ORIGINAL][kind][1] else None for kind in ('labelled','timing')}
        result['original_stable_switch']=time in oldmetric['stable_switch_times']
        result['original_unmatched']={kind:oldchange and result['original_assignments'][kind] is None for kind in ('labelled','timing')}
        result['output_assignments']={m:{kind:list(pairs[m][kind][1][time]) if time in pairs[m][kind][1] else None for kind in ('labelled','timing')} for m in METHODS}
        result['output_stable_switch']={m:time in documents[m]['metrics']['stable_switch_times'] for m in METHODS}
        left,right=row['left_cell'],row['right_cell']
        result['left_positive_block']=None if left is None else block_ids[left];result['right_positive_block']=None if right is None else block_ids[right]
        result['same_positive_block']=left is not None and right is not None and block_ids[left] is not None and block_ids[left]==block_ids[right]
        return result
    edges=[attach_edge(row) for row in observed['native_edges']]
    prefix=attach_edge(observed['prefix'],True) if observed['prefix']['has_transition'] else dict(observed['prefix'])
    prefix.update(support_seconds=record['prefix_support_seconds'],correct_seconds_delta={m:0. for m in METHODS})
    stable_delta={m:sum(int(e['output_stable_switch'][m])-int(e['original_stable_switch']) for e in edges)
                  +(int(prefix['output_stable_switch'][m])-int(prefix['original_stable_switch']) if prefix['has_transition'] else 0) for m in METHODS}
    for m in METHODS:
        require(stable_delta[m]==documents[m]['stable_switches_delta'],'Stable-switch destination accounting')
        common=maps[ORIGINAL].keys()&maps[m].keys()
        require(all((time in oldmetric['stable_switch_times'])==(time in documents[m]['metrics']['stable_switch_times']) for time in common),'Retained time preserves stable-support membership')
    identities={}
    for m in METHODS:
        identities[m]={}
        for kind in ('labelled','timing'):
            old,ot=pairs[ORIGINAL][kind];new,nt=pairs[m][kind]
            rows,added,trace=destination_rows(old,new,ot,nt,maps[ORIGINAL],maps[m],observed,m)
            require(trace==documents[m][kind+'_trace'],'Exact saved match-identity trace')
            total=oldmetric['change_reference_count' if kind=='labelled' else 'boundary_reference_count']
            require(total==documents[m]['metrics']['change_reference_count' if kind=='labelled' else 'boundary_reference_count'],'Unchanged reference inventory')
            identities[m][kind]=dict(old_matched=rows,new_only_matches=added,reference_count=total,
                                      unmatched_in_both_count=total-len(old.keys()|new.keys()))
    return {**{k:v for k,v in observed.items() if k not in ('cells','native_edges','prefix','target_contents_read')},'cells':cells,'native_edges':edges,'prefix':prefix,
            'identity_destinations':identities,'correct_seconds_delta':totals,'stable_switches_delta':stable_delta,'block_count':len(target['blocks']),
            'all_cells_positive_support':bool(n and np.all(support>0)),'all_cells_full_support':bool(n and all(c['full_support'] for c in cells)),
            'all_positive_one_block':bool(n and np.all(support>0) and len(target['blocks'])==1),
            'zero_event_support':bool(np.all(support==0)),'full_reference_support_seconds':record['full_support_seconds']}


def summarize(records,groups):
    buckets=defaultdict(list)
    for r in records:
        buckets[('dataset',r['dataset'])].append(r);buckets[('source_group',r['fit_group'])].append(r)
    for g in groups:buckets[('source_group',g['group'])]
    output=[]
    for (level,name),members in sorted(buckets.items()):
        for m in METHODS:
            counts=Counter(e['outputs'][m]['status'] for r in members for e in r['native_edges'])
            cross={kind:Counter((row['original_edge_key']['kind'],row['observable_edge_status'],row['destination_status']) for r in members for row in r['identity_destinations'][m][kind]['old_matched']) for kind in ('labelled','timing')}
            output.append(dict(level=level,name=name,method=m,records=len(members),cells=sum(len(r['cells']) for r in members),native_edges=sum(len(r['native_edges']) for r in members),
                native_status={s:counts[s] for s in STATES},prefix_transitions=sum(r['prefix']['has_transition'] for r in members),
                prefix_status=dict(Counter(r['prefix']['outputs'][m]['status'] for r in members if r['prefix']['has_transition'])),
                old_identity_destination={kind:[dict(edge_kind=k,edge_status=s,destination=d,count=cross[kind][(k,s,d)]) for k in ('native','prefix') for s in STATES for d in DESTINATIONS] for kind in cross},
                new_only_matches={kind:sum(len(r['identity_destinations'][m][kind]['new_only_matches']) for r in members) for kind in cross},
                unmatched_in_both_count={kind:sum(r['identity_destinations'][m][kind]['unmatched_in_both_count'] for r in members) for kind in cross},
                original_control_by_status={flag:{s:sum(e['outputs'][m]['status']==s and
                    (e['original_pair'][0]==e['original_pair'][1] if flag=='original_stay' else
                     e['original_stable_switch'] if flag=='stable_switch' else
                     e['original_assignments'][flag.split('_')[0]] is not None if flag.endswith('_matched') else
                     e['original_unmatched'][flag.split('_')[0]]) for r in members for e in r['native_edges']) for s in STATES}
                    for flag in ('original_stay','stable_switch','labelled_matched','timing_matched','labelled_unmatched','timing_unmatched')},
                control_flags_overlap=True,stable_switches_delta=sum(r['stable_switches_delta'][m] for r in members),
                correct_seconds_delta=sum(r['correct_seconds_delta'][m] for r in members),
                all_positive_one_block_files=sum(r['all_positive_one_block'] for r in members),
                all_cells_full_support_files=sum(r['all_cells_full_support'] for r in members),zero_event_support_files=sum(r['zero_event_support'] for r in members),
                zero_full_reference_support_files=sum(r['full_reference_support_seconds']==0 for r in members)))
    return dict(rows=output,scope='Descriptive destinations of all native cells/slots and previously matched IDs, plus new-only matches. No new matching, prediction, fit, selector or causal attribution.')


def source_paths():return [Path(__file__),HERE/'edge_reliability.py',HERE/'edge_destination_protocol.md',ROOT/'tests/test_edge_destination.py',ROOT/'chordrec/model.py']


def build_manifest(inputs):
    audits={};ledgers={}
    for name,expected in AUDITS.items():
        process=inputs.document(BASE/(name+'_process_binding.json'),expected)
        require(process['status']=='passed','Completed upstream audit')
        run_path=BASE/name/'run.json';run=inputs.document(run_path,process['run_sha256']);require(run['status']=='passed','Upstream PASS');audits[name]=run
        ledger_path=BASE/name/'input_hashes.json';ledgers[name]=inputs.document(ledger_path,run['artifacts'][relative(ledger_path)])
    ledger=ledgers['structured_sequence_output_audit'];parent=inputs.document(PARENT/'freeze.json',audits['structured_sequence_output_audit']['study_freeze_sha256'])
    require(audits['structured_sequence_audit']['study_freeze_sha256']==digest(PARENT/'freeze.json'),'Same completed scientific generation')
    manifest=inputs.document(PARENT/'manifest.json',parent['manifest_sha256'])
    for stage in ('observation','target','prediction','evaluation','full_output'):
        p=PARENT/(stage+'_complete.json');marker=inputs.document(p,ledger[relative(p)])
        require(marker['status']=='complete' and marker['freeze_sha256']==digest(PARENT/'freeze.json'),'Completed parent stage '+stage)
    records=[]
    for original in manifest['records']:
        row={k:original[k] for k in ('id','dataset','fit_group','source_group','fold','duration','event_count','prefix_support_seconds','full_support_seconds')}
        paths=dict(observation=PARENT/'observations'/(row['id']+'.npz'),target=PARENT/'targets'/(row['id']+'.npz'),full_output=PARENT/'full_output/records'/(row['id']+'.json'))
        paths.update({m:PARENT/'predictions'/m/(row['id']+'.npz') for m in METHODS})
        row['paths']={k:relative(p) for k,p in paths.items()}
        for k,p in paths.items():
            inputs.track(p,ledger[relative(p)])
            if k!='full_output':require(ledgers['structured_sequence_audit'][relative(p)]==ledger[relative(p)],'Both audited source inventories agree')
        records.append(row)
    require(len(records)==418 and len(manifest['groups'])==145 and sum(r['event_count'] for r in records)==38567,'Fixed complete natural inventory')
    return dict(records=records,groups=manifest['groups'],methods=list(METHODS),counts=dict(records=418,groups=145,cells=38567,native_edges=38149))


def prepare(study):
    require(not study.exists(),'New ledger study directory');sources={relative(p):digest(p) for p in source_paths()}
    test_path=HERE/'edge_destination_pre_execution_tests.json';tests=read(test_path)
    require(tests['status']=='passed' and tests['sources_unchanged'] and tests['sources']==sources,'Exact source-bound toy tests')
    inputs=Inputs();manifest=build_manifest(inputs);study.mkdir(parents=True);save(study/'manifest.json',manifest)
    for p in source_paths():
        dest=study/'source_snapshot'/relative(p);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)
    save(study/'freeze.json',dict(schema='edge_destination_v1',sources=sources,inputs=inputs.hashes,manifest_sha256=digest(study/'manifest.json'),
                                 test_record={relative(test_path):digest(test_path)},versions={k:importlib.metadata.version(k) for k in ('numpy','scipy')},
                                 input_hash_seconds_nested=inputs.seconds,input_bytes_hashed=inputs.bytes))
    return manifest['counts']


def check(study):
    frozen=read(study/'freeze.json')
    for section in ('sources','inputs','test_record'):
        for p,sha in frozen[section].items():require(digest(path_of(p))==sha,'Frozen '+section)
    for p,sha in frozen['sources'].items():require(digest(study/'source_snapshot'/p)==sha,'Frozen source snapshot')
    for k,v in frozen['versions'].items():require(importlib.metadata.version(k)==v,'Frozen numerical version')
    require(digest(study/'manifest.json')==frozen['manifest_sha256'],'Frozen manifest')
    return read(study/'manifest.json')


def complete(study,name,files,**kwargs):
    save(study/(name+'_complete.json'),dict(status='complete',freeze_sha256=digest(study/'freeze.json'),artifacts={relative(p):digest(p) for p in files},**kwargs))


def completed_observations(study):
    manifest=check(study);marker=read(study/'observation_complete.json');folder=study/'observations'
    expected={relative(folder/(r['id']+'.json')) for r in manifest['records']}
    require(marker['status']=='complete' and marker['freeze_sha256']==digest(study/'freeze.json') and marker['target_contents_read'] is False
            and set(marker['artifacts'])==expected=={relative(p) for p in folder.rglob('*') if p.is_file()},'Complete target-free observation barrier')
    require(marker['counts']==manifest['counts'],'Complete fixed observation counts')
    for p,sha in marker['artifacts'].items():require(digest(path_of(p))==sha,'Bound observation artifact')
    for r in manifest['records']:
        row=read(folder/(r['id']+'.json'));n=r['event_count']
        require(row['id']==r['id'] and row['event_count']==n and len(row['cells'])==n and len(row['native_edges'])==max(0,n-1)
                and [c['cell_index'] for c in row['cells']]==list(range(n))
                and [e['edge_index'] for e in row['native_edges']]==list(range(max(0,n-1))) and row['target_contents_read'] is False,'Complete per-record observation cells/edges')
    return manifest,marker


def observe(study):
    tick=time.perf_counter();manifest=check(study);folder=study/'observations';folder.mkdir(exist_ok=False);files=[];counts=Counter()
    for r in manifest['records']:
        obs=read_npz(path_of(r['paths']['observation']));paths={m:read_npz(path_of(r['paths'][m])) for m in METHODS}
        for m,p in paths.items():require(np.array_equal(p['times'],obs['times']),'Exact same event clock')
        result=observe_record(r,obs['times'],obs['original'],{m:p['path'] for m,p in paths.items()})
        p=folder/(r['id']+'.json');save(p,result);files.append(p)
        counts.update(records=1,cells=len(result['cells']),native_edges=len(result['native_edges']))
    counts['groups']=len(manifest['groups']);require(dict(counts)==manifest['counts'],'Complete observation inventory')
    complete(study,'observation',files,counts=dict(counts),target_contents_read=False,internal_seconds_before_marker=time.perf_counter()-tick)
    return dict(counts)


def annotate(study):
    tick=time.perf_counter();manifest,_=completed_observations(study);folder=study/'annotations';folder.mkdir(exist_ok=False);results=[];files=[]
    for r in manifest['records']:
        result=annotate_record(r,read(study/'observations'/(r['id']+'.json')),read_npz(path_of(r['paths']['target'])),read(path_of(r['paths']['full_output'])))
        p=folder/(r['id']+'.json');save(p,result);files.append(p);results.append(result)
    p=folder/'summary.json';save(p,summarize(results,manifest['groups']));files.append(p)
    complete(study,'annotation',files,observation_complete_sha256=digest(study/'observation_complete.json'),counts=manifest['counts'],
             new_matching_called=False,new_predictions_generated=False,internal_seconds_before_marker=time.perf_counter()-tick)
    return manifest['counts']


def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=('prepare','observe','annotate'));parser.add_argument('--study',type=Path,default=DEFAULT)
    args=parser.parse_args();print(dict(prepare=prepare,observe=observe,annotate=annotate)[args.stage](args.study),flush=True)


if __name__=='__main__':main()
