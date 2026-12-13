"""Join frozen same-edge observations before attaching inherited identity targets."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import time
import numpy as np
from scipy.stats import rankdata

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
BASE=ROOT/'results/whole_change'
DEFAULT=BASE/'edge_reliability'
PROTOCOL=HERE/'edge_reliability_protocol.md'
EPS=1e-9
CATEGORIES=('matched_reference_change','stable_interior','unmatched_nonstable','outside_reference')
FOUR=('N_only','S_only','both','neither','target_unknown')

def require(value,message):
    if not value: raise ValueError(message)
def read(path): return json.loads(Path(path).read_text())
def relative(path): return str(Path(path).resolve().relative_to(ROOT)) if Path(path).resolve().is_relative_to(ROOT) else str(Path(path).resolve())
def path_of(path): return ROOT/path
def digest(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+'\n')
def versions(): return {k:importlib.metadata.version(k) for k in ('numpy','scipy')}
def source_paths(): return [Path(__file__),PROTOCOL,ROOT/'tests/test_edge_reliability.py']

class Inputs:
    def __init__(self): self.hashes={};self.seconds=0.;self.bytes=0
    def track(self,path,expected=None):
        path=Path(path);tick=time.perf_counter();sha=digest(path)
        require(expected is None or sha==expected,'Previously bound bytes: '+str(path))
        self.hashes[relative(path)]=sha;self.seconds+=time.perf_counter()-tick;self.bytes+=path.stat().st_size
        return sha
    def document(self,path,expected=None): self.track(path,expected);return read(path)

def build_manifest(inputs):
    ledgers={};runs={}
    for name in ('anchor_temporal','identity_pair','grouped_identity'):
        run=inputs.document(BASE/(name+'_audit')/'run.json');require(run['status']=='passed','Upstream audit PASS')
        runs[name]=run
        ledgers[name]=inputs.document(BASE/(name+'_audit')/'inputs.json')
    process=inputs.document(BASE/'action_evidence_audit_r2_process_binding.json')
    require(process['status']=='passed','Completed n21 audit process')
    audit=inputs.document(BASE/'action_evidence_audit_r2/run.json',process['artifacts']['results/whole_change/action_evidence_audit_r2/run.json'])
    ledger=inputs.document(BASE/'action_evidence_audit_r2/input_hashes.json',process['artifacts']['results/whole_change/action_evidence_audit_r2/input_hashes.json'])
    require(audit['status']=='passed','Audited natural scope')
    prior=inputs.document(BASE/'action_evidence_r2/freeze.json',audit['study_freeze_sha256'])
    scope=inputs.document(BASE/'action_evidence_r2/manifest.json',prior['manifest_sha256'])
    require(ledger['results/whole_change/action_evidence_r2/manifest.json']==prior['manifest_sha256'],'Scope audit binding')
    manifests={};producer_artifacts={}
    for name in ledgers:
        base=BASE/name;frozen=inputs.document(base/'freeze.json',runs[name]['freeze_sha256']);p=base/'manifest.json'
        expected=frozen['manifest_sha256'] if name=='anchor_temporal' else frozen['inputs'][relative(p)]
        require(ledgers[name][relative(p)]==expected,'Audit/producer manifest binding');manifests[name]=inputs.document(p,expected)
        if name=='grouped_identity':continue
        observed=inputs.document(base/'observation_complete.json',ledgers[name][relative(base/'observation_complete.json')])
        annotated=inputs.document(base/'annotation_complete.json',ledgers[name][relative(base/'annotation_complete.json')])
        require(observed['status']==annotated['status']=='complete' and observed['freeze_sha256']==annotated['freeze_sha256']==runs[name]['freeze_sha256'],'Completed producer generation')
        if name=='anchor_temporal':
            acoustic=inputs.document(base/'acoustic_manifest.json',observed['acoustic_manifest_sha256'])
            require(annotated['acoustic_manifest_sha256']==observed['acoustic_manifest_sha256'],'Acoustic/annotation generation')
            producer_artifacts[name]={**acoustic['artifacts'],**annotated['artifacts']}
        else:
            require(annotated['observation_complete_sha256']==digest(base/'observation_complete.json'),'Pair annotation generation')
            producer_artifacts[name]={**observed['artifacts'],**annotated['artifacts']}
    n11={r['id']:r for r in manifests['anchor_temporal']['records']};n12={r['id']:r for r in manifests['identity_pair']['records']}
    real={r['id']:r for r in manifests['grouped_identity']['records'] if r['role']=='real_oof'}
    require(len(real)==418 and set(real)=={r['id'] for r in scope['records']},'All 418 natural records')
    records=[]
    for ident,original in sorted(real.items()):
        require(all(original[k]==n11[ident][k]==n12[ident][k] for k in ('duration','event_count','evidence','evidence_sha256','audio_sha256','dataset','population','source_group')),'Exact inherited record ownership')
        row={k:original[k] for k in ('id','dataset','population','source_group','duration','event_count','audio_sha256','evidence_sha256')}
        row['fit_group']=row['dataset']+':'+row['source_group']
        paths={'n11_acoustic':('anchor_temporal',f'acoustic/{ident}/on_{ident}.json'),
               'n11_annotation':('anchor_temporal',f'annotations/records/{ident}.json'),
               'n12_observation':('identity_pair',f'observations/{ident}/edges.json'),
               'n12_archive':('identity_pair',f'observations/{ident}/evidence.npz'),
               'n12_annotation':('identity_pair',f'annotations/records/{ident}.json')}
        for key,(name,suffix) in paths.items():
            p=BASE/name/suffix;row[key]=relative(p)
            require(ledgers[name][relative(p)]==producer_artifacts[name][relative(p)],'Producer/audit cache binding')
            inputs.track(p,producer_artifacts[name][relative(p)])
        records.append(row)
    groups=sorted({r['fit_group'] for r in records});counts=dict(records=len(records),groups=len(groups),events=sum(r['event_count'] for r in records),edges=sum(max(0,r['event_count']-1) for r in records),zero_reference_records=26)
    require(counts==dict(records=418,groups=145,events=38567,edges=38149,zero_reference_records=26),'Fixed natural inventory')
    return dict(records=records,groups=groups,counts=counts,scope='Existing own-grid caches only; older Klangio historical frame-cache hashes remain unknown. No acoustic alignment, inference, fitting, path editing or reference rematching.')

def observe_record(record,acoustic,pairs,arrays):
    """Read only original evidence, geometry and target-free pair summaries."""
    times,path=arrays['times'],arrays['path'];n=len(times)
    require(n==record['event_count'] and acoustic['grid_id']==acoustic['measured_audio_id']==record['id']==pairs['id'] and acoustic['own_grid'] is True,'Own-grid identity')
    require(acoustic['duration']==record['duration'] and np.array_equal(times,acoustic['times']) and np.array_equal(path,acoustic['path']) and np.array_equal(times[1:],acoustic['edge_times']),'Exact event geometry')
    require(arrays['neural'].shape==arrays['projection'].shape==(n,24) and np.isfinite(arrays['neural']).all() and np.isfinite(arrays['projection']).all() and np.array_equal(path,np.argmax(arrays['neural'],axis=1)),'Original source arrays')
    require(pairs['reference_contents_read'] is False and pairs['score_order']==['N','S','R','Q'] and len(pairs['edges'])==max(0,n-1) and arrays['top_masks'].shape==(4,max(0,n-1),24,24),'Complete inherited top sets')
    rows=[]
    for i,source in enumerate(pairs['edges']):
        kind='internal' if path[i]==path[i+1] else 'run_boundary'
        require(source['edge_index']==i and source['time']==float(times[i+1]) and source['joint_pair']==path[i:i+2].tolist() and source['original_edge_type']==kind,'Exact pair edge join')
        row=dict(edge_index=i,time=float(times[i+1]),joint_pair=source['joint_pair'],original_edge_type=kind)
        for j,name in enumerate(('N','S')):
            top=np.asarray(arrays['top_masks'][j,i],bool);summary=source['scores'][name];change=int(np.count_nonzero(top & ~np.eye(24,dtype=bool)))
            require(int(top.sum())==summary['top_size'] and change==summary['top_change_count'] and int(np.trace(top))==summary['top_stay_count'],'Bound top-set summary')
            row[name+'_summary']=summary;row[name+'_unique_change']=summary['top_size']==change==1
            row[name+'_pair']=np.argwhere(top)[0].tolist() if summary['top_size']==1 else None
        require(row['N_pair'] is None or row['N_pair']==row['joint_pair'],'Unique N candidate equals original E pair')
        row.update(in_A=kind=='run_boundary' and row['N_unique_change'],in_B=kind=='internal' and row['S_unique_change'],N_change_minus_stay=source['scores']['N']['change_minus_stay'])
        require(np.isfinite(row['N_change_minus_stay']),'Finite original N contrast')
        for view in ('full','internal'):
            key='projected_'+view;signal=acoustic['signals'][key]
            require(len(signal['rank'])==len(signal['distance'])==len(signal['reason'])==max(0,n-1) and len(acoustic['coverage'][key])==n,'Full edge/support inventory')
            row['P_'+view]={k:signal[k][i] for k in ('distance','rank','reason')}
            row['P_'+view].update(left_coverage=acoustic['coverage'][key][i],right_coverage=acoustic['coverage'][key][i+1])
            value=row['P_'+view]['rank'];require(value is None or (np.isfinite(value) and 0<=value<=1),'Finite-or-missing inherited rank')
        rows.append(row)
    return dict(id=record['id'],events=n,edges=rows,targets_read=False)

def attach_record(record,observed,target,n11):
    require(record['id']==observed['id']==target['id']==n11['id'] and len(observed['edges'])==len(target['edges']),'Exact annotation ownership')
    rows=[]
    for obs,t in zip(observed['edges'],target['edges']):
        require(all(obs[k]==t[k] for k in ('edge_index','time','joint_pair','original_edge_type')),'Exact target edge join')
        require(t['reference_category'] in CATEGORIES and (t['target_pair'] is not None)==(t['reference_category'] in CATEGORIES[:2]),'Inherited target/null policy')
        row={**t,**obs,**{k:record[k] for k in ('id','dataset','population','source_group','fit_group')}}
        for name in ('N','S'):
            require(all(t['scores'][name][k]==v for k,v in obs[name+'_summary'].items()),'Annotation did not change original score summary')
            row[name+'_correct']=None if t['target_pair'] is None else bool(obs[name+'_pair'] is not None and obs[name+'_pair']==t['target_pair'])
            require(row[name+'_correct']==t['scores'][name]['unique_correct'],'Inherited unique target equality')
        row['fourway']='target_unknown' if t['target_pair'] is None else 'both' if row['N_correct'] and row['S_correct'] else 'N_only' if row['N_correct'] else 'S_only' if row['S_correct'] else 'neither'
        row['primary_usable']=row['in_A'] and t['target_pair'] is not None and row['P_full']['rank'] is not None
        rows.append(row)
    return dict(id=record['id'],edges=rows,zero_reference_support=target['zero_reference_support'],reference_attachment=n11['reference_attachment'])

def auc(scores,labels):
    scores=np.asarray(scores,float);labels=np.asarray(labels,bool);require(scores.shape==labels.shape and np.isfinite(scores).all(),'Finite aligned AUC values')
    positive=int(labels.sum());negative=len(labels)-positive
    return None if not positive or not negative else float((rankdata(scores,method='average')[labels].sum()-positive*(positive+1)/2)/(positive*negative))
def quantiles(values):
    finite=[v for v in values if v is not None];return dict(total=len(values),finite=len(finite),missing=len(values)-len(finite),quartiles=np.quantile(finite,[.25,.5,.75],method='linear').tolist() if finite else None)
def summarize(manifest,rows):
    records=[];groups=[];primary=[];descriptive=[]
    by_id={r['id']:[] for r in manifest['records']}
    for row in rows:by_id[row['id']].append(row)
    for rec in manifest['records']:
        all_a=[r for r in by_id[rec['id']] if r['in_A']];take=[r for r in all_a if r['primary_usable']];labels=[r['N_correct'] for r in take]
        p=auc([r['P_full']['rank'] for r in take],labels);n=auc([r['N_change_minus_stay'] for r in take],labels)
        records.append(dict(id=rec['id'],dataset=rec['dataset'],group=rec['fit_group'],candidate_edges=len(all_a),paired_edges=len(take),positive=sum(labels),negative=len(labels)-sum(labels),target_unknown=sum(r['target_pair'] is None for r in all_a),missing_rank=sum(r['target_pair'] is not None and r['P_full']['rank'] is None for r in all_a),P_AUC=p,N_AUC=n,P_minus_N=None if p is None else p-n,null_reason=None if p is not None else 'no_paired_edges' if not take else 'single_target_class'))
    for group in manifest['groups']:
        own=[r for r in records if r['group']==group];valid=[r for r in own if r['P_AUC'] is not None]
        pool=[r for r in rows if r['fit_group']==group];inventory=[]
        for kind in ('run_boundary','internal'):
            for category in CATEGORIES:
                take=[r for r in pool if r['original_edge_type']==kind and r['reference_category']==category]
                inventory.append(dict(edge_type=kind,reference_category=category,fourway={four:dict(edges=sum(r['fourway']==four for r in take),P_full_rank=quantiles([r['P_full']['rank'] for r in take if r['fourway']==four])) for four in FOUR}))
        secondary=[dict(correct=correct,edges=sum(r['in_B'] and r['S_correct'] is correct for r in pool),P_full_rank=quantiles([r['P_full']['rank'] for r in pool if r['in_B'] and r['S_correct'] is correct])) for correct in (True,False,None)]
        positive=[dict(fourway=four,edges=sum(r['in_A'] and r['fourway']==four for r in pool),P_full_rank=quantiles([r['P_full']['rank'] for r in pool if r['in_A'] and r['fourway']==four])) for four in ('N_only','both')]
        groups.append(dict(group=group,dataset=group.split(':')[0],records=len(own),defined_records=len(valid),P_AUC=float(np.mean([r['P_AUC'] for r in valid])) if valid else None,N_AUC=float(np.mean([r['N_AUC'] for r in valid])) if valid else None,P_minus_N=float(np.mean([r['P_minus_N'] for r in valid])) if valid else None,fourway_by_edge_category=inventory,secondary_B=secondary,positive_A_decomposition=positive))
    for dataset in ('klangio','idmt'):
        valid=[r for r in groups if r['dataset']==dataset and r['P_AUC'] is not None]
        def aggregate(values):
            p=float(np.mean([r['P_AUC'] for r in values])) if values else None;delta=float(np.mean([r['P_minus_N'] for r in values])) if values else None
            return dict(valid_groups=len(values),P_AUC=p,P_minus_N=delta,passes=bool(values and p>.5+EPS and delta>EPS))
        omissions=[dict(omitted_group=r['group'],**aggregate([v for v in valid if v['group']!=r['group']])) for r in valid]
        primary.append(dict(dataset=dataset,**aggregate(valid),single_group_omissions=omissions,all_omissions_pass=len(valid)>=2 and all(r['passes'] for r in omissions)))
        pool=[r for r in rows if r['dataset']==dataset]
        for kind in ('run_boundary','internal'):
            for category in CATEGORIES:
                take=[r for r in pool if r['original_edge_type']==kind and r['reference_category']==category]
                for four in FOUR:
                    selected=[r for r in take if r['fourway']==four]
                    descriptive.append(dict(dataset=dataset,edge_type=kind,reference_category=category,fourway=four,edges=len(selected),P_full_rank=quantiles([r['P_full']['rank'] for r in selected]),P_internal_rank=quantiles([r['P_internal']['rank'] for r in selected]),primary_positive=sum(r['in_A'] and r['N_correct'] is True for r in selected),secondary_B=sum(r['in_B'] for r in selected)))
    secondary=[];support=[];positive_decomposition=[]
    for dataset in ('klangio','idmt'):
        for category in ('N_only','both'):
            take=[r for r in rows if r['dataset']==dataset and r['in_A'] and r['fourway']==category]
            positive_decomposition.append(dict(dataset=dataset,fourway=category,edges=len(take),P_full_rank=quantiles([r['P_full']['rank'] for r in take]),N_change_minus_stay=quantiles([r['N_change_minus_stay'] for r in take])))
        for correct in (True,False,None):
            take=[r for r in rows if r['dataset']==dataset and r['in_B'] and r['S_correct'] is correct]
            secondary.append(dict(dataset=dataset,correct=correct,edges=len(take),P_full_rank=quantiles([r['P_full']['rank'] for r in take]),P_internal_rank=quantiles([r['P_internal']['rank'] for r in take]),support={view:dict(missing_reasons=dict(Counter(r['P_'+view]['reason'] for r in take if r['P_'+view]['reason'] is not None)),left_support_fraction=quantiles([r['P_'+view]['left_coverage']['retained_fraction'] for r in take]),right_support_fraction=quantiles([r['P_'+view]['right_coverage']['retained_fraction'] for r in take])) for view in ('full','internal')}))
        for view in ('full','internal'):
            take=[r['P_'+view] for r in rows if r['dataset']==dataset]
            support.append(dict(dataset=dataset,view=view,edges=len(take),rank=quantiles([r['rank'] for r in take]),missing_reasons=dict(Counter(r['reason'] for r in take if r['reason'] is not None)),left_support_fraction=quantiles([r['left_coverage']['retained_fraction'] for r in take]),right_support_fraction=quantiles([r['right_coverage']['retained_fraction'] for r in take])))
    return dict(record_auc=records,group_auc=groups,primary=primary,descriptive=descriptive,positive_A_decomposition=positive_decomposition,secondary_B=secondary,support=support,primary_passes=all(r['passes'] and r['all_omissions_pass'] for r in primary),new_policy=False)

def prepare(study,*,test_record):
    started=time.perf_counter();study=Path(study).resolve();require(not study.exists(),'Preserve previous attempts');inputs=Inputs();manifest=build_manifest(inputs)
    sources={relative(p):digest(p) for p in source_paths()};tests=inputs.document(test_record)
    require(tests['status']=='passed' and tests['sources']==sources and tests['sources_unchanged'] is True and tests['passed']>0 and tests['errors']==tests['failures']==0,'Source-bound synthetic tests')
    study.mkdir();save(study/'manifest.json',manifest)
    for name in sources:
        p=study/'source_snapshot'/name;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path_of(name),p)
    save(study/'freeze.json',dict(schema='edge_reliability_v1',sources=sources,inputs=inputs.hashes,manifest_sha256=digest(study/'manifest.json'),test_record=relative(test_record),versions=versions(),primary_epsilon=EPS,top_epsilon=1e-12,auc_ties='exact',input_hash_seconds_nested=inputs.seconds,input_bytes_hashed=inputs.bytes,internal_seconds_before_marker=time.perf_counter()-started))
    return manifest['counts']
def check(study):
    study=Path(study).resolve();f=read(study/'freeze.json');require(f['schema']=='edge_reliability_v1' and f['versions']==versions() and f['primary_epsilon']==EPS and f['top_epsilon']==1e-12 and f['auc_ties']=='exact','Fixed specification')
    require(digest(study/'manifest.json')==f['manifest_sha256'],'Manifest bytes')
    for section in ('sources','inputs'):
        for p,sha in f[section].items():require(digest(path_of(p))==sha,'Frozen dependency changed')
    for p,sha in f['sources'].items():require(digest(study/'source_snapshot'/p)==sha,'Source snapshot changed')
    return read(study/'manifest.json'),f
def observe(study):
    started=time.perf_counter();study=Path(study).resolve();manifest,_=check(study);folder=study/'observations';folder.mkdir(exist_ok=False);artifacts={};edges=0
    for rec in manifest['records']:
        with np.load(path_of(rec['n12_archive']),allow_pickle=False) as data:arrays={k:data[k] for k in ('times','path','neural','projection','top_masks')}
        result=observe_record(rec,read(path_of(rec['n11_acoustic'])),read(path_of(rec['n12_observation'])),arrays)
        p=folder/(rec['id']+'.json');save(p,result);artifacts[relative(p)]=digest(p);edges+=len(result['edges'])
    require(edges==manifest['counts']['edges'],'All original edges observed');check(study)
    save(study/'observations_complete.json',dict(status='complete',freeze_sha256=digest(study/'freeze.json'),counts=manifest['counts'],artifacts=artifacts,targets_read=False,artifact_payload_bytes=sum(path_of(p).stat().st_size for p in artifacts),internal_seconds_before_marker=time.perf_counter()-started))
    return dict(status='complete',edges=edges)
def completed_observations(study,manifest):
    study=Path(study);m=read(study/'observations_complete.json');expected={relative(study/'observations'/(r['id']+'.json')) for r in manifest['records']}
    require(m['status']=='complete' and m['freeze_sha256']==digest(study/'freeze.json') and m['counts']==manifest['counts'] and m['targets_read'] is False,'Complete observations before targets')
    require(set(m['artifacts'])==expected=={relative(p) for p in (study/'observations').rglob('*') if p.is_file()},'Exact observation inventory')
    for p,sha in m['artifacts'].items():require(digest(path_of(p))==sha,'Observed bytes changed')
    for rec in manifest['records']:
        data=read(study/'observations'/(rec['id']+'.json'));require(data['id']==rec['id'] and data['events']==rec['event_count'] and len(data['edges'])==max(0,rec['event_count']-1) and [r['edge_index'] for r in data['edges']]==list(range(max(0,rec['event_count']-1))) and data['targets_read'] is False,'Complete per-record edges')
    return m
def annotate(study):
    started=time.perf_counter();study=Path(study).resolve();manifest,_=check(study);completed_observations(study,manifest);folder=study/'annotations';folder.mkdir(exist_ok=False);rows=[];zero=0;artifacts={}
    for rec in manifest['records']:
        result=attach_record(rec,read(study/'observations'/(rec['id']+'.json')),read(path_of(rec['n12_annotation'])),read(path_of(rec['n11_annotation'])))
        rows.extend(result['edges']);zero+=int(result['zero_reference_support']);p=folder/'records'/(rec['id']+'.json');save(p,result);artifacts[relative(p)]=digest(p)
    require(zero==manifest['counts']['zero_reference_records'] and len(rows)==manifest['counts']['edges'],'Complete target/null inventory')
    report=summarize(manifest,rows);p=folder/'summaries.json';save(p,report);artifacts[relative(p)]=digest(p);check(study)
    save(study/'annotation_complete.json',dict(status='complete',freeze_sha256=digest(study/'freeze.json'),observations_complete_sha256=digest(study/'observations_complete.json'),counts=manifest['counts'],artifacts=artifacts,primary_passes=report['primary_passes'],new_policy=False,artifact_payload_bytes=sum(path_of(p).stat().st_size for p in artifacts),internal_seconds_before_marker=time.perf_counter()-started))
    return dict(status='complete',primary_passes=report['primary_passes'],edges=len(rows))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('stage',choices=('prepare','observe','annotate'));parser.add_argument('--study',type=Path,default=DEFAULT);parser.add_argument('--test-record',type=Path);args=parser.parse_args();start=time.perf_counter()
    try:result=prepare(args.study,test_record=args.test_record) if args.stage=='prepare' else globals()[args.stage](args.study)
    except Exception as error:
        if args.study.exists() and not (args.study/(args.stage+'_failure.json')).exists():save(args.study/(args.stage+'_failure.json'),dict(status='failed',error=str(error),internal_seconds=time.perf_counter()-start))
        raise
    print(result,flush=True)
