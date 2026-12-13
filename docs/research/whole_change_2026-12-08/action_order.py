"""Cached endpoint-order diagnostic; no fitting, signal extraction or action policy."""
from __future__ import annotations
import argparse
import importlib.util
from pathlib import Path
import shutil
import time
import numpy as np

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('action_order_existing_io',HERE/'action_evidence.py')
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
ROOT=old.ROOT
require,read,save,digest,relative,path_of,archive=old.require,old.read,old.save,old.digest,old.relative,old.path_of,old.archive
DEFAULT=ROOT/'results/whole_change/action_order'
UPSTREAM=ROOT/'results/whole_change/action_evidence_r2'
AUDIT=ROOT/'results/whole_change/action_evidence_audit_r2'
PROCESS=ROOT/'results/whole_change/action_evidence_audit_r2_process_binding.json'
PROTOCOL=HERE/'action_order_protocol.md'
SIGN_EPS=1e-12
PRIMARY_EPS=1e-9


def endpoint(values,a,b,indices):
    d=[float(values[j,b])-float(values[j,a]) for j in indices]
    entry,exit=d[1]-d[0],d[2]-d[3]
    return dict(d_endpoints=d,entry=entry,exit=exit,T=min(entry,exit),
                signs=[1 if v>SIGN_EPS else -1 if v < -SIGN_EPS else 0 for v in (entry,exit)])


def observation(record,observed,arrays,saved):
    """Reverse complete weighted tuples within original runs; never move the target."""
    original=old.observe_record(observed,arrays)
    require(all(np.allclose(original[k],saved[k],atol=1e-12,rtol=0) for k in ('features','run_E','run_P')),'Previously audited n21 run observations')
    widths=np.diff(np.r_[arrays['times'],observed['duration']]);reverse_indices=np.arange(len(widths));run_checks=[]
    reverse_means={s:[] for s in ('E','P')}
    for run in observed['runs']:
        lo,hi=run['lo'],run['hi'];idx=np.arange(lo,hi)[::-1];reverse_indices[lo:hi]=idx
        changed=not (np.array_equal(widths[lo:hi],widths[idx]) and all(np.array_equal(arrays[s][lo:hi],arrays[s][idx]) for s in ('E','P')))
        delta=0.
        for s in ('E','P'):
            mean=np.average(np.asarray(arrays[s][idx],np.float64),axis=0,weights=widths[idx])
            reverse_means[s].append(mean);before=original['run_'+s][run['run_index']]
            require(np.allclose(mean,before,atol=1e-12,rtol=0),'Reversed tuple mean preservation')
            delta=max(delta,float(np.max(np.abs(mean-before))))
        run_checks.append(dict(run_index=run['run_index'],tuple_order_unchanged=not changed,mean_max_abs_difference=delta))
    cases=[];max_feature_delta=0.
    for j,case in enumerate(observed['abas']):
        i=case['run_index'];lo,hi=case['event_start'],case['event_end_exclusive'];a,b=case['a_state'],case['b_state']
        indices=np.array([lo-1,lo,hi-1,hi]);reversed_indices=reverse_indices[indices]
        row={**old.case_metadata(record,{'abas':[case]})[0],
             'native_endpoint_indices':indices.tolist(),'reversed_endpoint_indices':reversed_indices.tolist(),
             'tuple_order_unchanged':all(run_checks[k]['tuple_order_unchanged'] for k in (i-1,i,i+1)),
             'run_event_counts':[observed['runs'][k]['hi']-observed['runs'][k]['lo'] for k in (i-1,i,i+1)]}
        row['all_singleton']=row['run_event_counts']==[1,1,1]
        values=list(original['features'][j,:6]);others=[k for k in range(24) if k not in (a,b)]
        for s in ('E','P'):
            for k in (i-1,i,i+1):
                v=reverse_means[s][k];values.extend([v[b]-v[a],max(v[others])-max(v[a],v[b])])
            row[s+'_native']=endpoint(arrays[s],a,b,indices);row[s+'_reversed']=endpoint(arrays[s],a,b,reversed_indices)
            row[s+'_endpoints_unchanged']=row[s+'_native']['d_endpoints']==row[s+'_reversed']['d_endpoints']
            row[s+'_T_unchanged']=row[s+'_native']['T']==row[s+'_reversed']['T']
        for order in ('native','reversed'):
            require(row['E_'+order]['entry']>0 and row['E_'+order]['exit']>0,'Argmax-defined E structural positivity')
        require(np.allclose(values,original['features'][j],atol=1e-12,rtol=0),'All n21 G/E/P features preserved')
        max_feature_delta=max(max_feature_delta,float(np.max(np.abs(np.asarray(values)-original['features'][j]))));cases.append(row)
    return dict(id=record['id'],cases=cases,run_checks=run_checks,
                feature_max_abs_difference=max_feature_delta,source_geometry_preserved=True,targets_read=False)


def auc(scores,labels):
    """Failure is positive; exact score ties receive one half."""
    scores=np.asarray(scores,float);labels=np.asarray(labels)
    require(scores.shape==labels.shape and np.isfinite(scores).all(),'Finite aligned AUC observations')
    positive=scores[labels==0];negative=scores[labels==1]
    if not len(positive) or not len(negative):return None
    difference=positive[:,None]-negative[None,:]
    return float(np.mean((difference>0)+.5*(difference==0)))


def summaries(manifest,rows):
    groups=[];descriptive=[]
    for fold in manifest['folds']:
        chosen=[r for r in rows if r['fit_group']==fold['group']];labels=[old.CLASSES[r['target_class']] for r in chosen]
        result=dict(group=fold['group'],dataset=fold['group'].split(':')[0],cases=len(chosen),
                    strong=labels.count(1),failure=labels.count(0),neutral=labels.count(-1))
        for source in ('E','P'):
            for order in ('native','reversed'):result[source+'_'+order+'_AUC']=auc([r[source+'_'+order]['T'] for r in chosen],labels)
        result['P_native_minus_reversed']=None if result['P_native_AUC'] is None else result['P_native_AUC']-result['P_reversed_AUC']
        result['P_T_unchanged']=sum(r['P_T_unchanged'] for r in chosen)
        result['tuple_order_unchanged']=sum(r['tuple_order_unchanged'] for r in chosen)
        result['all_singleton']=sum(r['all_singleton'] for r in chosen);groups.append(result)
    primary=[]
    for dataset in ('klangio','idmt'):
        mixed=[r for r in groups if r['dataset']==dataset and r['P_native_AUC'] is not None]
        def means(items):
            native=float(np.mean([r['P_native_AUC'] for r in items])) if items else None
            difference=float(np.mean([r['P_native_minus_reversed'] for r in items])) if items else None
            return dict(groups=len(items),native_AUC=native,native_minus_reversed=difference,
                        passes=bool(items and native>.5+PRIMARY_EPS and difference>PRIMARY_EPS))
        omitted=[dict(omitted_group=r['group'],**means([s for s in mixed if s['group']!=r['group']])) for r in mixed]
        primary.append(dict(dataset=dataset,**means(mixed),mixed_decisive_actions=sum(r['strong']+r['failure'] for r in mixed),
                            single_group_omissions=omitted,all_omissions_pass=len(mixed)>1 and all(r['passes'] for r in omitted)))
    pools=[('dataset',d,[r for r in rows if r['dataset']==d]) for d in ('klangio','idmt')]
    pools += [('source_group',f['group'],[r for r in rows if r['fit_group']==f['group']]) for f in manifest['folds']]
    for level,name,pool in pools:
        for target in old.CLASSES:
            take=[r for r in pool if r['target_class']==target]
            for source in ('E','P'):
                for order in ('native','reversed'):
                    descriptive.append(dict(level=level,name=name,target_class=target,source=source,order=order,cases=len(take),
                        sign_counts={f'{a},{b}':sum(r[source+'_'+order]['signs']==[a,b] for r in take) for a in (-1,0,1) for b in (-1,0,1)},
                        T_quantiles=np.quantile([r[source+'_'+order]['T'] for r in take],[0,.25,.5,.75,1],method='linear').tolist() if take else None,
                        duration_loss=sum(r['duration_loss'] for r in take),identity_loss=sum(r['identity_loss'] for r in take),
                        labelled_identity_loss=sum(r['labelled_identity_loss'] for r in take),timing_identity_loss=sum(r['timing_identity_loss'] for r in take),
                        reverse_T_unchanged=sum(r[source+'_T_unchanged'] for r in take),tuple_order_unchanged=sum(r['tuple_order_unchanged'] for r in take),all_singleton=sum(r['all_singleton'] for r in take)))
    return dict(groups=groups,primary=primary,descriptive=descriptive,
                primary_passes=all(r['passes'] and r['all_omissions_pass'] for r in primary),new_action_policy=False)


def source_paths(prior):
    return sorted({*(path_of(p) for p in prior['sources']),Path(__file__),PROTOCOL,ROOT/'tests/test_action_order.py'})


def prepare(study,*,test_record):
    started=time.perf_counter();study=Path(study).resolve();require(not study.exists(),'Preserve previous attempts')
    inputs=old.core.Inputs();audit=inputs.json(AUDIT/'run.json');process=inputs.json(PROCESS)
    require(audit['status']==process['status']=='passed' and audit['cases']==1955 and audit['records']==418 and audit['models']==444,'Completed audited n21')
    inputs.verify(process['artifacts']);require(process['artifacts'].get(relative(AUDIT/'run.json'))==digest(AUDIT/'run.json'),'Post-exit audit binding')
    ledger=inputs.json(AUDIT/'input_hashes.json',audit['artifacts'][relative(AUDIT/'input_hashes.json')])
    prior=inputs.json(UPSTREAM/'freeze.json',audit['study_freeze_sha256'])
    manifest=inputs.json(UPSTREAM/'manifest.json',prior['manifest_sha256'])
    for record in manifest['records']:
        record['previous_observation']=relative((UPSTREAM/'observations/records'/(record['id']+'.npz')).resolve())
        for key in ('original_runs','observation_npz','action_targets','previous_observation'):
            p=record[key];require(p in ledger,'Previously audited source binding: '+p);inputs.track(path_of(p),ledger[p])
    manifest['expected_mixed_coverage']=[[8,155],[34,683]]
    require(manifest['counts']['records']==418 and manifest['counts']['groups']==145 and manifest['counts']['cases']==1955,'Fixed complete scope')
    inputs.verify(prior['sources'])
    sources={relative(p):digest(p) for p in source_paths(prior)};tests=inputs.json(test_record)
    require(tests['status']=='passed' and tests['sources']==sources and tests['sources_unchanged'] is True and tests['passed']>0 and tests['errors']==tests['failures']==0,'Source-bound synthetic tests')
    study.mkdir();save(study/'manifest.json',manifest)
    for name in sources:
        p=study/'source_snapshot'/name;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path_of(name),p)
    save(study/'freeze.json',dict(schema='action_order_v1',sources=sources,inputs={relative(p):s for p,s in inputs.hashes.items()},
        manifest_sha256=digest(study/'manifest.json'),test_record=relative(test_record),versions=old.versions(),sign_epsilon=SIGN_EPS,primary_epsilon=PRIMARY_EPS,
        auc_ties='exact',mean_replay_atol=1e-12,mean_replay_rtol=0.,new_models=False,new_paths=False,
        input_hash_seconds_nested=inputs.hash_seconds,input_bytes_hashed=inputs.bytes_hashed,internal_seconds_before_marker=time.perf_counter()-started))
    return dict(status='prepared',records=418,cases=1955)


def check(study):
    study=Path(study).resolve();f=read(study/'freeze.json')
    require(f['schema']=='action_order_v1' and f['versions']==old.versions() and f['sign_epsilon']==SIGN_EPS and f['primary_epsilon']==PRIMARY_EPS
            and f['auc_ties']=='exact' and f['mean_replay_atol']==1e-12 and f['mean_replay_rtol']==0.,'Fixed diagnostic')
    require(digest(study/'manifest.json')==f['manifest_sha256'],'Manifest bytes')
    for section in ('sources','inputs'):
        for p,sha in f[section].items():require(digest(path_of(p))==sha,'Frozen source/input changed')
    for p,sha in f['sources'].items():require(digest(study/'source_snapshot'/p)==sha,'Source snapshot changed')
    return read(study/'manifest.json'),f


def observe(study):
    started=time.perf_counter();study=Path(study).resolve();manifest,_=check(study);folder=study/'observations';folder.mkdir(exist_ok=False);artifacts={}
    count=0
    for record in manifest['records']:
        result=observation(record,read(path_of(record['original_runs'])),archive(path_of(record['observation_npz'])),archive(path_of(record['previous_observation'])))
        require([r['case_id'] for r in result['cases']]==[r['case_id'] for r in manifest['cases'][record['case_lo']:record['case_hi']]],'Complete case order')
        p=folder/(record['id']+'.json');save(p,result);artifacts[relative(p)]=digest(p);count+=len(result['cases'])
    require(count==len(manifest['cases']),'All case observations');check(study)
    save(study/'observations_complete.json',dict(status='complete',freeze_sha256=digest(study/'freeze.json'),artifacts=artifacts,
        records=len(manifest['records']),cases=count,targets_read=False,artifact_payload_bytes=sum(path_of(p).stat().st_size for p in artifacts),internal_seconds_before_marker=time.perf_counter()-started))
    return dict(status='complete',cases=count)


def completed_observations(study,manifest):
    study=Path(study);marker=read(study/'observations_complete.json');expected={relative(study/'observations'/(r['id']+'.json')) for r in manifest['records']}
    require(marker['status']=='complete' and marker['freeze_sha256']==digest(study/'freeze.json') and marker['targets_read'] is False
            and marker['cases']==len(manifest['cases']) and marker['records']==len(manifest['records']),'All-observations-before-targets barrier')
    require(set(marker['artifacts'])==expected=={relative(p) for p in (study/'observations').rglob('*') if p.is_file()},'Exact observation inventory')
    for p,sha in marker['artifacts'].items():require(digest(path_of(p))==sha,'Observed bytes changed')
    for record in manifest['records']:
        data=read(study/'observations'/(record['id']+'.json'));expected=manifest['cases'][record['case_lo']:record['case_hi']]
        require(data['id']==record['id'] and [r['case_id'] for r in data['cases']]==[r['case_id'] for r in expected],
                'Complete per-record case identities before target attachment')
    return marker


def annotate(study):
    started=time.perf_counter();study=Path(study).resolve();manifest,_=check(study);completed_observations(study,manifest);rows=[]
    folder=study/'annotations';folder.mkdir(exist_ok=False)
    for record in manifest['records']:
        observed=read(study/'observations'/(record['id']+'.json'));target=read(path_of(record['action_targets']))
        require(observed['id']==target['id']==record['id'] and len(observed['cases'])==len(target['actions']),'Exact target record join')
        for row,action in zip(observed['cases'],target['actions']):
            require(row['case_id']==action['case_id'] and all(row[k]==action[k] for k in ('run_index','a_state','b_state','event_start','event_end_exclusive','start','end')),'Exact unchanged action geometry')
            row.update({k:action[k] for k in ('correct_seconds_delta','middle_A_seconds','middle_B_seconds','middle_other_supported_seconds',
                                               'middle_reference_support_seconds','middle_cell_seconds','zero_middle_reference_support')})
            row.update(target_class=action['target_class'],duration_loss=action['duration_effect']=='loss',
                       labelled_identity_loss=bool(action['labelled_trace']['lost']),timing_identity_loss=bool(action['timing_trace']['lost']))
            row['identity_loss']=row['labelled_identity_loss'] or row['timing_identity_loss'];rows.append(row)
    report=summaries(manifest,rows)
    require([(r['groups'],r['mixed_decisive_actions']) for r in report['primary']]==[tuple(v) for v in manifest['expected_mixed_coverage']],'Fixed inherited mixed-group coverage')
    save(folder/'cases.json',rows);save(folder/'summaries.json',report);check(study)
    save(study/'annotation_complete.json',dict(status='complete',freeze_sha256=digest(study/'freeze.json'),observations_complete_sha256=digest(study/'observations_complete.json'),
        artifacts={relative(p):digest(p) for p in folder.iterdir()},records=len(manifest['records']),cases=len(rows),groups=len(manifest['groups']),
        primary_passes=report['primary_passes'],new_action_policy=False,internal_seconds_before_marker=time.perf_counter()-started))
    return dict(status='complete',cases=len(rows),primary_passes=report['primary_passes'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('stage',choices=('prepare','observe','annotate'))
    parser.add_argument('--study',type=Path,default=DEFAULT);parser.add_argument('--test-record',type=Path)
    args=parser.parse_args();start=time.perf_counter()
    try:result=prepare(args.study,test_record=args.test_record) if args.stage=='prepare' else globals()[args.stage](args.study)
    except Exception as error:
        if args.study.exists() and not (args.study/(args.stage+'_failure.json')).exists():save(args.study/(args.stage+'_failure.json'),dict(status='failed',error=str(error),wall_seconds=time.perf_counter()-start))
        raise
    print(result,flush=True)
