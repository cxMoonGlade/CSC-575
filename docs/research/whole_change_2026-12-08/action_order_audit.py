"""Independent fixed endpoint-order checks; no fitting or action application."""
from __future__ import annotations

import importlib.util
import importlib.metadata
import argparse
import json
import time
import traceback
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
spec=importlib.util.spec_from_file_location('action_order_audit_io',HERE/'whole_action_targets_audit.py')
io=importlib.util.module_from_spec(spec);spec.loader.exec_module(io)
require=io.require
SIGN_EPS=1e-12
PRIMARY_EPS=1e-9


def independent_record(times,E,P,runs,abas,duration):
    """Construct a complete tuple permutation, without changing an audio/path."""
    times=np.asarray(times,float);E=np.asarray(E,float);P=np.asarray(P,float)
    require(E.shape==P.shape==(len(times),24) and np.isfinite(E).all() and np.isfinite(P).all()
            and np.isfinite(times).all() and np.all(np.diff(times)>0),'Original finite native arrays')
    ends=np.r_[times[1:],duration] if len(times) else np.empty(0);widths=ends-times
    require(np.all(widths>0),'Positive native durations')
    path=np.argmax(E,axis=1);cuts=np.r_[0,np.flatnonzero(path[1:]!=path[:-1])+1,len(path)] if len(path) else np.array([0])
    require(len(runs)==len(cuts)-1,'Original maximal run count')
    permutation=np.arange(len(times));original_means={s:[] for s in ('E','P')};reverse_means={s:[] for s in ('E','P')}
    geometry=[]
    for index,(lo,hi) in enumerate(zip(cuts[:-1],cuts[1:])):
        run=runs[index]
        require(run['run_index']==index and run['lo']==lo and run['hi']==hi and run['state']==path[lo]
                and run['start']==times[lo] and run['end']==ends[hi-1],'Original run identity')
        permutation[lo:hi]=np.arange(hi-1,lo-1,-1)
        geometry.append([np.log(float(run['end']-run['start'])),np.log(int(hi-lo))])
    reversed_widths=widths[permutation]
    for s,scores in [('E',E),('P',P)]:
        shuffled=scores[permutation]
        for lo,hi in zip(cuts[:-1],cuts[1:]):
            original_means[s].append(np.einsum('i,ij->j',widths[lo:hi],scores[lo:hi])/sum(widths[lo:hi]))
            reverse_means[s].append(np.einsum('i,ij->j',reversed_widths[lo:hi],shuffled[lo:hi])/sum(reversed_widths[lo:hi]))
        original_means[s]=np.asarray(original_means[s]).reshape(-1,24)
        reverse_means[s]=np.asarray(reverse_means[s]).reshape(-1,24)
        io.close(original_means[s],reverse_means[s],'Run tuple-permutation moment preservation',atol=1e-12)
    require(np.array_equal(path,path[permutation]),'Original E label path retained by tuple permutation')
    centers=[j for j in range(1,len(runs)-1) if runs[j-1]['state']==runs[j+1]['state']]
    require([a['run_index'] for a in abas]==centers,'All and only original ABA centers')
    result=[]
    for aba in abas:
        k=aba['run_index'];a=aba['a_state'];b=aba['b_state'];triple=runs[k-1:k+2]
        require(a!=b and triple[0]['state']==triple[2]['state']==a and triple[1]['state']==b,'Original A-B-A states')
        # entry uses last L / first M; exit uses last M / first R.
        positions=np.array([triple[0]['hi']-1,triple[1]['lo'],triple[1]['hi']-1,triple[2]['lo']])
        row={'run_index':k,'endpoint_indices':positions.tolist(),
             'reversed_endpoint_source_indices':permutation[positions].tolist(),
             'run_event_counts':[r['hi']-r['lo'] for r in triple],
             'all_singleton':all(r['hi']-r['lo']==1 for r in triple),
             'tuple_order_unchanged':all(np.array_equal(widths[r['lo']:r['hi']],widths[permutation[r['lo']:r['hi']]])
                and np.array_equal(E[r['lo']:r['hi']],E[permutation[r['lo']:r['hi']]])
                and np.array_equal(P[r['lo']:r['hi']],P[permutation[r['lo']:r['hi']]]) for r in triple)}
        for source,scores in [('E',E),('P',P)]:
            d=scores[:,b]-scores[:,a]
            for order,at in [('native',positions),('reversed',permutation[positions])]:
                endpoints=d[at];entry=float(endpoints[1]-endpoints[0]);exit=float(endpoints[2]-endpoints[3])
                row[source+'_'+order]={'d_endpoints':endpoints.tolist(),'entry':entry,'exit':exit,'T':min(entry,exit),
                    'both_positive':entry>SIGN_EPS and exit>SIGN_EPS,'signs':[1 if x>SIGN_EPS else -1 if x < -SIGN_EPS else 0 for x in (entry,exit)]}
                if source=='E':require(entry>0 and exit>0,'E positivity follows from exact first-index argmax')
            row[source+'_T_unchanged']=row[source+'_native']['T']==row[source+'_reversed']['T']
            row[source+'_endpoints_unchanged']=row[source+'_native']['d_endpoints']==row[source+'_reversed']['d_endpoints']
        outside=[c for c in range(24) if c not in (a,b)]
        row['features_native']=[v for j in range(k-1,k+2) for v in geometry[j]]
        row['features_reversed']=list(row['features_native'])
        for source in ('E','P'):
            for target,means in [('features_native',original_means[source]),('features_reversed',reverse_means[source])]:
                for j in range(k-1,k+2):row[target].extend([float(means[j,b]-means[j,a]),float(np.max(means[j,outside])-max(means[j,a],means[j,b]))])
        result.append(row)
    return result,{'means_original':original_means,'means_reversed':reverse_means,'permutation':permutation,'widths':widths}


def direct_auc(scores,labels):
    """Failure=0 is positive; all exact ties contribute one half."""
    values=np.asarray(scores,float);labels=np.asarray(labels,int)
    require(values.shape==labels.shape and np.isfinite(values).all() and np.all(np.isin(labels,[-1,0,1])),'Finite scores and fixed three target classes')
    positive=values[labels==0];negative=values[labels==1]
    if not len(positive) or not len(negative):return None
    # Independent exact-midrank U formula; the producer counts pairwise comparisons.
    joined=np.r_[positive,negative];order=np.argsort(joined,kind='stable');ranks=np.empty(len(joined),float)
    lo=0
    while lo<len(order):
        hi=lo+1
        while hi<len(order) and joined[order[hi]]==joined[order[lo]]:hi+=1
        ranks[order[lo:hi]]=(lo+1+hi)/2
        lo=hi
    return (float(ranks[:len(positive)].sum())-len(positive)*(len(positive)+1)/2)/(len(positive)*len(negative))


def paired_groups(group_names,group_ids,labels,native,reversed_scores):
    groups=np.asarray(group_ids,str);labels=np.asarray(labels,int)
    native=np.asarray(native,float);reversed_scores=np.asarray(reversed_scores,float)
    rows=[]
    for group in group_names:
        select=groups==group;y=labels[select];x=native[select];r=reversed_scores[select]
        forward,backward=direct_auc(x,y),direct_auc(r,y)
        rows.append({'group':group,'actions':len(y),'failure':int((y==0).sum()),'strong':int((y==1).sum()),
                     'neutral':int((y<0).sum()),'native_auc':forward,'reversed_auc':backward,
                     'paired_difference':None if forward is None else forward-backward,
                     'unchanged_T_actions':int(np.count_nonzero(x==r))})
    return rows


def paired_decision(group_rows,dataset):
    valid=[r for r in group_rows if r['group'].startswith(dataset+':') and r['native_auc'] is not None]
    def summary(rows):
        native=float(np.mean([r['native_auc'] for r in rows])) if rows else None
        delta=float(np.mean([r['paired_difference'] for r in rows])) if rows else None
        return {'native_auc':native,'paired_difference':delta,'pass':native is not None and native>.5+PRIMARY_EPS and delta>PRIMARY_EPS}
    all_groups=summary(valid)
    omissions=[{'omitted_group':r['group'],'remaining_groups':len(valid)-1,**summary([s for s in valid if s['group']!=r['group']])} for r in valid]
    return {'dataset':dataset,'valid_groups':len(valid),'all_groups':all_groups,'omissions':omissions,
            'supports_order':all_groups['pass'] and bool(omissions) and all(r['pass'] for r in omissions)}


def summary_from_rows(manifest,rows):
    groups=[]
    for fold in manifest['folds']:
        take=[r for r in rows if r['fit_group']==fold['group']]
        y=np.array([{'preservation_failure':0,'isolated_strong':1,'remaining_neutral':-1}[r['target_class']] for r in take],int)
        row={'group':fold['group'],'dataset':fold['group'].split(':')[0],'cases':len(take),
             'failure':int((y==0).sum()),'strong':int((y==1).sum()),'neutral':int((y<0).sum()),
             'P_T_unchanged':sum(r['P_T_unchanged'] for r in take),'tuple_order_unchanged':sum(r['tuple_order_unchanged'] for r in take),
             'all_singleton':sum(r['all_singleton'] for r in take)}
        for source in ('E','P'):
            for order in ('native','reversed'):row[source+'_'+order+'_AUC']=direct_auc([r[source+'_'+order]['T'] for r in take],y)
        row['P_native_minus_reversed']=None if row['P_native_AUC'] is None else row['P_native_AUC']-row['P_reversed_AUC']
        groups.append(row)
    primary=[]
    for dataset in ('klangio','idmt'):
        mixed=[g for g in groups if g['dataset']==dataset and g['P_native_AUC'] is not None]
        converted=[dict(group=g['group'],native_auc=g['P_native_AUC'],paired_difference=g['P_native_minus_reversed']) for g in mixed]
        independent=paired_decision(converted,dataset)
        row={'dataset':dataset,'groups':len(mixed),'native_AUC':independent['all_groups']['native_auc'],
             'native_minus_reversed':independent['all_groups']['paired_difference'],'passes':independent['all_groups']['pass'],
             'mixed_decisive_actions':sum(g['strong']+g['failure'] for g in mixed),
             'single_group_omissions':[dict(omitted_group=r['omitted_group'],groups=r['remaining_groups'],native_AUC=r['native_auc'],
                    native_minus_reversed=r['paired_difference'],passes=r['pass']) for r in independent['omissions']],
             'all_omissions_pass':len(mixed)>1 and all(r['pass'] for r in independent['omissions'])}
        primary.append(row)
    descriptive=[]
    pools=[('dataset',d,[r for r in rows if r['dataset']==d]) for d in ('klangio','idmt')]
    pools += [('source_group',f['group'],[r for r in rows if r['fit_group']==f['group']]) for f in manifest['folds']]
    for level,name,pool in pools:
        for target in ('preservation_failure','isolated_strong','remaining_neutral'):
            take=[r for r in pool if r['target_class']==target]
            for source in ('E','P'):
                for order in ('native','reversed'):
                    values=[r[source+'_'+order]['T'] for r in take]
                    row={'level':level,'name':name,'target_class':target,'source':source,'order':order,'cases':len(take),
                         'sign_counts':{f'{a},{b}':sum(r[source+'_'+order]['signs']==[a,b] for r in take) for a in (-1,0,1) for b in (-1,0,1)},
                         'T_quantiles':np.quantile(values,[0,.25,.5,.75,1],method='linear').tolist() if values else None,
                         'reverse_T_unchanged':sum(r[source+'_T_unchanged'] for r in take),
                         'tuple_order_unchanged':sum(r['tuple_order_unchanged'] for r in take),'all_singleton':sum(r['all_singleton'] for r in take)}
                    for key in ('duration_loss','identity_loss','labelled_identity_loss','timing_identity_loss'):
                        row[key]=sum(r[key] for r in take)
                    descriptive.append(row)
    return {'groups':groups,'primary':primary,'descriptive':descriptive,
            'primary_passes':all(r['passes'] and r['all_omissions_pass'] for r in primary),'new_action_policy':False}


def audit(study,output):
    started=time.perf_counter();inputs=io.Inputs()
    for p in (Path(__file__),ROOT/'tests/test_action_order_audit.py',HERE/'whole_action_targets_audit.py'):inputs.track(p)
    freeze=inputs.read(study/'freeze.json');inputs.verify(freeze['sources']);inputs.verify(freeze['inputs'])
    require(freeze['schema']=='action_order_v1' and freeze['sign_epsilon']==SIGN_EPS and freeze['primary_epsilon']==PRIMARY_EPS
            and freeze['auc_ties']=='exact' and freeze['mean_replay_atol']==1e-12 and freeze['mean_replay_rtol']==0
            and freeze['new_models'] is False and freeze['new_paths'] is False,'Unchanged fixed diagnostic')
    require(freeze['versions']=={k:importlib.metadata.version(k) for k in freeze['versions']},'Frozen numerical environment')
    snapshots={io.relative(study/'source_snapshot'/name) for name in freeze['sources']}
    require(snapshots=={io.relative(p) for p in (study/'source_snapshot').rglob('*') if p.is_file()},'Exact source snapshot inventory')
    for name,sha in freeze['sources'].items():inputs.track(study/'source_snapshot'/name,sha)
    prior=ROOT/'results/whole_change/action_evidence_r2';prior_audit=ROOT/'results/whole_change/action_evidence_audit_r2'
    process=ROOT/'results/whole_change/action_evidence_audit_r2_process_binding.json'
    for p in (prior/'freeze.json',prior/'manifest.json',prior_audit/'run.json',prior_audit/'input_hashes.json',process):
        require(freeze['inputs'].get(io.relative(p))==io.digest(p),'Audited prior evidence binding')
    priorfreeze=inputs.read(prior/'freeze.json');run=inputs.read(prior_audit/'run.json');binding=inputs.read(process)
    require(run['status']==binding['status']=='passed' and run['cases']==1955 and run['models']==444
            and run['study_freeze_sha256']==io.digest(prior/'freeze.json')
            and binding['artifacts'][io.relative(prior_audit/'run.json')]==io.digest(prior_audit/'run.json'),'Completed prior independent audit')
    inputs.verify(binding['artifacts']);inputs.verify(priorfreeze['sources'])
    ledger=inputs.read(prior_audit/'input_hashes.json',run['artifacts'][io.relative(prior_audit/'input_hashes.json')])
    manifest=inputs.read(study/'manifest.json',freeze['manifest_sha256']);prior_manifest=inputs.read(prior/'manifest.json',priorfreeze['manifest_sha256'])
    require(manifest['counts']==prior_manifest['counts']==dict(records=418,groups=145,cases=1955,active_groups=111,empty_groups=34,fits=444)
            and all(manifest[k]==prior_manifest[k] for k in ('cases','groups','folds')),'Complete original all-action population')
    require(not list(study.glob('*failure.json')),'No incomplete diagnostic accepted')
    observed=inputs.read(study/'observations_complete.json');annotated=inputs.read(study/'annotation_complete.json')
    observation_files={io.relative(study/'observations'/(r['id']+'.json')) for r in manifest['records']}
    annotation_files={io.relative(study/'annotations'/n) for n in ('cases.json','summaries.json')}
    for marker,expected,folder in ((observed,observation_files,'observations'),(annotated,annotation_files,'annotations')):
        require(marker['status']=='complete' and marker['freeze_sha256']==io.digest(study/'freeze.json')
                and marker['records']==418 and marker['cases']==1955 and set(marker['artifacts'])==expected
                and expected=={io.relative(p) for p in (study/folder).rglob('*') if p.is_file()},'Exact complete stage inventory')
        inputs.verify(marker['artifacts'])
    require(observed['targets_read'] is False and annotated['observations_complete_sha256']==io.digest(study/'observations_complete.json')
            and annotated['new_action_policy'] is False and annotated['groups']==145,'Observations before fixed target attachment')
    rows=[];checks=[]
    for record,parentrecord in zip(manifest['records'],prior_manifest['records']):
        require({k:v for k,v in record.items() if k!='previous_observation'}==parentrecord,'Original record metadata')
        require(record['previous_observation']==io.relative(prior/'observations/records'/(record['id']+'.npz')),'Exact inherited n21 feature location')
        for key in ('original_runs','observation_npz','action_targets','previous_observation'):
            p=record[key];require(freeze['inputs'].get(p)==ledger.get(p)==io.digest(io.path_of(p)),'Exact audited input bytes')
        raw=inputs.read(io.path_of(record['original_runs']));array=inputs.arrays(io.path_of(record['observation_npz']))
        previous=inputs.arrays(io.path_of(record['previous_observation']))
        expected,geometry=independent_record(array['times'],array['E'],array['P'],raw['runs'],raw['abas'],record['duration'])
        saved=inputs.read(study/'observations'/(record['id']+'.json'))
        require(saved['id']==record['id'] and saved['targets_read'] is False and saved['source_geometry_preserved'] is True
                and len(saved['cases'])==len(expected)==record['case_hi']-record['case_lo'],'Complete observation rows')
        for source in ('E','P'):
            io.close(previous['run_'+source],geometry['means_original'][source],'Audited native run means',atol=1e-12)
        io.close(previous['features'],np.array([r['features_native'] for r in expected]).reshape(-1,18),'Audited n21 features',atol=1e-12)
        require(len(saved['run_checks'])==len(raw['runs']) and np.isfinite(saved['feature_max_abs_difference'])
                and 0<=saved['feature_max_abs_difference']<=1e-12,'Complete finite moment-invariance report')
        for original_run,check in zip(raw['runs'],saved['run_checks']):
            lo,hi=original_run['lo'],original_run['hi'];idx=geometry['permutation'][lo:hi]
            unchanged=(np.array_equal(geometry['widths'][lo:hi],geometry['widths'][idx])
                       and all(np.array_equal(array[k][lo:hi],array[k][idx]) for k in ('E','P')))
            require(check['run_index']==original_run['run_index'] and check['tuple_order_unchanged']==unchanged
                    and np.isfinite(check['mean_max_abs_difference']) and 0<=check['mean_max_abs_difference']<=1e-12,'Per-run tuple/moment preservation')
        target=inputs.read(io.path_of(record['action_targets']))
        require(target['id']==record['id'] and len(target['actions'])==len(expected),'Target record identity')
        for offset,(fresh,row,action) in enumerate(zip(expected,saved['cases'],target['actions'])):
            metadata=manifest['cases'][record['case_lo']+offset]
            require(all(row[k]==v for k,v in metadata.items()) and row['case_id']==action['case_id'],'Canonical action identity')
            require(row['native_endpoint_indices']==fresh['endpoint_indices'] and row['reversed_endpoint_indices']==fresh['reversed_endpoint_source_indices'],'Independent endpoint ownership')
            for source in ('E','P'):
                for order in ('native','reversed'):
                    check={k:v for k,v in fresh[source+'_'+order].items() if k!='both_positive'}
                    require(row[source+'_'+order]==check,'Exact original/reversed endpoint algebra and signs')
                for suffix in ('_T_unchanged','_endpoints_unchanged'):require(row[source+suffix]==fresh[source+suffix],'Unchanged scores retained')
            require(row['tuple_order_unchanged']==fresh['tuple_order_unchanged']
                    and row['run_event_counts']==fresh['run_event_counts'] and row['all_singleton']==fresh['all_singleton'],'Complete tuple equality and singleton opportunity')
            for key in ('run_index','a_state','b_state','event_start','event_end_exclusive','start','end'):
                require(row[key]==action[key],'Original complete-action target geometry')
            attached={**row,'target_class':action['target_class'],'duration_loss':action['duration_effect']=='loss',
                      'labelled_identity_loss':bool(action['labelled_trace']['lost']),'timing_identity_loss':bool(action['timing_trace']['lost'])}
            attached['identity_loss']=attached['labelled_identity_loss'] or attached['timing_identity_loss']
            for key in ('correct_seconds_delta','middle_A_seconds','middle_B_seconds','middle_other_supported_seconds',
                        'middle_reference_support_seconds','middle_cell_seconds','zero_middle_reference_support'):attached[key]=action[key]
            rows.append(attached)
        checks.append({'id':record['id'],'cases':len(expected),
             'E_mean_reversal_maxabs':float(np.max(np.abs(geometry['means_original']['E']-geometry['means_reversed']['E']))) if len(raw['runs']) else 0.,
             'P_mean_reversal_maxabs':float(np.max(np.abs(geometry['means_original']['P']-geometry['means_reversed']['P']))) if len(raw['runs']) else 0.})
    actual_rows=inputs.read(study/'annotations/cases.json');require(len(actual_rows)==len(rows)==1955,'Every original action retained')
    for actual,wanted in zip(actual_rows,rows):io.compare_subset(actual,wanted,'Complete fixed target attachment')
    summary=summary_from_rows(manifest,rows)
    io.compare_subset(inputs.read(study/'annotations/summaries.json'),summary,'Independent rank-AUC/descriptive summaries')
    require(annotated['primary_passes']==summary['primary_passes'],'Exact primary decision')
    require([(r['groups'],r['mixed_decisive_actions']) for r in summary['primary']]==[(8,155),(34,683)],'Known mixed-target denominator')
    costs={}
    for stage in ('prepare','observe','annotate'):
        p=study.parent/(study.name+'_'+stage+'_time.txt');inputs.track(p);inputs.track(study.parent/(study.name+'_'+stage+'.log'))
        costs[stage]=io.timer(p);require(costs[stage]['exit_status']==0,'Successful actual process')
    formal=inputs.read(io.path_of(freeze['test_record']))
    require(formal['status']=='passed' and formal['sources']==freeze['sources'] and formal['sources_unchanged'] is True,'Source-bound formal tests')
    own=inputs.read(HERE/'action_order_audit_pre_execution_tests.json')
    require(own['status']=='passed' and own['sources'][io.relative(Path(__file__))]==io.digest(Path(__file__))
            and own['sources']['tests/test_action_order_audit.py']==io.digest(ROOT/'tests/test_action_order_audit.py'),'Source-bound independent tests')
    io.save(output/'record_checks.json',checks);io.save(output/'recomputed_summary.json',summary);io.save(output/'input_hashes.json',inputs.hashes)
    result={'status':'passed','source_sha256':io.digest(Path(__file__)),'study_freeze_sha256':io.digest(study/'freeze.json'),
       'records':418,'groups':145,'cases':1955,'verified_files':len(inputs.hashes),'primary_passes':summary['primary_passes'],
       'n21_learned_or_R1_partial_score_payloads_decoded':False,'new_model_or_feature_extraction':False,'new_action_path':False,
       'independent_AUC':'Exact-midrank U statistic; producer pair-count implementation is not called.',
       'moment_tolerance_only':1e-12,'stage_processes':costs,'new_stage_GNU_seconds':sum(c['elapsed_seconds'] for c in costs.values()),
       'formal_producer_tests':formal,'formal_audit_tests':own,
       'phase_seconds_nested':{'prepare':freeze['internal_seconds_before_marker'],'observe':observed['internal_seconds_before_marker'],'annotate':annotated['internal_seconds_before_marker']},
       'artifact_payload_bytes':{name:sum(io.path_of(p).stat().st_size for p in marker['artifacts']) for name,marker in [('observations',observed),('annotations',annotated)]},
       'scope':'This cached diagnostic only; inherited extraction, full n21 numerical audits, and current audit post-exit cost are separate.',
       'wall_seconds_before_final_write':time.perf_counter()-started}
    result['artifacts']={io.relative(p):io.digest(p) for p in output.iterdir() if p.is_file()};io.save(output/'run.json',result)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--study',type=Path,default=ROOT/'results/whole_change/action_order')
    parser.add_argument('--output',type=Path,default=ROOT/'results/whole_change/action_order_audit')
    args=parser.parse_args();started=time.perf_counter();args.output.mkdir(parents=True,exist_ok=False)
    try:
        result=audit(args.study.resolve(),args.output.resolve());print(json.dumps({k:result[k] for k in ('status','cases','verified_files','primary_passes')}),flush=True)
    except Exception as error:
        io.save(args.output/'run.json',dict(status='failed',error=str(error),traceback=traceback.format_exc(),source_sha256=io.digest(Path(__file__)),wall_seconds=time.perf_counter()-started))
        raise
