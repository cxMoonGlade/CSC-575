"""Independent cache joins and hierarchical candidate-reliability checks."""
from __future__ import annotations

import argparse
import importlib.util
import importlib.metadata
import json
from pathlib import Path
import time
import traceback
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
spec=importlib.util.spec_from_file_location('edge_reliability_audit_io',HERE/'whole_action_targets_audit.py')
io=importlib.util.module_from_spec(spec);spec.loader.exec_module(io)
require=io.require
TOP_EPS=1e-12
PRIMARY_EPS=1e-9


def reconstructed_pair_summary(left,right):
    left,right=np.asarray(left,float),np.asarray(right,float)
    require(left.shape==right.shape==(24,) and np.isfinite(left).all() and np.isfinite(right).all(),'Finite original identity vectors')
    values=np.add.outer(left,right)
    top=values>=float(values.max())-TOP_EPS
    pairs=np.argwhere(top)
    singleton=pairs[0].tolist() if len(pairs)==1 else None
    stay=float(np.max(np.diag(values)));change=float(np.max(values[~np.eye(24,dtype=bool)]))
    return {'matrix':values,'mask':top,'pair':singleton,'unique_change':singleton is not None and singleton[0]!=singleton[1],
            'summary':{'maximum':float(values.max()),'maximum_change':change,'maximum_stay':stay,'change_minus_stay':change-stay,
                'preference':'strict_change' if change>stay+TOP_EPS else 'strict_stay' if stay>change+TOP_EPS else 'tie',
                'top_size':len(pairs),'top_change_count':int(sum(a!=b for a,b in pairs)),
                'top_stay_count':int(sum(a==b for a,b in pairs))}}


def reconstructed_ranks(distances):
    """Use binary-search counts; ranks include every finite original file edge."""
    values=np.array([np.nan if v is None else v for v in distances],float)
    finite=np.isfinite(values);sorted_values=np.sort(values[finite]);n=len(sorted_values)
    result=[None]*len(values)
    if n:
        left=np.searchsorted(sorted_values,values[finite],side='left');right=np.searchsorted(sorted_values,values[finite],side='right')
        for index,value in zip(np.flatnonzero(finite),(left+right)/(2*n)):result[int(index)]=float(value)
    return result


def pair_count_auc(scores,labels):
    """Correct=1; direct pair comparisons, unlike producer rank-sum AUC."""
    values=np.asarray(scores,float);labels=np.asarray(labels,int)
    require(values.shape==labels.shape and np.isfinite(values).all() and np.all(np.isin(labels,[0,1])),'Same finite targeted AUC edges')
    positive=values[labels==1];negative=values[labels==0]
    if not len(positive) or not len(negative):return None
    credit=sum(float(np.count_nonzero(p>negative))+.5*float(np.count_nonzero(p==negative)) for p in positive)
    return credit/(len(positive)*len(negative))


def hierarchical_means(records,group_names):
    """A recording gets one vote within its group; valid groups get one vote."""
    groups=[]
    for group in group_names:
        selected=[r for r in records if r['group']==group and r['P_auc'] is not None]
        p=float(np.mean([r['P_auc'] for r in selected])) if selected else None
        n=float(np.mean([r['N_auc'] for r in selected])) if selected else None
        groups.append({'group':group,'defined_records':len(selected),'P_auc':p,'N_auc':n,'difference':None if p is None else float(np.mean([r['P_auc']-r['N_auc'] for r in selected]))})
    primary=[]
    for dataset in ('klangio','idmt'):
        selected=[r for r in groups if r['group'].startswith(dataset+':') and r['P_auc'] is not None]
        def means(rows):
            p=float(np.mean([r['P_auc'] for r in rows])) if rows else None
            n=float(np.mean([r['N_auc'] for r in rows])) if rows else None
            delta=None if p is None else float(np.mean([r['difference'] for r in rows]))
            return {'groups':len(rows),'P_auc':p,'N_auc':n,'difference':delta,
                    'passes':p is not None and p>.5+PRIMARY_EPS and delta>PRIMARY_EPS}
        omissions=[{'omitted_group':r['group'],**means([s for s in selected if s['group']!=r['group']])} for r in selected]
        primary.append({'dataset':dataset,**means(selected),'omissions':omissions,
                        'all_omissions_pass':len(selected)>1 and all(r['passes'] for r in omissions)})
    return groups,primary


def inherited_target(edge,time,attachment):
    """Validate a saved assignment; do not run the one-to-one matcher again."""
    category=attachment['edge_categories'][edge]
    if category=='matched_reference_change':
        changes=[c for c in attachment['reference_changes'] if c['matched_event_edge_index']==edge]
        require(len(changes)==1 and changes[0]['matched_event_time']==time,'Saved all-event reference ownership')
        change=changes[0]
        require(attachment['edge_reference_times'][edge]==change['reference_id'][0],'Saved reference identity time')
        return [io.LABELS.index(c) for c in change['reference_id'][1:]],change
    if category=='stable_interior':
        labels=[c for start,end,c in attachment['normalized_reference'] if end-start>.2 and start+.1+1e-9<time<end-.1-1e-9]
        require(len(labels)==1,'Inherited stable interior has one chord')
        value=io.LABELS.index(labels[0]);return [value,value],None
    require(category in ('unmatched_nonstable','outside_reference'),'Retained unknown-target category')
    return None,None


def quantiles(values):
    selected=[v for v in values if v is not None]
    return {'total':len(values),'finite':len(selected),'missing':len(values)-len(selected),
            'quartiles':np.quantile(selected,[.25,.5,.75],method='linear').tolist() if selected else None}


def support_description(rows,view):
    values=[r['P_'+view] for r in rows];reasons={}
    for value in values:
        if value['reason'] is not None:reasons[value['reason']]=reasons.get(value['reason'],0)+1
    return {'missing_reasons':reasons,
            'left_support_fraction':quantiles([r['left_coverage']['retained_fraction'] for r in values]),
            'right_support_fraction':quantiles([r['right_coverage']['retained_fraction'] for r in values])}


def group_descriptions(rows):
    inventory=[]
    for kind in ('run_boundary','internal'):
        for category in ('matched_reference_change','stable_interior','unmatched_nonstable','outside_reference'):
            categories={}
            for four in ('N_only','S_only','both','neither','target_unknown'):
                take=[r for r in rows if r['original_edge_type']==kind and r['reference_category']==category and r['fourway']==four]
                categories[four]={'edges':len(take),'P_full_rank':quantiles([r['P_full']['rank'] for r in take])}
            inventory.append({'edge_type':kind,'reference_category':category,'fourway':categories})
    secondary=[];positive=[]
    for correct in (True,False,None):
        take=[r for r in rows if r['in_B'] and r['S_correct'] is correct]
        secondary.append({'correct':correct,'edges':len(take),'P_full_rank':quantiles([r['P_full']['rank'] for r in take])})
    for four in ('N_only','both'):
        take=[r for r in rows if r['in_A'] and r['fourway']==four]
        positive.append({'fourway':four,'edges':len(take),'P_full_rank':quantiles([r['P_full']['rank'] for r in take])})
    return {'fourway_by_edge_category':inventory,'secondary_B':secondary,'positive_A_decomposition':positive}


def summary_from_rows(manifest,rows):
    records=[]
    by_id={r['id']:[] for r in manifest['records']}
    for row in rows:by_id[row['id']].append(row)
    for rec in manifest['records']:
        candidates=[r for r in by_id[rec['id']] if r['in_A']]
        paired=[r for r in candidates if r['primary_usable']];y=[int(r['N_correct']) for r in paired]
        p=pair_count_auc([r['P_full']['rank'] for r in paired],y)
        n=pair_count_auc([r['N_change_minus_stay'] for r in paired],y)
        records.append({'id':rec['id'],'dataset':rec['dataset'],'group':rec['fit_group'],'candidate_edges':len(candidates),
            'paired_edges':len(paired),'positive':sum(y),'negative':len(y)-sum(y),
            'target_unknown':sum(r['target_pair'] is None for r in candidates),
            'missing_rank':sum(r['target_pair'] is not None and r['P_full']['rank'] is None for r in candidates),
            'P_AUC':p,'N_AUC':n,'P_minus_N':None if p is None else p-n,
            'null_reason':None if p is not None else 'no_paired_edges' if not paired else 'single_target_class'})
    standardized=[{'group':r['group'],'P_auc':r['P_AUC'],'N_auc':r['N_AUC']} for r in records]
    gs,ps=hierarchical_means(standardized,manifest['groups']);groups=[];primary=[]
    for g in gs:
        groups.append({'group':g['group'],'dataset':g['group'].split(':')[0],
            'records':sum(r['group']==g['group'] for r in records),'defined_records':g['defined_records'],
            'P_AUC':g['P_auc'],'N_AUC':g['N_auc'],'P_minus_N':g['difference'],
            **group_descriptions([r for r in rows if r['fit_group']==g['group']])})
    for p in ps:
        primary.append({'dataset':p['dataset'],'valid_groups':p['groups'],'P_AUC':p['P_auc'],'P_minus_N':p['difference'],
            'passes':p['passes'],'all_omissions_pass':p['all_omissions_pass'],
            'single_group_omissions':[{'omitted_group':r['omitted_group'],'valid_groups':r['groups'],'P_AUC':r['P_auc'],
                'P_minus_N':r['difference'],'passes':r['passes']} for r in p['omissions']]})
    descriptive=[];secondary=[];support=[];positive=[]
    for dataset in ('klangio','idmt'):
        pool=[r for r in rows if r['dataset']==dataset]
        for four in ('N_only','both'):
            take=[r for r in pool if r['in_A'] and r['fourway']==four]
            positive.append({'dataset':dataset,'fourway':four,'edges':len(take),
                'P_full_rank':quantiles([r['P_full']['rank'] for r in take]),
                'N_change_minus_stay':quantiles([r['N_change_minus_stay'] for r in take])})
        for kind in ('run_boundary','internal'):
            for category in ('matched_reference_change','stable_interior','unmatched_nonstable','outside_reference'):
                for four in ('N_only','S_only','both','neither','target_unknown'):
                    selected=[r for r in pool if r['original_edge_type']==kind and r['reference_category']==category and r['fourway']==four]
                    descriptive.append({'dataset':dataset,'edge_type':kind,'reference_category':category,'fourway':four,'edges':len(selected),
                        'P_full_rank':quantiles([r['P_full']['rank'] for r in selected]),'P_internal_rank':quantiles([r['P_internal']['rank'] for r in selected]),
                        'primary_positive':sum(r['in_A'] and r['N_correct'] is True for r in selected),'secondary_B':sum(r['in_B'] for r in selected)})
        for correct in (True,False,None):
            selected=[r for r in pool if r['in_B'] and r['S_correct'] is correct]
            secondary.append({'dataset':dataset,'correct':correct,'edges':len(selected),'P_full_rank':quantiles([r['P_full']['rank'] for r in selected]),
                              'P_internal_rank':quantiles([r['P_internal']['rank'] for r in selected]),
                              'support':{view:support_description(selected,view) for view in ('full','internal')}})
        for view in ('full','internal'):
            selected=[r['P_'+view] for r in pool];reasons={}
            for r in selected:
                if r['reason'] is not None:reasons[r['reason']]=reasons.get(r['reason'],0)+1
            support.append({'dataset':dataset,'view':view,'edges':len(selected),'rank':quantiles([r['rank'] for r in selected]),
                'missing_reasons':reasons,'left_support_fraction':quantiles([r['left_coverage']['retained_fraction'] for r in selected]),
                'right_support_fraction':quantiles([r['right_coverage']['retained_fraction'] for r in selected])})
    return {'record_auc':records,'group_auc':groups,'primary':primary,'descriptive':descriptive,'secondary_B':secondary,'support':support,'positive_A_decomposition':positive,
            'primary_passes':all(r['passes'] and r['all_omissions_pass'] for r in primary),'new_policy':False}


def ranking(matrix,pair):
    if pair is None:return {'target_score':None,'best_rank':None,'worst_rank':None,'target_in_top':None,'unique_correct':None}
    score=float(matrix[tuple(pair)]);top=matrix>=matrix.max()-TOP_EPS
    return {'target_score':score,'best_rank':1+int(np.count_nonzero(matrix>score+TOP_EPS)),
            'worst_rank':int(np.count_nonzero(matrix>=score-TOP_EPS)),
            'target_in_top':bool(top[tuple(pair)]),'unique_correct':bool(top[tuple(pair)] and top.sum()==1)}


def verify_record(record,acoustic,pair_observation,arrays,observed,n12,n11,annotated):
    times=np.asarray(arrays['times']);path=np.asarray(arrays['path']);edges=max(0,len(times)-1)
    require(len(times)==record['event_count'] and np.array_equal(path,np.argmax(arrays['neural'],axis=1)),'Original source event geometry')
    require(acoustic['own_grid'] is True and acoustic['grid_id']==acoustic['measured_audio_id']==record['id']
            and acoustic['duration']==record['duration'] and np.array_equal(acoustic['times'],times)
            and np.array_equal(acoustic['edge_times'],times[1:]) and np.array_equal(acoustic['path'],path),'Identical own-grid clocks')
    require(all(doc['id']==record['id'] for doc in (pair_observation,observed,n12,n11,annotated))
            and observed['events']==len(times) and observed['targets_read'] is False
            and pair_observation['reference_contents_read'] is False and pair_observation['score_order']==['N','S','R','Q']
            and all(len(doc['edges'])==edges for doc in (pair_observation,observed,n12,annotated)), 'Complete record/edge ownership')
    require(arrays['top_masks'].shape==(4,edges,24,24),'Complete original pair top sets')
    attachment=n11['reference_attachment']
    require(annotated['reference_attachment']==attachment and annotated['zero_reference_support']==n12['zero_reference_support']==attachment['zero_reference_support'],
            'Full reference attachment and unmatched identities retained')
    for view in ('full','internal'):
        signal=acoustic['signals']['projected_'+view];ranks=reconstructed_ranks(signal['distance'])
        require(len(signal['rank'])==len(signal['reason'])==len(ranks)==edges and len(acoustic['coverage']['projected_'+view])==len(times),'Complete full/internal support')
        require(ranks==signal['rank'],'Independent within-record finite distance midranks')
    result=[]
    for i in range(edges):
        time_i=float(times[i+1]);joint=path[i:i+2].tolist();kind='internal' if joint[0]==joint[1] else 'run_boundary'
        raw=pair_observation['edges'][i];obs=observed['edges'][i];target=n12['edges'][i];saved=annotated['edges'][i]
        for doc in (raw,obs,target,saved):
            require(doc['edge_index']==i and doc['time']==time_i and doc['joint_pair']==joint and doc['original_edge_type']==kind,'Exact ID/time/edge ownership')
        expected={'edge_index':i,'time':time_i,'joint_pair':joint,'original_edge_type':kind}
        matrices={}
        for index,(name,key) in enumerate((('N','neural'),('S','projection'))):
            computed=reconstructed_pair_summary(arrays[key][i],arrays[key][i+1]);matrices[name]=computed['matrix']
            require(np.array_equal(computed['mask'],arrays['top_masks'][index,i]),'Recomputed inherited pair top set')
            summary={**computed['summary'],'joint_pair_ranking':ranking(computed['matrix'],joint)}
            require(summary==raw['scores'][name] and obs[name+'_summary']==summary,'Exact N/S source summaries')
            expected.update({name+'_summary':summary,name+'_unique_change':computed['unique_change'],name+'_pair':computed['pair']})
        expected.update(in_A=kind=='run_boundary' and expected['N_unique_change'],
                        in_B=kind=='internal' and expected['S_unique_change'],N_change_minus_stay=expected['N_summary']['change_minus_stay'])
        require(expected['N_pair'] is None or expected['N_pair']==joint,'N singleton nomination equals original E labels')
        for view in ('full','internal'):
            signal=acoustic['signals']['projected_'+view];cover=acoustic['coverage']['projected_'+view]
            expected['P_'+view]={**{k:signal[k][i] for k in ('distance','rank','reason')},'left_coverage':cover[i],'right_coverage':cover[i+1]}
        require(obs==expected,'Exact target-free observation reconstructed from original caches')
        candidate,change=inherited_target(i,time_i,attachment)
        require(target['reference_category']==attachment['edge_categories'][i] and target['target_pair']==candidate,
                'n11/n12 target category and ordered identity refer to the same edge')
        require(target['reference_id']==(change['reference_id'] if change else None),'Inherited reference identity')
        for key in ('original_labelled_identity_matched','original_timing_identity_matched'):
            require(target[key]==(change[key] if change else None),'Original path ID flag distinct from local candidate correctness')
        expected={**target,**expected,**{k:record[k] for k in ('id','dataset','population','source_group','fit_group')}}
        for name in ('N','S'):
            independent=ranking(matrices[name],candidate)
            io.compare_subset(target['scores'][name],independent,'Inherited reference pair rank/correctness')
            expected[name+'_correct']=independent['unique_correct']
        n,s=expected['N_correct'],expected['S_correct']
        expected['fourway']='target_unknown' if candidate is None else 'both' if n and s else 'N_only' if n else 'S_only' if s else 'neither'
        expected['primary_usable']=expected['in_A'] and candidate is not None and expected['P_full']['rank'] is not None
        require(saved==expected,'All annotated fields/candidate source decomposition preserved')
        result.append(expected)
    return result,{'id':record['id'],'events':len(times),'edges':edges,'zero_reference_support':attachment['zero_reference_support'],
                   'reference_changes':len(attachment['reference_changes']),'unmatched_reference_changes':len(attachment['unmatched_reference_changes'])}


def require_bound(inputs,freeze,path,expected=None):
    name=io.relative(path);require(name in freeze['inputs'],'Required prior bytes absent from new freeze: '+name)
    if expected is not None:require(freeze['inputs'][name]==expected,'Prior generation binding: '+name)
    return inputs.read(path,freeze['inputs'][name])


def verify_stage(inputs,study,marker,expected,folder,freeze_sha,counts):
    require(marker['status']=='complete' and marker['freeze_sha256']==freeze_sha and marker['counts']==counts,
            'Complete stage and same frozen generation')
    require(set(marker['artifacts'])==expected=={io.relative(p) for p in (study/folder).rglob('*') if p.is_file()},'Exact stage inventory')
    inputs.verify(marker['artifacts'])
    require(marker['artifact_payload_bytes']==sum(io.path_of(p).stat().st_size for p in expected),'Actual stage payload bytes')


def audit(study,output):
    started=time.perf_counter();inputs=io.Inputs();base=ROOT/'results/whole_change'
    for p in (Path(__file__),ROOT/'tests/test_edge_reliability_audit.py',HERE/'whole_action_targets_audit.py'):inputs.track(p)
    own=inputs.read(HERE/'edge_reliability_audit_pre_execution_tests.json')
    require(own['status']=='passed' and own['errors']==own['failures']==0 and own['sources_unchanged'] is True,'Passed independent tests')
    inputs.verify(own['sources'])
    require(own['sources'].get(io.relative(Path(__file__)))==io.digest(Path(__file__))
            and own['sources'].get('tests/test_edge_reliability_audit.py')==io.digest(ROOT/'tests/test_edge_reliability_audit.py'),'Independent test/source binding')
    freeze=inputs.read(study/'freeze.json');freeze_sha=io.digest(study/'freeze.json')
    require(freeze['schema']=='edge_reliability_v1' and freeze['primary_epsilon']==PRIMARY_EPS
            and freeze['top_epsilon']==TOP_EPS and freeze['auc_ties']=='exact','Fixed numerical definitions')
    require(freeze['versions']=={k:importlib.metadata.version(k) for k in freeze['versions']},'Original numerical environment')
    inputs.verify(freeze['sources']);inputs.verify(freeze['inputs'])
    snapshots={io.relative(study/'source_snapshot'/p) for p in freeze['sources']}
    require(snapshots=={io.relative(p) for p in (study/'source_snapshot').rglob('*') if p.is_file()},'Complete source snapshot')
    for p,sha in freeze['sources'].items():inputs.track(study/'source_snapshot'/p,sha)
    formal=inputs.read(io.path_of(freeze['test_record']))
    require(formal['status']=='passed' and formal['sources']==freeze['sources'] and formal['sources_unchanged'] is True
            and formal['errors']==formal['failures']==0,'Source-bound producer tests')
    manifest=inputs.read(study/'manifest.json',freeze['manifest_sha256'])
    counts=dict(records=418,groups=145,events=38567,edges=38149,zero_reference_records=26)
    require(manifest['counts']==counts and len(manifest['records'])==418 and len(manifest['groups'])==145,'Entire natural inventory')
    require(not list(study.glob('*failure.json')),'No failed diagnostic accepted')
    upstream={};ledgers={};artifacts={}
    for name in ('anchor_temporal','identity_pair','grouped_identity'):
        prior=base/name;run=require_bound(inputs,freeze,base/(name+'_audit')/'run.json')
        require(run['status']=='passed','Inherited independent audit PASS')
        ledger=require_bound(inputs,freeze,base/(name+'_audit')/'inputs.json');ledgers[name]=ledger
        frozen=require_bound(inputs,freeze,prior/'freeze.json',run['freeze_sha256'])
        inputs.verify(frozen['sources'])
        expected=frozen['manifest_sha256'] if name=='anchor_temporal' else frozen['inputs'][io.relative(prior/'manifest.json')]
        require(ledger[io.relative(prior/'manifest.json')]==expected,'Audited manifest generation')
        upstream[name]=require_bound(inputs,freeze,prior/'manifest.json',expected)
        if name=='grouped_identity':continue
        obs=require_bound(inputs,freeze,prior/'observation_complete.json',ledger[io.relative(prior/'observation_complete.json')])
        ann=require_bound(inputs,freeze,prior/'annotation_complete.json',ledger[io.relative(prior/'annotation_complete.json')])
        require(obs['status']==ann['status']=='complete' and obs['freeze_sha256']==ann['freeze_sha256']==run['freeze_sha256'],'Inherited completed generation')
        if name=='anchor_temporal':
            require(obs['acoustic_manifest_sha256']==ann['acoustic_manifest_sha256'],'Inherited acoustic/target attachment same generation')
            acoust=require_bound(inputs,freeze,prior/'acoustic_manifest.json',obs['acoustic_manifest_sha256'])
            artifacts[name]={**acoust['artifacts'],**ann['artifacts']}
        else:
            require(ann['observation_complete_sha256']==io.digest(prior/'observation_complete.json'),'Inherited observation/target attachment same generation')
            artifacts[name]={**obs['artifacts'],**ann['artifacts']}
    process=require_bound(inputs,freeze,base/'action_evidence_audit_r2_process_binding.json')
    require(process['status']=='passed','Completed source-scope audit process')
    prior_run=require_bound(inputs,freeze,base/'action_evidence_audit_r2/run.json',process['artifacts']['results/whole_change/action_evidence_audit_r2/run.json'])
    scope_ledger=require_bound(inputs,freeze,base/'action_evidence_audit_r2/input_hashes.json',process['artifacts']['results/whole_change/action_evidence_audit_r2/input_hashes.json'])
    priorfreeze=require_bound(inputs,freeze,base/'action_evidence_r2/freeze.json',prior_run['study_freeze_sha256'])
    scope=require_bound(inputs,freeze,base/'action_evidence_r2/manifest.json',priorfreeze['manifest_sha256'])
    require(prior_run['status']=='passed' and scope_ledger['results/whole_change/action_evidence_r2/manifest.json']==priorfreeze['manifest_sha256'],'Inherited natural-scope binding')
    real={r['id']:r for r in upstream['grouped_identity']['records'] if r['role']=='real_oof'}
    n11records={r['id']:r for r in upstream['anchor_temporal']['records']};n12records={r['id']:r for r in upstream['identity_pair']['records']}
    require(len(real)==418 and set(real)=={r['id'] for r in scope['records']}=={r['id'] for r in manifest['records']},'All real records retained exactly once')
    require(manifest['groups']==sorted({r['dataset']+':'+r['source_group'] for r in real.values()}),'All source groups retained')
    obs=inputs.read(study/'observations_complete.json');ann=inputs.read(study/'annotation_complete.json')
    obsfiles={io.relative(study/'observations'/(r['id']+'.json')) for r in manifest['records']}
    annfiles={io.relative(study/'annotations/records'/(r['id']+'.json')) for r in manifest['records']}|{io.relative(study/'annotations/summaries.json')}
    verify_stage(inputs,study,obs,obsfiles,'observations',freeze_sha,counts)
    verify_stage(inputs,study,ann,annfiles,'annotations',freeze_sha,counts)
    require(obs['targets_read'] is False and ann['observations_complete_sha256']==io.digest(study/'observations_complete.json') and ann['new_policy'] is False,'Observation barrier and diagnostic-only output')
    rows=[];checks=[]
    for r in manifest['records']:
        ident=r['id'];origin=real[ident]
        require(all(origin[k]==n11records[ident][k]==n12records[ident][k] for k in ('duration','event_count','evidence','evidence_sha256','audio_sha256','dataset','population','source_group')),'All old source geometry matches')
        require(all(r[k]==origin[k] for k in ('id','dataset','population','source_group','duration','event_count','audio_sha256','evidence_sha256')) and r['fit_group']==r['dataset']+':'+r['source_group'],'Same natural record metadata')
        definitions={'n11_acoustic':('anchor_temporal',f'acoustic/{ident}/on_{ident}.json'),'n11_annotation':('anchor_temporal',f'annotations/records/{ident}.json'),
            'n12_observation':('identity_pair',f'observations/{ident}/edges.json'),'n12_archive':('identity_pair',f'observations/{ident}/evidence.npz'),'n12_annotation':('identity_pair',f'annotations/records/{ident}.json')}
        for key,(name,suffix) in definitions.items():
            require(r[key]==io.relative(base/name/suffix) and freeze['inputs'][r[key]]==ledgers[name][r[key]]==artifacts[name][r[key]],'Exact old producer/audit cache binding')
        fresh,check=verify_record(r,inputs.read(io.path_of(r['n11_acoustic'])),inputs.read(io.path_of(r['n12_observation'])),inputs.arrays(io.path_of(r['n12_archive'])),
            inputs.read(study/'observations'/(ident+'.json')),inputs.read(io.path_of(r['n12_annotation'])),inputs.read(io.path_of(r['n11_annotation'])),inputs.read(study/'annotations/records'/(ident+'.json')))
        rows.extend(fresh);checks.append(check)
    require(len(rows)==38149 and sum(c['events'] for c in checks)==38567 and sum(c['zero_reference_support'] for c in checks)==26,'All edges including unsupported records')
    summary=summary_from_rows(manifest,rows);saved=inputs.read(study/'annotations/summaries.json')
    # AUC comparisons count exact ties and reproduce the same arithmetic hierarchy.
    require(saved==summary and ann['primary_passes']==summary['primary_passes'],'Exact independent summaries and fixed decision')
    costs={}
    for stage in ('prepare','observe','annotate'):
        p=study.parent/(study.name+'_'+stage+'_time.txt');inputs.track(p);inputs.track(study.parent/(study.name+'_'+stage+'.log'))
        costs[stage]=io.timer(p);require(costs[stage]['exit_status']==0,'Actual completed stage process')
    io.save(output/'record_checks.json',checks);io.save(output/'recomputed_summary.json',summary);io.save(output/'input_hashes.json',inputs.hashes)
    result={'status':'passed','source_sha256':io.digest(Path(__file__)),'study_freeze_sha256':freeze_sha,'records':418,'groups':145,'events':38567,'edges':38149,'verified_files':len(inputs.hashes),
        'primary_passes':summary['primary_passes'],'prior_partial_scores_decoded':False,'new_acoustics_models_paths_or_matching':False,
        'scope':'Independent old N/S top scores, full-file finite P ranks, saved reference ownership, all new joins and hierarchical AUC; no old neural/optimization audit repeated.',
        'numeric_comparison':'Exact recomputed observation/annotation/summary equality; inherited top-set epsilon 1e-12; exact AUC ties; primary epsilon 1e-9.',
        'stage_processes':costs,'new_stage_GNU_seconds':sum(c['elapsed_seconds'] for c in costs.values()),'formal_producer_tests':formal,'formal_audit_tests':own,
        'phase_seconds_nested':{'prepare':freeze['internal_seconds_before_marker'],'observe':obs['internal_seconds_before_marker'],'annotate':ann['internal_seconds_before_marker']},
        'artifact_payload_bytes':{'prepare':(study/'manifest.json').stat().st_size+sum(io.path_of(p).stat().st_size for p in snapshots),'observations':obs['artifact_payload_bytes'],'annotations':ann['artifact_payload_bytes']},
        'wall_seconds_before_final_write':time.perf_counter()-started}
    result['artifacts']={io.relative(p):io.digest(p) for p in output.iterdir() if p.is_file()};io.save(output/'run.json',result)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--study',type=Path,default=ROOT/'results/whole_change/edge_reliability');parser.add_argument('--output',type=Path,default=ROOT/'results/whole_change/edge_reliability_audit')
    args=parser.parse_args();started=time.perf_counter();args.output.mkdir(parents=True,exist_ok=False)
    try:
        result=audit(args.study.resolve(),args.output.resolve());print(json.dumps({k:result[k] for k in ('status','records','edges','verified_files','primary_passes')}),flush=True)
    except Exception as error:
        io.save(args.output/'run.json',dict(status='failed',error=str(error),traceback=traceback.format_exc(),source_sha256=io.digest(Path(__file__)),wall_seconds=time.perf_counter()-started))
        raise
