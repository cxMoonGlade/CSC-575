"""Independent conditional-stage reconstruction; no optimization or effect metrics."""
from __future__ import annotations
import argparse
import importlib.metadata
from pathlib import Path
import time
import traceback
import numpy as np
from numba import njit
from edge_reliability import Inputs, digest, path_of, read, relative, require, save

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
BASE=ROOT/'results/whole_change'
METHODS=('E_sequence','E_P_sequence')
OPTIONS=dict(ftol=1e-12,gtol=1e-8,maxiter=1000)
NLL_ATOL=1e-8
MOMENT_ATOL=1e-9


def close(actual, expected, name, atol=MOMENT_ATOL):
    a,b=np.asarray(actual,float),np.asarray(expected,float)
    require(a.shape==b.shape and np.isfinite(a).all() and np.isfinite(b).all()
            and np.allclose(a,b,rtol=0,atol=atol),name)
    return float(np.max(np.abs(a-b))) if a.size else 0.


@njit(cache=False)
def dense_partition(E,x,theta):
    """O(n K²), O(K) messages; explicit transitions and conditional moments."""
    n,k=E.shape
    if n==0:return 0.,np.zeros(3)
    message=theta[0]*E[0].copy()
    moment=np.zeros((k,3))
    moment[:,0]=E[0]
    offset=np.max(message);message-=offset
    for i in range(1,n):
        following=np.empty(k);updated=np.zeros((k,3))
        for b in range(k):
            values=np.empty(k)
            for a in range(k):values[a]=message[a]+(theta[1]+theta[2]*x[i-1] if a!=b else 0.)
            maximum=np.max(values);weights=np.exp(values-maximum);total=np.sum(weights)
            following[b]=maximum+np.log(total)+theta[0]*E[i,b]
            for a in range(k):
                w=weights[a]/total
                updated[b,0]+=w*moment[a,0]
                updated[b,1]+=w*(moment[a,1]+(1. if a!=b else 0.))
                updated[b,2]+=w*(moment[a,2]+(x[i-1] if a!=b else 0.))
            updated[b,0]+=E[i,b]
        normalizer=np.max(following);offset+=normalizer
        message=following-normalizer;moment=updated
    w=np.exp(message);total=np.sum(w);gradient=np.zeros(3)
    for a in range(k):gradient+=w[a]/total*moment[a]
    return offset+np.log(total),gradient


def target_moment(E,x,q):
    require(q.shape==E.shape and np.isfinite(q).all() and np.all(q>=0)
            and np.allclose(q.sum(axis=1),1,rtol=0,atol=1e-12),'Positive-block probability rows')
    result=np.array([np.einsum('ij,ij->',q,E),0.,0.])
    for i in range(len(x)):
        change=1.-sum(float(a*b) for a,b in zip(q[i],q[i+1]))
        result[1]+=change;result[2]+=x[i]*change
    return result


def target_arrays(seconds):
    require(seconds.ndim==2 and np.isfinite(seconds).all() and np.all(seconds>=0),'Nonnegative reference coverage')
    support=seconds.sum(axis=1);q=np.zeros_like(seconds);positive=support>0
    q[positive]=seconds[positive]/support[positive,None]
    spans=[];lo=None
    for i,value in enumerate(np.r_[positive,False]):
        if value and lo is None:lo=i
        elif not value and lo is not None:spans.append((lo,i));lo=None
    return q,np.asarray(spans,int).reshape(-1,2),support


def center(items, counts):
    numerator=denominator=0.;finite=missing=0
    for item in items:
        for lo,hi in item['blocks']:
            values=item['rank'][lo:hi-1];valid=np.isfinite(values)
            numerator+=float(values[valid].sum())/counts[item['group']]
            denominator+=int(valid.sum())/counts[item['group']]
            finite+=int(valid.sum());missing+=int((~valid).sum())
    mean=numerator/denominator if denominator else .5
    residual=0.
    for item in items:
        for lo,hi in item['blocks']:
            values=item['rank'][lo:hi-1];residual+=float((values[np.isfinite(values)]-mean).sum())/counts[item['group']]
    return dict(mean=mean,weighted_finite_edges=denominator,finite_edges=finite,missing_edges=missing,
                no_finite_edges=denominator==0,weighted_centered_sum=residual)


def record_loss(item,theta,mean):
    value=0.;gradient=np.zeros(3)
    for lo,hi in item['blocks']:
        E=item['neural'][lo:hi];r=item['rank'][lo:hi-1]
        x=np.where(np.isfinite(r),r-mean,0.)
        z,g=dense_partition(E,x,theta);target=target_moment(E,x,item['q'][lo:hi])
        value+=z-theta@target;gradient+=g-target
    return value,gradient


def objective(items,counts,theta,mean):
    value=.5*float(theta@theta);gradient=theta.copy()
    for item in items:
        if counts[item['group']]:
            v,g=record_loss(item,theta,mean);value+=v/counts[item['group']];gradient+=g/counts[item['group']]
    return value,gradient


def residual(theta,gradient,size):
    step=theta[:size]-gradient[:size];step[0]=max(0.,step[0])
    if size==3:step[2]=max(0.,step[2])
    return float(np.max(np.abs(theta[:size]-step)))


def map_path(E,x,theta):
    """Explicit predecessor search; first exact maximum wins, including final state."""
    if not len(E):return np.empty(0,int)
    n,k=E.shape;score=theta[0]*E[0];back=np.zeros((n,k),int)
    for i in range(1,n):
        out=np.empty(k)
        for b in range(k):
            values=score+np.where(np.arange(k)!=b,theta[1]+theta[2]*x[i-1],0.)
            a=int(np.argmax(values));back[i,b]=a;out[b]=values[a]+theta[0]*E[i,b]
        score=out-np.max(out)
    path=np.empty(n,int);path[-1]=np.argmax(score)
    for i in range(n-1,0,-1):path[i-1]=back[i,path[i]]
    return path


def compare_tree(actual,expected,name='summary'):
    if isinstance(expected,dict):
        require(isinstance(actual,dict) and set(actual)==set(expected),name+' keys')
        for k in expected:compare_tree(actual[k],expected[k],name+'.'+k)
    elif isinstance(expected,list):
        require(isinstance(actual,list) and len(actual)==len(expected),name+' list')
        for i,(a,b) in enumerate(zip(actual,expected)):compare_tree(a,b,name+f'[{i}]')
    elif isinstance(expected,float):close(actual,expected,name,NLL_ATOL)
    else:require(actual==expected,name+' exact')


def summarize(rows,groups):
    totals={}
    for row in rows:
        key=(row['group'],row['method']);old=totals.get(key,(0,0.))
        totals[key]=(old[0]+row['positive_cells'],old[1]+row['block_nll'])
    result=[]
    for group in groups:
        g=group['group'];n=totals.get((g,METHODS[0]),(0,0.))[0]
        require(n==totals.get((g,METHODS[1]),(0,0.))[0],'Both methods have identical support')
        losses={m:totals.get((g,m),(0,0.))[1]/n if n else None for m in METHODS}
        result.append(dict(group=g,dataset=group['dataset'],fold=group['fold'],positive_cells=n,loss=losses,
                           delta=losses[METHODS[1]]-losses[METHODS[0]] if n else None))
    datasets=[]
    for d in ('klangio','idmt'):
        valid=[r for r in result if r['dataset']==d and r['delta'] is not None]
        delta=float(np.mean([r['delta'] for r in valid])) if valid else None
        omitted=[dict(omitted=r['group'],delta=float(np.mean([s['delta'] for s in valid if s is not r]))) for r in valid] if len(valid)>=2 else []
        datasets.append(dict(dataset=d,valid_groups=len(valid),loss={m:float(np.mean([r['loss'][m] for r in valid])) if valid else None for m in METHODS},
                             delta=delta,omissions=omitted,passes=bool(len(valid)>=2 and delta < -1e-9 and all(r['delta'] < -1e-9 for r in omitted))))
    return dict(groups=result,datasets=datasets,primary_passes=all(r['passes'] for r in datasets))


def completed(study,manifest,inputs):
    markers={};prior=None
    for name,folder in [('observation','observations'),('target','targets'),('prediction','predictions'),('evaluation','evaluation')]:
        m=inputs.document(study/(name+'_complete.json'));markers[name]=m
        require(m['status']=='complete' and m['freeze_sha256']==digest(study/'freeze.json'),'Stage generation '+name)
        if prior:require(m[prior+'_complete_sha256']==digest(study/(prior+'_complete.json')),'Stage barrier '+name)
        if name in ('observation','target'):expected={relative(study/folder/(r['id']+'.npz')) for r in manifest['records']}|{relative(study/folder/'inventory.json')}
        elif name=='prediction':
            expected={relative(study/folder/method/(r['id']+'.npz')) for r in manifest['records'] for method in METHODS}
            expected|={relative(study/folder/f'fold_{f}_{m}.json') for f in range(5) for m in METHODS}
            require(m['fits']==10 and m['output_paths']==836 and m['heldout_outcomes_read'] is False,'Complete target-free prediction count')
        else:expected={relative(study/folder/p) for p in ('records.json','summary.json')}
        require(set(m['artifacts'])==expected=={relative(p) for p in (study/folder).rglob('*') if p.is_file()},'Exact stage inventory '+name)
        for p,sha in m['artifacts'].items():inputs.track(path_of(p),sha)
        prior=name
    require(markers['observation']['reference_contents_read'] is False
            and markers['evaluation']['complete_output_effect_metrics_computed'] is False,'Conditional-only stages')
    require(not (study/'fit_failure.json').exists(),'No failed fit in complete attempt')
    return markers


def read_npz(path):
    with np.load(path,allow_pickle=False) as f:return {k:f[k].copy() for k in f.files}


def validate_fit(fit,fold,method,records):
    train=[r for r in records if r['fold']!=fold];held=[r for r in records if r['fold']==fold]
    require(fit['training_records']==[r['id'] for r in train] and fit['heldout_records']==[r['id'] for r in held]
            and fit['training_groups']==sorted({r['fit_group'] for r in train})
            and {r['fit_group'] for r in train}.isdisjoint(r['fit_group'] for r in held),'Whole-fold exclusion')
    size=2 if method==METHODS[0] else 3;t=np.asarray(fit['theta'],float);g=np.asarray(fit['gradient_active'],float)
    require(fit['fold']==fold and fit['method']==method and fit['options']==OPTIONS and fit['initial']==[1.]+[0.]*(size-1)
            and t.shape==(3,) and g.shape==(size,) and np.isfinite(t).all() and np.isfinite(g).all()
            and t[0]>=0 and t[2]>=0 and (size==3 or t[2]==0),'Fixed model/options/initialization')
    rho=residual(t,g,size)
    require(fit['accepted'] is True and fit['success'] is True and fit['status']==0 and np.isfinite(fit['objective'])
            and rho<=1e-6 and rho==fit['projected_gradient_inf'],'Original numerical gate, without audit slack')
    return t,size


def parse_timer(path):
    fields={}
    for line in path.read_text().splitlines():
        k,v=line.split('=',1);require(k not in fields,'Unique timer fields');fields[k]=float(v)
    require(set(fields)=={'elapsed_seconds','user_seconds','system_seconds','max_rss_kib','exit_status'}
            and all(np.isfinite(v) and v>=0 for v in fields.values()) and fields['exit_status']==0,'Complete successful process timer')
    return fields


def audit(study,output):
    tick=time.perf_counter();inputs=Inputs();frozen=inputs.document(study/'freeze.json')
    require(frozen['schema']=='structured_sequence_v1','Fixed study schema')
    for section in ('sources','inputs','test_record'):
        for p,sha in frozen[section].items():inputs.track(path_of(p),sha)
    for p,sha in frozen['sources'].items():inputs.track(study/'source_snapshot'/p,sha)
    for k,v in frozen['versions'].items():require(importlib.metadata.version(k)==v,'Frozen environment '+k)
    manifest=inputs.document(study/'manifest.json',frozen['manifest_sha256']);records=manifest['records'];groups=manifest['groups']
    require(len(records)==len({r['id'] for r in records})==418 and len(groups)==145 and manifest['fits']==10
            and manifest['methods']==list(METHODS) and sum(r['event_count'] for r in records)==38567,'Complete fixed natural scope')
    grouped=read(BASE/'grouped_identity/manifest.json');old={r['id']:r for r in grouped['records'] if r['role']=='real_oof'}
    require(set(old)=={r['id'] for r in records} and groups==grouped['groups'],'Inherited scope and folds')
    for r in records:
        require(all(r[k]==old[r['id']][k] for k in ('dataset','source_group','fit_group','fold','target','reference','event_count','duration','evidence_sha256','audio_sha256')),'Exact inherited ownership')
    # Bind the exact audited ancestors, without importing their numerical kernels.
    prior=read(BASE/'edge_reliability/freeze.json');audit_run=read(BASE/'edge_reliability_audit/run.json')
    process=read(BASE/'edge_reliability_audit_process_binding.json')
    require(process['status']==audit_run['status']=='passed' and process['artifacts'][relative(BASE/'edge_reliability_audit/run.json')]==digest(BASE/'edge_reliability_audit/run.json')
            and audit_run['study_freeze_sha256']==digest(BASE/'edge_reliability/freeze.json'),'Audited source generation')
    grouped_freeze=read(BASE/'grouped_identity/freeze.json');grouped_ledger=read(BASE/'grouped_identity_audit/inputs.json')
    ga=read(BASE/'grouped_identity_audit/run.json')
    require(ga['status']=='passed' and ga['freeze_sha256']==digest(BASE/'grouped_identity/freeze.json'),'Audited occupancy generation')
    for r in records:
        for key in ('n11_acoustic','n12_archive'):require(frozen['inputs'][r[key]]==prior['inputs'][r[key]],'Exact inherited source binding')
        for key in ('target','reference'):require(frozen['inputs'][r[key]]==grouped_freeze['inputs'][r[key]]==grouped_ledger[r[key]],'Exact inherited target binding')
    environment=inputs.document(study.parent/(study.name+'_environment_binding.json'))
    require(environment['status']=='passed' and environment['study_freeze_sha256']==digest(study/'freeze.json')
            and environment['audited_source_freeze_sha256']==digest(BASE/'grouped_identity/freeze.json'),'Append-only environment generation')
    for k,v in environment['versions'].items():require(importlib.metadata.version(k)==v,'Actual supplement version '+k)
    require(environment['versions']['mir_eval']==grouped_freeze['versions']['mir_eval'],'Inherited reference-normalization version')
    formal=read(path_of(next(iter(frozen['test_record']))))
    require(formal['status']=='passed' and formal['sources_unchanged'] and formal['sources']==frozen['sources'],'Producer formal source-bound tests')
    process_binding=inputs.document(study.parent/(study.name+'_producer_process_binding.json'))
    require(process_binding['status']=='complete_pending_independent_audit' and process_binding['freeze_sha256']==digest(study/'freeze.json'),'Producer completed process generation')
    for name,sha in process_binding['artifacts'].items():inputs.track(path_of(name),sha)
    required_process_files={relative(study/(n+'_complete.json')) for n in ('observation','target','prediction','evaluation')}
    required_process_files|={relative(study/'freeze.json'),relative(study/'manifest.json'),relative(study.parent/(study.name+'_environment_binding.json')),*frozen['test_record']}
    required_process_files|={relative(study.parent/f'{study.name}_{stage}{suffix}') for stage in ('prepare','observe','attach','fit','evaluate') for suffix in ('_time.txt','.log')}
    require(required_process_files<=set(process_binding['artifacts']),'All completed stages and supplement process-bound')
    markers=completed(study,manifest,inputs)
    items=[];inventory=[];counts={g['group']:0 for g in groups}
    for r in records:
        source=read_npz(path_of(r['n12_archive']));acoustic=read(path_of(r['n11_acoustic']));obs=read_npz(study/'observations'/(r['id']+'.npz'))
        require(set(obs)=={'times','neural','original','rank'} and acoustic['own_grid'] is True and acoustic['grid_id']==acoustic['measured_audio_id']==r['id'],'Original own grid')
        rank=np.asarray([np.nan if v is None else v for v in acoustic['signals']['projected_full']['rank']])
        for key,oldkey in [('times','times'),('neural','neural'),('original','path')]:require(np.array_equal(obs[key],source[oldkey]),'Exact original '+key)
        require(np.array_equal(obs['times'],acoustic['times']) and np.array_equal(obs['original'],acoustic['path'])
                and np.array_equal(obs['original'],np.argmax(obs['neural'],axis=1)) and np.array_equal(obs['rank'],rank,equal_nan=True),'Exact native event geometry/rank')
        n=r['event_count'];require(obs['neural'].shape==(n,24) and rank.shape==(max(n-1,0),) and np.isfinite(obs['neural']).all(),'Native finite source dimensions')
        target=read_npz(study/'targets'/(r['id']+'.npz'));seconds=read_npz(path_of(r['target']))['target_seconds'];q,spans,support=target_arrays(seconds)
        require(set(target)=={'target_seconds','q','blocks'} and seconds.shape==(n,24),'Complete original occupancy')
        for key,value in [('target_seconds',seconds),('q',q),('blocks',spans)]:require(np.array_equal(target[key],value),'Reconstructed target '+key)
        positive=int((support>0).sum());counts[r['fit_group']]+=positive
        inventory.append(dict(id=r['id'],group=r['fit_group'],dataset=r['dataset'],fold=r['fold'],positive_cells=positive,empty_cells=int((support==0).sum()),
                              partial_support_cells=int(np.count_nonzero((support>0)&(support<np.diff(np.r_[obs['times'],r['duration']])-1e-9))),
                              blocks=len(spans),support_seconds=float(support.sum()),prefix_support_seconds=r['prefix_support_seconds']))
        items.append(dict(**obs,id=r['id'],group=r['fit_group'],q=q,blocks=spans))
    compare_tree(read(study/'targets/inventory.json'),dict(records=inventory,positive_cells_by_group=counts,zero_groups=[g for g,n in counts.items() if not n]),'Target inventory')
    observed=dict(records=[dict(id=x['id'],event_count=len(x['times']),finite_rank_edges=int(np.isfinite(x['rank']).sum()),missing_rank_edges=int((~np.isfinite(x['rank'])).sum())) for x in items],reference_contents_read=False)
    compare_tree(read(study/'observations/inventory.json'),observed,'Observation inventory')
    compile_tick=time.perf_counter();dense_partition(np.zeros((2,24)),np.zeros(1),np.zeros(3));compile_seconds=time.perf_counter()-compile_tick
    reports=[];scores=[];byid={x['id']:x for x in items}
    for fold in range(5):
        train=[byid[r['id']] for r in records if r['fold']!=fold];mu=center(train,counts)
        for method in METHODS:
            fit=read(study/'predictions'/f'fold_{fold}_{method}.json');theta,size=validate_fit(fit,fold,method,records)
            compare_tree(fit['center'],mu,'Training-only center')
            value,grad=objective(train,counts,theta,mu['mean']);od=close(value,fit['objective'],'Independent objective',NLL_ATOL)
            gd=close(grad[:size],fit['gradient_active'],'Independent gradient');rho=residual(theta,grad,size)
            require(np.isfinite(value) and np.isfinite(grad).all() and rho<=1e-6,'Independent original projected-gradient gate')
            close(value-.5*float(theta@theta),fit['data_loss_sum_groups'],'Unregularized fit risk',NLL_ATOL)
            if mu['no_finite_edges']:require(theta[2]==0,'No edge information gives zero gamma')
            reports.append(dict(fold=fold,method=method,theta=theta.tolist(),objective=value,gradient_active=grad[:size].tolist(),projected_gradient_inf=rho,
                                objective_abs_difference=od,gradient_max_abs_difference=gd,center=mu))
            for r in records:
                if r['fold']!=fold:continue
                item=byid[r['id']];p=read_npz(study/'predictions'/method/(r['id']+'.npz'));x=np.where(np.isfinite(item['rank']),item['rank']-mu['mean'],0.)
                require(set(p)=={'times','theta','path'} and np.array_equal(p['times'],item['times']) and np.array_equal(p['theta'],theta)
                        and np.array_equal(p['path'],map_path(item['neural'],x,theta)),'Exact independent full-record MAP')
                n=sum(hi-lo for lo,hi in item['blocks']);loss,_=record_loss(item,theta,mu['mean'])
                scores.append(dict(id=r['id'],group=r['fit_group'],dataset=r['dataset'],fold=fold,method=method,positive_cells=int(n),block_nll=loss,nll_per_positive_cell=loss/n if n else None))
            print(f'Independently audited fit {len(reports)}/10: fold={fold} method={method}',flush=True)
    scores.sort(key=lambda x:([r['id'] for r in records].index(x['id']),METHODS.index(x['method'])))
    compare_tree(read(study/'evaluation/records.json'),scores,'All heldout record NLL')
    summary=summarize(scores,groups);compare_tree(read(study/'evaluation/summary.json'),summary,'All group/dataset/omission NLL')
    require(markers['evaluation']['primary_passes']==summary['primary_passes'],'Exact primary decision')
    processes={}
    for stage in ('prepare','observe','attach','fit','evaluate'):
        timer=study.parent/f'{study.name}_{stage}_time.txt';log=study.parent/f'{study.name}_{stage}.log'
        inputs.track(timer);inputs.track(log);processes[stage]=dict(path=relative(timer),**parse_timer(timer))
    compare_tree(process_binding['processes'],{k:{p:v for p,v in values.items() if p!='path'} for k,values in processes.items()},'Producer process costs')
    close(process_binding['producer_GNU_seconds'],sum(v['elapsed_seconds'] for v in processes.values()),'Whole stage process sum')
    close(process_binding['formal_test_wrapper_seconds'],formal['process_wall_seconds'],'Separate formal-test time')
    close(process_binding['fit_JIT_warmup_seconds_nested'],markers['prediction']['jit_warmup_seconds'],'Nested producer JIT')
    costs=dict(stages=processes,producer_formal_tests_process_seconds_separate=formal['process_wall_seconds'],measured_process_wall_sum_seconds=sum(v['elapsed_seconds'] for v in processes.values()),
               audit_compile_seconds_nested=compile_seconds,audit_input_hash_seconds_nested=inputs.seconds,audit_bytes_hashed=inputs.bytes,
               producer_jit_seconds_nested=markers['prediction']['jit_warmup_seconds'],producer_fit_seconds_nested=sum(read(study/'predictions'/f'fold_{f}_{m}.json')['internal_fit_seconds'] for f in range(5) for m in METHODS),
               stage_artifact_payload_bytes={k:sum(path_of(p).stat().st_size for p in v['artifacts']) for k,v in markers.items()},
               scope='Cached conditional study processes only; nested times are not added. Audit own completed log/time are bound externally after exit. No inherited extraction or deployment cost claim.')
    for name,data in [('fits',reports),('records',scores),('summary',summary),('costs',costs),('input_hashes',inputs.hashes)]:save(output/(name+'.json'),data)
    return dict(status='passed',study_freeze_sha256=digest(study/'freeze.json'),manifest_sha256=digest(study/'manifest.json'),
                prediction_complete_sha256=digest(study/'prediction_complete.json'),evaluation_complete_sha256=digest(study/'evaluation_complete.json'),
                counts=dict(records=418,groups=145,events=38567,fits=10,paths=len(scores),zero_full_support_records=sum(r['full_support_seconds']==0 for r in records),positive_cells=sum(counts.values()),zero_groups=sum(n==0 for n in counts.values())),
                tolerances=dict(nll_objective_absolute=NLL_ATOL,moment_gradient_absolute=MOMENT_ATOL,relative=0.,original_projected_gradient_gate=1e-6),
                primary_passes=summary['primary_passes'],max_objective_difference=max(r['objective_abs_difference'] for r in reports),max_gradient_difference=max(r['gradient_max_abs_difference'] for r in reports),
                optimization_called=False,full_output_effect_metrics_computed=False,kernel='Independent dense O(n K^2) explicit transition moment recursion; no producer mathematics imported.',
                internal_seconds_before_run_write=time.perf_counter()-tick)


def source_paths():return [Path(__file__),ROOT/'tests/test_structured_sequence_audit.py',HERE/'edge_reliability.py']


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--study',type=Path,default=BASE/'structured_sequence');parser.add_argument('--output',type=Path,default=BASE/'structured_sequence_audit');args=parser.parse_args()
    require(not args.output.exists(),'New audit directory required');sources={relative(p):digest(p) for p in source_paths()}
    test=HERE/'structured_sequence_audit_pre_execution_tests.json';record=read(test)
    require(record['status']=='passed' and record['sources']==sources and record['sources_unchanged'],'Formal audit tests bound to current source')
    args.output.mkdir(parents=True)
    try:result=audit(args.study.resolve(),args.output.resolve())
    except Exception as error:
        result=dict(status='failed',exception=type(error).__name__,message=str(error),traceback=traceback.format_exc())
        save(args.output/'run.json',dict(**result,sources=sources,test_record={relative(test):digest(test)}));raise
    result.update(sources=sources,test_record={relative(test):digest(test)},versions={k:importlib.metadata.version(k) for k in ('numpy','numba','llvmlite','scipy')},
                  artifacts={relative(p):digest(p) for p in args.output.iterdir() if p.is_file()})
    save(args.output/'run.json',result);print(result,flush=True)


if __name__=='__main__':main()
