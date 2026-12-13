"""Exact coefficient exclusion certificate and label-free frozen-path inventory."""
from __future__ import annotations
import argparse
import importlib.metadata
from collections import Counter
from fractions import Fraction
from pathlib import Path
import time
import traceback
import numpy as np
from edge_reliability import Inputs,digest,path_of,read,relative,require,save
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];BASE=ROOT/'results/whole_change'
PARENT=BASE/'structured_sequence';DEFAULT=BASE/'sequence_resolution_certificate'
METHODS=('E_sequence','E_P_sequence')
AUDIT_PROCESS_SHA='d485a79b0a7552c74bfcf5fc3b5db6db7db381905114b03af10ff782ff1b300e'


def exact(value):return Fraction.from_float(float(value))
def rational(value):return dict(numerator=str(value.numerator),denominator=str(value.denominator),value=float(value),sign=int(value>0)-int(value<0))
def coefficients(theta,mu):
    values=np.asarray([*theta,mu],float)
    require(values.shape==(4,) and np.isfinite(values).all() and theta[0]>=0 and theta[2]>=0 and 0<=mu<=1,'Finite permitted coefficients and center')
    alpha,beta,gamma,center=map(exact,values);upper=beta+gamma*(1-center)
    slacks=dict(singleton_with_neighbor=-alpha-upper,two_cell_return=-2*alpha-2*upper,two_cell_nonreturn_or_endpoint=-2*alpha-upper)
    return dict(theta=[float(v) for v in theta],mu=float(mu),M=rational(upper),slacks={k:rational(v) for k,v in slacks.items()},exclusions={k:v>0 for k,v in slacks.items()})


def ranges(E,rank):
    require(E.ndim==2 and E.shape[1]>=2 and rank.shape==(max(0,len(E)-1),),'Source shape')
    require(np.isfinite(E).all() and np.all((E>=0)&(E<=1)),'All actual E values lie in [0,1]')
    require(np.isfinite(rank).all() and np.all((rank>=0)&(rank<=1)),'All actual rank values finite in [0,1]')
    return dict(E_min=float(E.min()) if E.size else None,E_max=float(E.max()) if E.size else None,
                rank_min=float(rank.min()) if rank.size else None,rank_max=float(rank.max()) if rank.size else None)


def run_shapes(path):
    path=np.asarray(path);require(path.ndim==1 and path.dtype.kind in 'iu','Integer frozen path')
    if not len(path):cuts=np.array([0])
    else:cuts=np.r_[0,np.flatnonzero(path[1:]!=path[:-1])+1,len(path)]
    lengths=np.diff(cuts);states=path[cuts[:-1]];n=len(lengths)
    returns=sum(lengths[j]==2 and states[j-1]==states[j+1] for j in range(1,n-1))
    nonreturns=sum(lengths[j]==2 and states[j-1]!=states[j+1] for j in range(1,n-1))
    endpoints=int(n>1 and lengths[0]==2)+int(n>1 and lengths[-1]==2)
    return dict(events=len(path),runs=n,run_length_histogram={str(k):v for k,v in sorted(Counter(map(int,lengths)).items())},
                whole_file_single_run=n==1,singleton_with_neighbor=int(np.count_nonzero(lengths==1)) if n>1 else 0,
                two_cell_return=int(returns),two_cell_nonreturn_internal=int(nonreturns),two_cell_endpoint=endpoints,
                two_cell_nonreturn_or_endpoint=int(nonreturns)+endpoints)


def verify_shapes(certificate,shapes):
    for key,excluded in certificate['exclusions'].items():require(not excluded or shapes[key]==0,'Frozen path violates strict exclusion: '+key)


def actual_transition_bound(certificate,rank):
    if not len(rank):return None
    alpha,beta,gamma=certificate['theta'];x=rank-certificate['mu'];scores=beta+gamma*x
    require(np.isfinite(scores).all(),'Finite actual transition operation')
    upper=Fraction(int(certificate['M']['numerator']),int(certificate['M']['denominator']))
    maximum=float(scores.max());require(exact(maximum)<=upper,'Actual finite-precision transition maximum exceeds exact M')
    return rational(exact(maximum))


def npz(path):
    with np.load(path,allow_pickle=False) as f:return {k:f[k].copy() for k in f.files}


def audit(output):
    tick=time.perf_counter();inputs=Inputs();process=inputs.document(BASE/'structured_sequence_audit_process_binding.json',AUDIT_PROCESS_SHA)
    run=inputs.document(BASE/'structured_sequence_audit/run.json',process['run_sha256'])
    require(process['status']==run['status']=='passed','Completed conditional audit')
    p=BASE/'structured_sequence_audit/input_hashes.json';ledger=inputs.document(p,run['artifacts'][relative(p)])
    frozen=inputs.document(PARENT/'freeze.json',run['study_freeze_sha256']);manifest=inputs.document(PARENT/'manifest.json',run['manifest_sha256'])
    for name,version in frozen['versions'].items():require(importlib.metadata.version(name)==version,'Frozen numerical environment '+name)
    marker=inputs.document(PARENT/'prediction_complete.json',run['prediction_complete_sha256'])
    require(marker['status']=='complete' and marker['freeze_sha256']==digest(PARENT/'freeze.json') and marker['fits']==10 and marker['output_paths']==836,'All frozen predictions complete')
    records=manifest['records'];require(len(records)==418 and len(manifest['groups'])==145 and sum(r['event_count'] for r in records)==38567,'Complete natural scope')
    fits={}
    for fold in range(5):
        for method in METHODS:
            p=PARENT/'predictions'/f'fold_{fold}_{method}.json';require(marker['artifacts'][relative(p)]==ledger[relative(p)],'Audited complete fit bytes')
            fit=inputs.document(p,ledger[relative(p)]);require(fit['accepted'] and fit['success'] and fit['fold']==fold and fit['method']==method,'Accepted owned fit')
            cert=coefficients(fit['theta'],fit['center']['mean']);fits[(fold,method)]=dict(fold=fold,method=method,certificate=cert,report=fit)
    rows=[];source_rows=[]
    for r in records:
        p=PARENT/'observations'/(r['id']+'.npz');inputs.track(p,ledger[relative(p)]);obs=npz(p)
        require(obs['neural'].shape==(r['event_count'],24) and np.array_equal(obs['original'],np.argmax(obs['neural'],axis=1)),'Actual neural scores and original labels')
        source_rows.append(dict(id=r['id'],**ranges(obs['neural'],obs['rank'])))
        for method in METHODS:
            p=PARENT/'predictions'/method/(r['id']+'.npz');require(marker['artifacts'][relative(p)]==ledger[relative(p)],'Audited complete path bytes');inputs.track(p,ledger[relative(p)]);prediction=npz(p)
            f=fits[(r['fold'],method)];cert=f['certificate']
            require(r['id'] in f['report']['heldout_records'] and r['id'] not in f['report']['training_records'] and np.array_equal(prediction['theta'],cert['theta'])
                    and np.array_equal(prediction['times'],obs['times']) and prediction['path'].shape==(r['event_count'],) and np.all((prediction['path']>=0)&(prediction['path']<24)),'Own frozen model/path/clock')
            shapes=run_shapes(prediction['path']);verify_shapes(cert,shapes)
            rows.append(dict(id=r['id'],dataset=r['dataset'],group=r['fit_group'],fold=r['fold'],method=method,shapes=shapes,maximum_actual_transition=actual_transition_bound(cert,obs['rank'])))
    proofs=dict(assumptions=['All inspected raw E scores are finite in [0,1]; alpha>=0; gamma>=0; mu in [0,1]; all 24-by-24 transitions permitted.',
         'Change upper bound M=beta+gamma*(1-mu) also covers missing-x=0 in exact arithmetic; current rank inputs are required finite in [0,1].',
         'Replacing a length-L run by an adjacent label loses at most L*alpha emission energy. It removes one change, or two for a returning excursion.',
         'When a stated slack is strictly positive, M<0. A singleton can be merged into a neighbor with gain at least -alpha-M; equal flanks only increase that bound.',
         'A two-cell returning excursion gains at least -2*alpha-2*M by merging into both equal flanks. Distinct flanks/endpoints require -2*alpha-M>0.',
         'One-run whole-file paths have no adjacent run and are exempt. Length is native event count, not elapsed seconds.'],
         limitations=['Exact fractions interpret the stored binary floats as real coefficients; they do not prove a floating-point decoder implements exact arithmetic.',
         'Actual computed transition maxima and every saved path shape are separately checked. This is a restriction of these fitted coefficients, not the model family.',
         'Suppressed run shape does not establish reference identity loss: a label can move or expand. No correctness, preservation, reference or outcome claim is made.'])
    certificates=[{k:v for k,v in f.items() if k!='report'} for f in fits.values()]
    for name,value in [('coefficients',certificates),('records',rows),('source_ranges',source_rows),('proof',proofs),('input_hashes',inputs.hashes)]:save(output/(name+'.json'),value)
    return dict(status='passed',study_freeze_sha256=digest(PARENT/'freeze.json'),conditional_audit_run_sha256=digest(BASE/'structured_sequence_audit/run.json'),
                counts=dict(records=len(source_rows),groups=145,fits=len(fits),paths=len(rows),events=sum(r['event_count'] for r in records)),
                reference_contents_read=False,full_output_metrics_read=False,optimization_or_decoding_called=False,
                versions={name:importlib.metadata.version(name) for name in frozen['versions']},
                internal_seconds_before_run_write=time.perf_counter()-tick,input_hash_seconds_nested=inputs.seconds,bytes_hashed=inputs.bytes,
                cost_scope='This cache-only certificate and shape inventory; own GNU process log/time bound externally after exit. No inference, fit, decoder or inherited cost included.')


def source_paths():return [Path(__file__),ROOT/'tests/test_sequence_resolution_certificate.py',HERE/'edge_reliability.py']
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=DEFAULT);args=parser.parse_args();require(not args.output.exists(),'New certificate directory required')
    sources={relative(p):digest(p) for p in source_paths()};test=HERE/'sequence_resolution_certificate_pre_execution_tests.json';tests=read(test)
    require(tests['status']=='passed' and tests['sources_unchanged'] and tests['sources']==sources,'Formal certificate tests bound to sources');args.output.mkdir(parents=True)
    try:result=audit(args.output)
    except Exception as error:
        save(args.output/'run.json',dict(status='failed',message=str(error),traceback=traceback.format_exc(),sources=sources));raise
    result.update(sources=sources,test_record={relative(test):digest(test)},artifacts={relative(p):digest(p) for p in args.output.iterdir() if p.is_file()})
    save(args.output/'run.json',result);print(result,flush=True)
if __name__=='__main__':main()
