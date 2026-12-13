"""Independent adjacent-pair consistency recount; no optimization or target repair."""
import argparse
from collections import Counter
import hashlib
import itertools
import json
from pathlib import Path
import time
import traceback

ROOT=Path(__file__).resolve().parents[3]
KEYS=('nodes','constrained_nodes','consistent_constrained_nodes','unconstrained_nodes','conflicting_nodes','known_edges','unknown_edges')
def require(value,message):
    if not value:raise ValueError(message)
def relative(path):return str(Path(path).resolve().relative_to(ROOT))
def sha(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def save(path,value):
    with Path(path).open('x') as stream:json.dump(value,stream,indent=2,sort_keys=True,allow_nan=False);stream.write('\n')

def recount(n,edges):
    require(n>=0 and len(edges)==max(0,n-1) and [e['edge_index'] for e in edges]==list(range(len(edges))),'Exact chain')
    pairs=[e['target_pair'] for e in edges]
    require(all(p is None or len(p)==2 and all(type(v) is int and 0<=v<24 for v in p) for p in pairs),'24-state endpoints')
    known=[i for i,p in enumerate(pairs) if p is not None]
    require(all((p is not None)==(e['reference_category'] in ('matched_reference_change','stable_interior')) for e,p in zip(edges,pairs)),'Known/null target policy')
    constrained=set(known)|{i+1 for i in known}
    conflicting=[j for j in range(1,n-1) if pairs[j-1] is not None and pairs[j] is not None and pairs[j-1][1]!=pairs[j][0]]
    conflicts=[]
    for node in conflicting:
        sides=[]
        for index,coordinate in ((node-1,1),(node,0)):
            e=edges[index]
            sides.append(dict(edge_index=index,time=e.get('time'),reference_category=e['reference_category'],reference_id=e.get('reference_id'),target_pair=e['target_pair'],target_labels=e.get('target_labels'),prescribed_shared_node_label=e['target_pair'][coordinate],original_labelled_identity_matched=e.get('original_labelled_identity_matched'),original_timing_identity_matched=e.get('original_timing_identity_matched')))
        conflicts.append(dict(event_index=node,event_time=edges[node-1].get('time'),event_end=edges[node].get('time'),incoming=sides[0],outgoing=sides[1]))
    return dict(nodes=n,constrained_nodes=len(constrained),consistent_constrained_nodes=len(constrained)-len(conflicting),unconstrained_nodes=n-len(constrained),conflicting_nodes=len(conflicting),known_edges=len(known),unknown_edges=len(edges)-len(known),feasible=not conflicting,edge_categories=dict(Counter(e['reference_category'] for e in edges)),conflicts=conflicts)

def aggregate(rows):
    category=Counter();pair=Counter()
    for row in rows:
        for c in row['conflicts']:
            left,right=c['incoming'],c['outgoing'];category[left['reference_category']+' -> '+right['reference_category']]+=1
            pair[json.dumps([left['target_pair'],right['target_pair']],separators=(',',':'))]+=1
    return dict(records=len(rows),zero_reference_records=sum(r['zero_reference_support'] for r in rows),feasible_records=sum(r['feasible'] for r in rows),infeasible_records=sum(not r['feasible'] for r in rows),**{k:sum(r[k] for r in rows) for k in KEYS},conflict_category_patterns=dict(category),conflicting_adjacent_target_pair_counts=dict(pair))

def self_test():
    # Exhaustive two-state three-node paths prove the equivalent local condition on all 25 constraint combinations.
    options=[None,[0,0],[0,1],[1,0],[1,1]]
    for constraints in itertools.product(options,repeat=2):
        edges=[dict(edge_index=i,target_pair=p,reference_category='matched_reference_change' if p is not None else 'outside_reference') for i,p in enumerate(constraints)]
        possible=any(all(p is None or list(path[i:i+2])==p for i,p in enumerate(constraints)) for path in itertools.product(range(2),repeat=3))
        require(recount(3,edges)['feasible']==possible,'Exhaustive synthetic equivalence')
    require(recount(0,[])['feasible'] and recount(1,[])['unconstrained_nodes']==1,'Empty/single-node freedom')

def review(study,output):
    started=time.perf_counter();self_test();hashes={}
    def read(path,expected=None):
        path=Path(path).resolve();value=sha(path);require(expected is None or value==expected,'Bound bytes changed: '+str(path));hashes[relative(path)]=value;return json.loads(path.read_text())
    hashes[relative(__file__)]=sha(__file__)
    run=read(study/'run.json');require(run['status']=='passed' and not run['optimizer_called'] and not run['new_predictions'] and not run['targets_repaired'],'Completed combinatorial inspection')
    for name,expected in run['sources'].items():require(sha(ROOT/name)==expected,'Original source unchanged');hashes[name]=expected
    for name,expected in run['artifacts'].items():read(ROOT/name,expected)
    ledger=read(study/'input_hashes.json')
    for name,expected in ledger.items():require(sha(ROOT/name)==expected,'Inspection input unchanged');hashes[name]=expected
    execution=read(study/'execution_inputs.json');tests=read(ROOT/execution['test_record']);require(tests['status']=='passed' and tests['sources']==run['sources'] and tests['sources_unchanged'],'Source-bound formal test')
    upstream=ROOT/'results/whole_change/edge_reliability';frozen=read(upstream/'freeze.json',run['upstream_freeze_sha256']);manifest=read(upstream/'manifest.json',frozen['manifest_sha256'])
    saved=read(study/'report.json');records=[]
    for rec in manifest['records']:
        target=read(ROOT/rec['n12_annotation'],frozen['inputs'][rec['n12_annotation']]);require(target['id']==rec['id'],'Original target record')
        value=recount(rec['event_count'],target['edges']);records.append({**{k:rec[k] for k in ('id','dataset','population','source_group','fit_group')},'zero_reference_support':target['zero_reference_support'],**value})
    require(saved['records']==records,'Every independent node/incident target conflict')
    overall=aggregate(records);require(saved['overall']==overall and run['conflicting_nodes']==overall['conflicting_nodes'] and run['feasible']==(overall['conflicting_nodes']==0),'Independent overall feasibility')
    require(saved['datasets']==[dict(dataset=d,**aggregate([r for r in records if r['dataset']==d])) for d in ('klangio','idmt')],'Dataset recount')
    require(saved['groups']==[dict(group=g,dataset=g.split(':')[0],**aggregate([r for r in records if r['fit_group']==g])) for g in manifest['groups']],'All source-group recount')
    require(len(records)==418 and len(saved['groups'])==145 and overall['nodes']==38567 and overall['known_edges']+overall['unknown_edges']==38149,'Fixed full natural scope')
    save(output/'input_hashes.json',hashes)
    result=dict(status='passed',source_sha256=sha(__file__),inspected_run_sha256=sha(study/'run.json'),records=418,groups=145,overall=overall,datasets=saved['datasets'],verified_files=len(hashes),synthetic_exhaustive_cases=25,no_model_prediction_target_repair_or_metric=True,scope='Independent adjacent ordered-pair recount and exact conflict metadata; no old diagnostic re-evaluation.',wall_seconds_before_final_write=time.perf_counter()-started,artifacts={relative(output/'input_hashes.json'):sha(output/'input_hashes.json')})
    save(output/'run.json',result);return result

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--study',type=Path,default=ROOT/'results/whole_change/reference_path_feasibility');parser.add_argument('--output',type=Path,default=ROOT/'results/whole_change/reference_path_feasibility_review');args=parser.parse_args();started=time.perf_counter();args.output.mkdir(parents=True,exist_ok=False)
    try:
        result=review(args.study,args.output);print(json.dumps({'status':result['status'],'records':result['records'],'conflicting_nodes':result['overall']['conflicting_nodes'],'verified_files':result['verified_files']}))
    except Exception as error:
        save(args.output/'run.json',dict(status='failed',error=str(error),traceback=traceback.format_exc(),source_sha256=sha(__file__),wall_seconds=time.perf_counter()-started));raise
