"""Check compatibility of inherited edge targets without fitting or changing them."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
UPSTREAM=ROOT/'results/whole_change/edge_reliability'
DEFAULT=ROOT/'results/whole_change/reference_path_feasibility'
TEST=ROOT/'tests/test_reference_path_feasibility.py'
CATEGORIES=('matched_reference_change','stable_interior','unmatched_nonstable','outside_reference')
COUNT_KEYS=('nodes','constrained_nodes','consistent_constrained_nodes','unconstrained_nodes','conflicting_nodes','known_edges','unknown_edges')

def require(value,message):
    if not value:raise ValueError(message)
def relative(path):
    path=Path(path).resolve();return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
def read(path):return json.loads(Path(path).read_text())
def digest(path):
    with Path(path).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def save(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(data,sort_keys=True,indent=2,allow_nan=False)+'\n')
def source_paths():return [Path(__file__),TEST]

def inspect_chain(event_count,edges):
    """All transitions are allowed; only incident known labels can contradict."""
    require(isinstance(event_count,int) and event_count>=0 and len(edges)==max(0,event_count-1),'Full event chain')
    assignments=[[] for _ in range(event_count)];known=0;categories=Counter()
    for i,edge in enumerate(edges):
        require(edge['edge_index']==i and edge['reference_category'] in CATEGORIES,'Exact edge index/category')
        pair=edge['target_pair'];category=edge['reference_category'];categories[category]+=1
        require((pair is not None)==(category in CATEGORIES[:2]),'Unchanged known/null target policy')
        if pair is None:continue
        require(len(pair)==2 and all(isinstance(v,int) and not isinstance(v,bool) and 0<=v<24 for v in pair),'24-state ordered target')
        known+=1
        for node,label in ((i,pair[0]),(i+1,pair[1])):assignments[node].append((i,label))
    conflicts=[]
    for node,values in enumerate(assignments):
        if len({label for _,label in values})<=1:continue
        require(len(values)==2 and [i for i,_ in values]==[node-1,node],'Adjacent target conflict')
        incident=[]
        for index,label in values:
            e=edges[index];incident.append(dict(edge_index=index,time=e.get('time'),reference_category=e['reference_category'],reference_id=e.get('reference_id'),target_pair=e['target_pair'],target_labels=e.get('target_labels'),prescribed_shared_node_label=label,original_labelled_identity_matched=e.get('original_labelled_identity_matched'),original_timing_identity_matched=e.get('original_timing_identity_matched')))
        conflicts.append(dict(event_index=node,event_time=edges[node-1].get('time'),event_end=edges[node].get('time'),incoming=incident[0],outgoing=incident[1]))
    constrained=sum(bool(v) for v in assignments)
    return dict(nodes=event_count,constrained_nodes=constrained,consistent_constrained_nodes=constrained-len(conflicts),unconstrained_nodes=event_count-constrained,conflicting_nodes=len(conflicts),known_edges=known,unknown_edges=len(edges)-known,feasible=not conflicts,edge_categories=dict(categories),conflicts=conflicts)

def aggregate(records):
    pattern=Counter();pairs=Counter()
    for row in records:
        for c in row['conflicts']:
            left,right=c['incoming'],c['outgoing']
            pattern[left['reference_category']+' -> '+right['reference_category']]+=1
            pairs[json.dumps([left['target_pair'],right['target_pair']],separators=(',',':'))]+=1
    return dict(records=len(records),zero_reference_records=sum(r['zero_reference_support'] for r in records),feasible_records=sum(r['feasible'] for r in records),infeasible_records=sum(not r['feasible'] for r in records),**{k:sum(r[k] for r in records) for k in COUNT_KEYS},conflict_category_patterns=dict(pattern),conflicting_adjacent_target_pair_counts=dict(pairs))

def run(output,*,test_record,upstream=UPSTREAM):
    started=time.perf_counter();output=Path(output).resolve();require(not output.exists(),'Preserve previous attempts');hashes={};hash_seconds=0.;bytes_hashed=0
    def load(path,expected=None):
        nonlocal hash_seconds,bytes_hashed
        path=Path(path);tick=time.perf_counter();actual=digest(path)
        require(expected is None or actual==expected,'Bound file changed: '+str(path))
        hashes[relative(path)]=actual;hash_seconds+=time.perf_counter()-tick;bytes_hashed+=path.stat().st_size
        return read(path)
    sources={relative(p):digest(p) for p in source_paths()};tests=load(test_record)
    require(tests['status']=='passed' and tests['sources']==sources and tests['sources_unchanged'] is True and tests['passed']>0 and tests['errors']==tests['failures']==0,'Source-bound toy tests')
    upstream=Path(upstream)
    binding=load(ROOT/'results/whole_change/edge_reliability_audit_process_binding.json')
    audit_path=ROOT/'results/whole_change/edge_reliability_audit/run.json'
    audit=load(audit_path,binding['artifacts'][relative(audit_path)])
    require(binding['status']==audit['status']=='passed' and binding['run_sha256']==digest(audit_path),'Completed upstream independent audit')
    frozen=load(upstream/'freeze.json',audit['study_freeze_sha256']);manifest=load(upstream/'manifest.json',frozen['manifest_sha256'])
    marker=load(upstream/'observations_complete.json');complete=load(upstream/'annotation_complete.json')
    require(marker['status']==complete['status']=='complete' and marker['freeze_sha256']==complete['freeze_sha256']==digest(upstream/'freeze.json') and complete['observations_complete_sha256']==digest(upstream/'observations_complete.json'),'Completed inherited generation')
    expected=dict(records=418,groups=145,events=38567,edges=38149,zero_reference_records=26)
    require(manifest['counts']==marker['counts']==complete['counts']==expected and len(manifest['records'])==418 and len({r['id'] for r in manifest['records']})==418,'Fixed natural scope')
    output.mkdir();save(output/'execution_inputs.json',dict(sources=sources,upstream_freeze_sha256=digest(upstream/'freeze.json'),test_record=relative(test_record)))
    records=[]
    for rec in manifest['records']:
        p=upstream/'observations'/(rec['id']+'.json');observed=load(p,marker['artifacts'][relative(p)])
        annotation=load(ROOT/rec['n12_annotation'],frozen['inputs'][rec['n12_annotation']])
        require(observed['id']==annotation['id']==rec['id'] and observed['events']==rec['event_count'] and len(observed['edges'])==len(annotation['edges']),'Complete inherited edge ownership')
        require(all(all(a[k]==b[k] for k in ('edge_index','time','joint_pair','original_edge_type')) for a,b in zip(observed['edges'],annotation['edges'])),'Exact native edge target join')
        result=inspect_chain(rec['event_count'],annotation['edges'])
        records.append({**{k:rec[k] for k in ('id','dataset','population','source_group','fit_group')},'zero_reference_support':annotation['zero_reference_support'],**result})
    total=aggregate(records)
    require(total['nodes']==expected['events'] and total['known_edges']+total['unknown_edges']==expected['edges'] and total['zero_reference_records']==26 and sorted({r['fit_group'] for r in records})==manifest['groups'],'Complete counts/groups/zero support')
    report=dict(overall=total,datasets=[dict(dataset=d,**aggregate([r for r in records if r['dataset']==d])) for d in ('klangio','idmt')],groups=[dict(group=g,dataset=g.split(':')[0],**aggregate([r for r in records if r['fit_group']==g])) for g in manifest['groups']],records=records,interpretation='Compatibility of inherited evaluation-edge constraints only. No target repair, inferred path, model fitting, new prediction or performance metric. Unknown edges impose no equality constraint.')
    save(output/'report.json',report);save(output/'input_hashes.json',hashes)
    require(all(digest(ROOT/p)==sha for p,sha in sources.items()),'Audit source unchanged')
    save(output/'run.json',dict(status='passed',sources=sources,upstream_freeze_sha256=digest(upstream/'freeze.json'),artifacts={relative(output/name):digest(output/name) for name in ('execution_inputs.json','report.json','input_hashes.json')},counts=expected,feasible=total['conflicting_nodes']==0,conflicting_nodes=total['conflicting_nodes'],optimizer_called=False,new_predictions=False,targets_repaired=False,costs=dict(input_hash_seconds_nested=hash_seconds,input_bytes_hashed=bytes_hashed,internal_seconds_before_final_write=time.perf_counter()-started,scope='This combinatorial inspection only; GNU process time recorded externally. Nested hash time is not added to process wall. Earlier analysis and feature extraction excluded.')))
    return dict(status='passed',records=418,conflicting_nodes=total['conflicting_nodes'])

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,default=DEFAULT);parser.add_argument('--test-record',type=Path,required=True);args=parser.parse_args();start=time.perf_counter()
    try:result=run(args.output,test_record=args.test_record)
    except Exception as error:
        if args.output.exists():save(args.output/'failure.json',dict(status='failed',error=str(error),internal_seconds=time.perf_counter()-start))
        raise
    print(result,flush=True)
