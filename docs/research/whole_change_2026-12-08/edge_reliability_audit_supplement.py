"""Post-exit binding and bounded process/storage ledger for the edge-reliability diagnostic."""
import hashlib
import json
import os
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
BASE=ROOT/'results/whole_change'
HERE=Path(__file__).resolve().parent

def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rel(p):return str(Path(p).resolve().relative_to(ROOT))
def save(p,data):
    with Path(p).open('x') as f:json.dump(data,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
def timer(p):
    data={}
    for line in Path(p).read_text().splitlines():
        if '=' in line:
            key,value=line.split('=',1);data[key]=int(value) if key in ('exit_status','max_rss_kib') else float(value)
    return data

def main():
    study=BASE/'edge_reliability';audit=BASE/'edge_reliability_audit'
    freeze=read(study/'freeze.json');run=read(audit/'run.json');assert run['status']=='passed'
    formal_path=ROOT/freeze['test_record'];own_path=HERE/'edge_reliability_audit_pre_execution_tests.json'
    formal=read(formal_path);own=read(own_path)
    assert formal['status']==own['status']=='passed'
    formal_wall=float(formal['elapsed_seconds']);own_wall=float(own['wall_seconds'])
    processes={stage:timer(BASE/('edge_reliability_'+stage+'_time.txt')) for stage in ('prepare','observe','annotate','audit')}
    assert all(t['exit_status']==0 for t in processes.values())
    paths=[Path(__file__),HERE/'edge_reliability_audit.py',ROOT/'tests/test_edge_reliability_audit.py',own_path,
           audit/'run.json',BASE/'edge_reliability_audit.log',BASE/'edge_reliability_audit_time.txt']
    paths.extend(ROOT/p for p in run['artifacts'])
    process={'status':'passed','run_sha256':sha(audit/'run.json'),'process':processes['audit'],
             'artifacts':{rel(p):sha(p) for p in paths},'artifact_bytes':{rel(p):p.stat().st_size for p in paths},
             'scope':'Completed audit process only; no score, target, or model recomputation.'}
    binding=BASE/'edge_reliability_audit_process_binding.json';save(binding,process)
    markers=[study/'observations_complete.json',study/'annotation_complete.json']
    payload={Path(ROOT/p).resolve() for marker in markers for p in read(marker)['artifacts']}
    files=set()
    for folder in (study,audit):
        for current,_,names in os.walk(folder,followlinks=True):files.update((Path(current)/n).resolve() for n in names)
    logs={BASE/('edge_reliability_'+stage+suffix) for stage in processes for suffix in ('.log','_time.txt')};files.update(logs)
    def size(paths):
        sizes={}
        for p in paths:
            s=p.stat();sizes[s.st_dev,s.st_ino]=s.st_size
        return {'files':len(sizes),'bytes':sum(sizes.values())}
    supplement={'status':'complete','source_sha256':sha(__file__),'run_sha256':sha(audit/'run.json'),'process_binding_sha256':sha(binding),
         'processes':processes,'producer_GNU_seconds':sum(processes[k]['elapsed_seconds'] for k in ('prepare','observe','annotate')),
         'audit_GNU_seconds':processes['audit']['elapsed_seconds'],
         'producer_plus_audit_GNU_seconds':sum(t['elapsed_seconds'] for t in processes.values()),
         'formal_producer_test_wrapper_seconds':formal_wall,'formal_audit_test_wrapper_seconds':own_wall,
         'formal_test_wrappers_seconds':formal_wall+own_wall,
         'storage':{'stage_payloads_unique_physical':size(payload),'study_and_audit_files_with_completed_logs':size(files),
                    'paths':sorted(rel(p) for p in files),'scope':'Two new study/audit directories and four completed process logs/timers before this supplement. Original caches and old research outputs excluded; physical inode deduplication prevents symlink double-counting.'},
         'scope':'This fixed cached diagnostic only. Formal tests remain separate; nested internal timers are not added. These numbers exclude earlier extraction/scoring/training and are not total research cost.',
         'inputs':{rel(p):sha(p) for p in [*markers,*logs,binding,formal_path,own_path,Path(__file__)]}}
    p=BASE/'edge_reliability_audit_cost_supplement.json';save(p,supplement)
    print(json.dumps({'binding_sha256':sha(binding),'supplement_sha256':sha(p),
          'producer_plus_audit_GNU_seconds':supplement['producer_plus_audit_GNU_seconds'],
          'formal_test_wrappers_seconds':formal_wall+own_wall,
          'payload_bytes':supplement['storage']['stage_payloads_unique_physical']['bytes']}))

if __name__=='__main__':main()
