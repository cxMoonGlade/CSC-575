"""Bind completed processes and count n21 output bytes without symlink duplication."""
from pathlib import Path
import hashlib
import json
import os

ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
BASE=ROOT/'results/whole_change'

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def rel(path):return str(Path(path).resolve().relative_to(ROOT))
def read(path):return json.loads(Path(path).read_text())
def save(path,value):
    with Path(path).open('x') as f:json.dump(value,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
def timer(path):
    values={}
    for line in Path(path).read_text().splitlines():
        if '=' in line:
            key,value=line.split('=',1);values[key]=int(value) if key in ('exit_status','max_rss_kib') else float(value)
    return values

def main():
    r1=BASE/'action_evidence';r2=BASE/'action_evidence_r2';audit=BASE/'action_evidence_audit_r2';failure=BASE/'action_evidence_failure_audit'
    r1freeze=read(r1/'freeze.json');r2freeze=read(r2/'freeze.json');run=read(audit/'run.json')
    assert run['status']=='passed'
    tests=HERE/'action_evidence_audit_r2_pre_execution_tests.json'
    development=HERE/'action_evidence_audit_r2_test_development.json'
    completed_paths=[Path(__file__),HERE/'action_evidence_audit_r2.py',ROOT/'tests/test_action_evidence_audit_r2.py',
                     tests,development,audit/'run.json',BASE/'action_evidence_audit_r2.log',BASE/'action_evidence_audit_r2_time.txt']
    completed_paths.extend(ROOT/p for p in run['artifacts'])
    own=timer(BASE/'action_evidence_audit_r2_time.txt');assert own['exit_status']==0
    process={'status':'passed','scope':'Post-exit binding; no scores, models or evaluation recomputed.',
             'run_sha256':sha(audit/'run.json'),'process':own,
             'artifacts':{rel(p):sha(p) for p in completed_paths},
             'artifact_bytes':{rel(p):p.stat().st_size for p in completed_paths}}
    binding=BASE/'action_evidence_audit_r2_process_binding.json'
    preserved=read(binding)
    assert preserved['status']=='passed' and preserved['run_sha256']==sha(audit/'run.json')
    assert all(sha(ROOT/p)==v for p,v in preserved['artifacts'].items())
    stages={}
    for prefix,stage in [('action_evidence','prepare'),('action_evidence','fit_predict'),
                         ('action_evidence_r2','prepare'),('action_evidence_r2','fit_predict'),('action_evidence_r2','evaluate')]:
        path=BASE/(prefix+'_'+stage+'_time.txt');stages[prefix+'/'+stage]=timer(path)
    audits={prefix:timer(BASE/(prefix+'_time.txt')) for prefix in ('action_evidence_failure_audit','action_evidence_audit_r2')}
    test_paths=[ROOT/r1freeze['test_record'],ROOT/r2freeze['test_record'],HERE/'action_evidence_failure_audit_pre_execution_tests.json',tests]
    test_records={rel(p):{'sha256':sha(p),'wall_seconds':read(p)['elapsed_seconds' if 'elapsed_seconds' in read(p) else 'wall_seconds']} for p in test_paths}
    markers=[r1/'observations_complete.json',r1/'targets_complete.json',r1/'fit_failure.json',r2/'prediction_complete.json',r2/'evaluation_complete.json']
    payloads={Path(ROOT/name).resolve() for p in markers for name in read(p)['artifacts']}
    def physical_size(paths):
        unique={}
        for p in paths:
            stat=p.stat();key=(stat.st_dev,stat.st_ino)
            unique[key]=stat.st_size
        return {'physical_files':len(unique),'bytes':sum(unique.values())}
    files=set()
    for folder in (r1,r2,failure,audit):
        for current,_,names in os.walk(folder,followlinks=True):
            files.update((Path(current)/name).resolve() for name in names)
    logs={BASE/(prefix+suffix) for prefix in ['action_evidence_prepare','action_evidence_fit_predict','action_evidence_r2_prepare',
          'action_evidence_r2_fit_predict','action_evidence_r2_evaluate','action_evidence_failure_audit','action_evidence_audit_r2'] for suffix in ('.log','_time.txt')}
    files.update(logs)
    producer=sum(t['elapsed_seconds'] for t in stages.values());audit_wall=sum(t['elapsed_seconds'] for t in audits.values())
    formal=sum(t['wall_seconds'] for t in test_records.values())
    supplement={'status':'complete','source_sha256':sha(__file__),'run_sha256':sha(audit/'run.json'),
        'process_binding_sha256':sha(binding),'producer_processes':stages,'audit_processes':audits,
        'producer_GNU_seconds_including_R1_failure':producer,'audits_GNU_seconds':audit_wall,
        'producer_and_audit_GNU_seconds':producer+audit_wall,'formal_test_records':test_records,
        'formal_test_wrapper_seconds':formal,
        'cost_assembly_failure':{'path':rel(BASE/'action_evidence_audit_r2_supplement_failure.json'),'sha256':sha(BASE/'action_evidence_audit_r2_supplement_failure.json')},
        'preserved_development_test':{'path':rel(development),'sha256':sha(development),**read(development)},
        'storage':{'stage_payloads_once':physical_size(payloads),'study_and_audit_files_with_logs':physical_size(files),
                   'counted_paths':sorted(rel(p) for p in files),
                   'scope':'Four study/audit directories plus seven completed process logs/timers, measured before this supplement; copied snapshots count as distinct physical files, reused symlinks count once. Original source/tests and older research inputs are excluded.'},
        'scope':'Recorded n21 producer and audit processes including the failed attempt. Formal tests are separate; internal phase timers are nested and not added. This is not total research cost or elapsed workflow time.'}
    supplement['input_hashes']={rel(p):sha(p) for p in [*markers,*test_paths,*logs,binding,BASE/'action_evidence_audit_r2_supplement_failure.json',HERE/'action_evidence_audit_r2_supplement.py',Path(__file__)]}
    save(BASE/'action_evidence_audit_r2_cost_supplement.json',supplement)
    print(json.dumps({'process_binding_sha256':sha(binding),'cost_supplement_sha256':sha(BASE/'action_evidence_audit_r2_cost_supplement.json'),
        'producer_and_audit_GNU_seconds':producer+audit_wall,'formal_test_wrapper_seconds':formal,'storage':{k:v for k,v in supplement['storage'].items() if k not in ('counted_paths','scope')}}))

if __name__=='__main__':main()
