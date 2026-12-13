"""Post-exit binding and bounded cost/storage ledger for the fixed sequence study."""
import hashlib
import json
import os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];BASE=ROOT/'results/whole_change';HERE=Path(__file__).resolve().parent

def sha(p):
    with Path(p).open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text())
def rel(p):return str(Path(p).resolve().relative_to(ROOT))
def save(p,value):
    with Path(p).open('x') as stream:json.dump(value,stream,indent=2,sort_keys=True,allow_nan=False);stream.write('\n')
def timer(p):
    output={}
    for line in Path(p).read_text().splitlines():
        k,v=line.split('=',1);output[k]=int(v) if k in ('exit_status','max_rss_kib') else float(v)
    assert output['exit_status']==0;return output

def main():
    study=BASE/'structured_sequence';conditional=BASE/'structured_sequence_audit';audit=BASE/'structured_sequence_output_audit'
    run=read(audit/'run.json');assert run['status']=='passed' and read(conditional/'run.json')['status']=='passed'
    freeze=read(study/'freeze.json');own_tests=HERE/'structured_sequence_output_audit_pre_execution_tests.json'
    process=timer(BASE/'structured_sequence_output_audit_time.txt')
    upstream=[conditional/'run.json',conditional/'input_hashes.json',BASE/'structured_sequence_audit_process_binding.json',BASE/'structured_sequence_producer_process_binding.json',BASE/'structured_sequence_environment_binding.json',BASE/'structured_sequence_full_output_prerequisites.json',study/'freeze.json',study/'manifest.json']
    upstream.extend(study/(name+'_complete.json') for name in ('observation','target','prediction','evaluation','full_output'))
    paths=[Path(__file__),HERE/'structured_sequence_output_audit.py',ROOT/'tests/test_structured_sequence_output_audit.py',own_tests,audit/'run.json',BASE/'structured_sequence_output_audit_time.txt',BASE/'structured_sequence_output_audit.log',*upstream]
    paths.extend(ROOT/p for p in run['artifacts']);paths.extend(ROOT/p for p in read(own_tests)['artifacts'])
    binding=BASE/'structured_sequence_output_audit_process_binding.json'
    save(binding,dict(status='passed',run_sha256=sha(audit/'run.json'),study_freeze_sha256=sha(study/'freeze.json'),process=process,
        artifacts={rel(p):sha(p) for p in paths},scope='Completed independent full-output audit and its exact upstream conditional audit, prerequisites and stage generations. No score recomputation.'))
    stages={name:timer(BASE/('structured_sequence_'+name+'_time.txt')) for name in ('prepare','observe','attach','fit','evaluate','audit','full_output','output_audit')}
    formal_paths=[ROOT/next(iter(freeze['test_record'])),HERE/'structured_sequence_audit_pre_execution_tests.json',own_tests]
    formal=[read(p) for p in formal_paths];assert all(d['status']=='passed' for d in formal)
    formal_seconds=[formal[0]['process_wall_seconds'],formal[1]['process_wall_seconds'],formal[2]['wall_seconds']]
    marker_paths=[study/(name+'_complete.json') for name in ('observation','target','prediction','evaluation','full_output')]
    payload={Path(ROOT/p).resolve() for marker in marker_paths for p in read(marker)['artifacts']}
    files=set()
    for folder in (study,conditional,audit):
        for current,_,names in os.walk(folder,followlinks=True):files.update((Path(current)/name).resolve() for name in names)
    logs={BASE/('structured_sequence_'+stage+suffix) for stage in stages for suffix in ('.log','_time.txt')};files.update(logs)
    def physical(paths):
        values={}
        for p in paths:
            stat=p.stat();values[stat.st_dev,stat.st_ino]=stat.st_size
        return dict(files=len(values),bytes=sum(values.values()))
    supplement=dict(status='complete',source_sha256=sha(__file__),run_sha256=sha(audit/'run.json'),process_binding_sha256=sha(binding),processes=stages,
        conditional_producer_GNU_seconds=sum(stages[k]['elapsed_seconds'] for k in ('prepare','observe','attach','fit','evaluate')),
        conditional_audit_GNU_seconds=stages['audit']['elapsed_seconds'],full_output_GNU_seconds=stages['full_output']['elapsed_seconds'],full_output_audit_GNU_seconds=stages['output_audit']['elapsed_seconds'],
        total_new_producer_and_audits_GNU_seconds=sum(d['elapsed_seconds'] for d in stages.values()),
        formal_test_wrappers_seconds_separate=sum(formal_seconds),formal_test_wrapper_seconds=dict(zip(('producer','conditional_audit','full_output_audit'),formal_seconds)),
        storage=dict(stage_payloads_unique_physical=physical(payload),study_and_two_audit_directories_with_logs=physical(files),paths=sorted(rel(p) for p in files),scope='Five marker-bound stage payloads; broader storage includes the three new directories plus eight completed log/timer pairs. Old cached inputs, external source/test files and this supplement excluded; inode deduplication prevents aliases being counted twice.'),
        scope='This fixed cached sequence study, both independent audits and gated full-output evaluation only. Formal tests separate; nested JIT/fit/validation/hash timers are not added. Earlier extraction, earlier research and unmeasured ledger assembly are excluded.',
        inputs={rel(p):sha(p) for p in [*marker_paths,*logs,*formal_paths,*upstream,binding,Path(__file__)]})
    dest=BASE/'structured_sequence_output_audit_cost_supplement.json';save(dest,supplement)
    print(json.dumps(dict(binding_sha256=sha(binding),supplement_sha256=sha(dest),total_seconds=supplement['total_new_producer_and_audits_GNU_seconds'],formal_seconds=supplement['formal_test_wrappers_seconds_separate'],payload_bytes=supplement['storage']['stage_payloads_unique_physical']['bytes'])))

if __name__=='__main__':main()
