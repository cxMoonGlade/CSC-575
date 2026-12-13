"""Build course-report ML tables from completed, verified local summaries."""
from __future__ import annotations
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/'docs/course_completion_2026-12-09'
INITIAL='results/strumming_comparison'
SEQUENCE='results/whole_change/structured_sequence'
METHODS=('joint_model','E_sequence','E_P_sequence')
INPUTS={}


def require(condition,message):
    if not condition:raise ValueError(message)


def sha(data):return hashlib.sha256(data).hexdigest()

def data(path,expected=None):
    value=(ROOT/path).read_bytes();digest=sha(value)
    require(expected is None or digest==expected,'Bound input bytes: '+path)
    INPUTS[path]=digest
    return value


def document(path,expected=None):return json.loads(data(path,expected))

def csv_rows(path):return list(csv.DictReader(data(path).decode('utf-8').splitlines()))

def one(rows,**selector):
    selected=[(i,r) for i,r in enumerate(rows) if all(r.get(k)==v for k,v in selector.items())]
    require(len(selected)==1,'Unique source row: '+str(selector));return selected[0]


def near(a,b,message,atol=1e-9):require(math.isfinite(float(a)) and math.isfinite(float(b)) and math.isclose(float(a),float(b),rel_tol=0,abs_tol=atol),message)

def compare(actual,expected,message,atol=1e-9):
    if isinstance(expected,dict):
        require(isinstance(actual,dict) and actual.keys()==expected.keys(),message+' keys')
        for k,v in expected.items():compare(actual[k],v,message+'.'+k,atol)
    elif isinstance(expected,list):
        require(isinstance(actual,list) and len(actual)==len(expected),message+' length')
        for i,(a,b) in enumerate(zip(actual,expected)):compare(a,b,message+f'[{i}]',atol)
    elif isinstance(expected,float):near(actual,expected,message,atol)
    else:require(actual==expected,message)


def source(path,selector,key,scale=1):return dict(path=path,row=selector,key=key,scale=scale)


def initial_results():
    verification=document(INITIAL+'/confirmation/verification.json')
    reproduction=document(INITIAL+'/reproduction_check.json')
    frozen=document(INITIAL+'/confirmation_freeze.json',verification['freeze_sha256'])
    require(reproduction['status']=='passed' and reproduction['freeze_sha256']==verification['freeze_sha256']
            and reproduction['maximum_numeric_difference']==0,'Passed frozen initial reproduction')
    require(verification['recordings']==8 and verification['audio_files']==16 and verification['summary_rows_checked']==30,'Initial reserved scope')
    require(frozen['frame_penalty']==frozen['librosa_event_penalty']==frozen['joint_event_penalty']==8.,'Shared frozen Viterbi penalty')
    paths={k:INITIAL+'/confirmation/'+v for k,v in dict(base='summary.csv',hybrid='hybrid_summary.csv').items()}
    summaries={k:csv_rows(p) for k,p in paths.items()}
    per={k:document(INITIAL+'/confirmation/'+v) for k,v in dict(base='per_recording.json',hybrid='hybrid_per_recording.json').items()}
    specifications=[('base','projection_viterbi','Frame Viterbi'),('hybrid','librosa_shared','Simple onset + Viterbi'),
                    ('hybrid','joint_shared','Learned onset + Viterbi'),('base','joint_model','Joint network')]
    results=[];identities=None
    for family,method,label in specifications:
        selector=dict(method=method,channel='pooled');_,row=one(summaries[family],**selector)
        _,verified=one(verification['summary_checks'],method=('hybrid_' if family=='hybrid' else '')+method,channel='pooled')
        records=[r for r in per[family] if r['method']==method];keys={(r['recording'],r['channel']) for r in records}
        require(len(records)==len(keys)==16 and len({r for r,c in keys})==8,'Eight paired performances per method')
        require(all({c for r,c in keys if r==recording}=={'phone','line'} for recording in {r for r,c in keys}),'Paired channel membership')
        if identities is None:identities=keys
        require(keys==identities,'Identical files across all four initial methods')
        for field in ('scoreable_seconds','correct_seconds','stable_seconds','stable_switches','change_matches','change_reference_count'):
            near(sum(r[field] for r in records),row[field],'Initial recording-to-summary '+field)
            near(row[field],verified[field],'Initial independently verified '+field)
        near(row['duration_accuracy'],float(row['correct_seconds'])/float(row['scoreable_seconds']),'Initial pooled duration accuracy')
        near(row['duration_accuracy'],verified['duration_accuracy'],'Initial verified accuracy')
        require(int(row['audio_files'])==16 and int(row['change_reference_count'])==292,'Initial common denominators')
        if family=='hybrid':require(float(row['penalty'])==8.,'Same Viterbi penalty')
        results.append(dict(method=method,label=label,duration_accuracy=float(row['duration_accuracy']),accuracy_percent=100*float(row['duration_accuracy']),
                            stable_switches=int(row['stable_switches']),correct_labelled_changes=int(row['change_matches']),reference_changes=292,
                            source_keys=dict(accuracy_percent=source(paths[family],selector,'duration_accuracy',100),
                                             stable_switches=source(paths[family],selector,'stable_switches'),
                                             correct_labelled_changes=source(paths[family],selector,'change_matches'))))
    return dict(scope='Initial reserved comparison, before later exploratory reuse.',performances=8,audio_files=16,channels=['phone','line'],
                recording_ids=sorted({r for r,c in identities}),scoreable_seconds=float(one(summaries['base'],method='joint_model',channel='pooled')[1]['scoreable_seconds']),
                reference_changes=292,shared_viterbi_penalty=8.,checkpoint_exposure=frozen['independence'],rows=results,
                checks=dict(all_four_methods_same_paired_files=True,stored_verification_summaries_match=True,record_totals_match=True,fresh_cache_reproduction_passed=True))


def audited_sequence():
    audits={};ledgers={}
    for name in ('structured_sequence_audit','structured_sequence_output_audit'):
        process_path='results/whole_change/'+name+'_process_binding.json';process=document(process_path)
        run_path='results/whole_change/'+name+'/run.json';run=document(run_path,process['run_sha256'])
        require(process['status']==run['status']=='passed','Completed sequence audit '+name)
        ledger_path='results/whole_change/'+name+'/input_hashes.json';ledgers[name]=document(ledger_path,run['artifacts'][ledger_path]);audits[name]=run
    first=audits['structured_sequence_audit'];second=audits['structured_sequence_output_audit']
    require(second['conditional_audit_run_sha256']==INPUTS['results/whole_change/structured_sequence_audit/run.json']
            and first['study_freeze_sha256']==second['study_freeze_sha256'],'Same audited sequence generation')
    document(SEQUENCE+'/freeze.json',first['study_freeze_sha256'])
    manifest=document(SEQUENCE+'/manifest.json',first['manifest_sha256']);ledger=ledgers['structured_sequence_output_audit']
    full_path=SEQUENCE+'/full_output/summary.json';full=document(full_path,ledger[full_path])
    recomputed_path='results/whole_change/structured_sequence_output_audit/recomputed_summary.json'
    compare(full,document(recomputed_path,second['artifacts'][recomputed_path]),'Independent full-output summary')
    conditional_path=SEQUENCE+'/evaluation/summary.json';conditional=document(conditional_path,ledgers['structured_sequence_audit'][conditional_path])
    cp='results/whole_change/structured_sequence_audit/summary.json';compare(conditional,document(cp,first['artifacts'][cp]),'Independent conditional summary',1e-8)
    prediction=document(SEQUENCE+'/prediction_complete.json',first['prediction_complete_sha256'])
    evaluation=document(SEQUENCE+'/evaluation_complete.json',first['evaluation_complete_sha256'])
    complete=document(SEQUENCE+'/full_output_complete.json',ledger[SEQUENCE+'/full_output_complete.json'])
    require(prediction['fits']==10 and prediction['output_paths']==836 and evaluation['primary_passes'] is True
            and complete['records']==418 and complete['method_rows']==1254,'Completed sequence scope')
    require(all(m['status']=='complete' and m['freeze_sha256']==first['study_freeze_sha256'] for m in (prediction,evaluation,complete)),'Complete sequence markers')
    require(complete['prediction_complete_sha256']==first['prediction_complete_sha256'] and complete['evaluation_complete_sha256']==first['evaluation_complete_sha256'],'Full-output generation linkage')
    records=manifest['records'];groups=manifest['groups']
    require(len(records)==len({r['id'] for r in records})==418 and len(groups)==145,'All natural files/groups retained')
    require(Counter(r['dataset'] for r in records)=={'klangio':162,'idmt':256} and Counter(g['dataset'] for g in groups)=={'klangio':81,'idmt':64},'Separate natural datasets')
    require(first['counts']['zero_full_support_records']==26 and first['counts']['zero_groups']==6 and second['exact_baseline_assignments'],'Audited zero-support and original-match counts')
    names={'joint_model':'Original E','E_sequence':'E sequence','E_P_sequence':'E+P sequence'};rows=[];nll=[]
    for dataset,files,count in [('klangio',162,81),('idmt',256,64)]:
        for method in METHODS:
            selector=dict(level='dataset',name=dataset,method=method);index,row=one(full['rows'],**selector)
            require(row['records']==files and row['groups']==count,'Dataset-method denominators')
            members=[r for r in full['rows'] if r['level']=='source_group' and r['name'].startswith(dataset+':') and r['method']==method]
            require(len(members)==count and sum(r['records'] for r in members)==files,'All source groups contribute')
            for field in ('correct_seconds','scoreable_seconds','stable_switches','labelled_identity_lost','timing_identity_lost','zero_support_records'):
                near(sum(r[field] for r in members),row[field],'Source-group totals: '+field)
            near(row['duration_accuracy'],row['correct_seconds']/row['scoreable_seconds'],'Sequence duration accuracy')
            rows.append(dict(dataset=dataset,method=method,label=names[method],audio_files=files,source_groups=count,
                             duration_accuracy=row['duration_accuracy'],accuracy_percent=100*row['duration_accuracy'],stable_switches=row['stable_switches'],
                             lost_labelled_ids=row['labelled_identity_lost'],lost_timing_ids=row['timing_identity_lost'],correct_seconds_delta=row['correct_seconds_delta'],
                             source_keys={dest:source(full_path,selector,'rows/'+str(index)+'/'+key,scale) for dest,key,scale in
                                          [('accuracy_percent','duration_accuracy',100),('stable_switches','stable_switches',1),('lost_labelled_ids','labelled_identity_lost',1),('lost_timing_ids','timing_identity_lost',1)]}))
        index,row=one(conditional['datasets'],dataset=dataset)
        require(row['valid_groups']==(81 if dataset=='klangio' else 58) and row['passes'] and all(o['delta'] < -1e-9 for o in row['omissions']),'Conditional loss and complete omission check')
        nll.append(dict(dataset=dataset,valid_groups=row['valid_groups'],base=row['loss']['E_sequence'],joint=row['loss']['E_P_sequence'],joint_minus_base=row['delta'],
                        all_single_group_omissions_pass=True,source_keys={k:dict(path=conditional_path,key=f'datasets/{index}/'+key) for k,key in
                            [('base','loss/E_sequence'),('joint','loss/E_P_sequence'),('joint_minus_base','delta'),('valid_groups','valid_groups')]}))
    require(full['complete_goal_by_method']==second['complete_goal_by_method']=={'E_sequence':False,'E_P_sequence':False},'Negative complete-output result retained')
    return dict(scope='Exploratory five-fold comparison on previously examined natural recordings; source groups define the folds.',audio_files=418,source_groups=145,
                zero_full_support_files=26,zero_loss_groups=6,fit_count=10,output_paths=836,rows=rows,conditional_nll=nll,
                conditional_nll_definition='Unregularized expected product-q block NLL per positive-support native cell, averaged equally over valid source groups.',
                complete_goal_by_method=full['complete_goal_by_method'],checks=dict(both_independent_audits_passed=True,same_frozen_generation=True,full_and_conditional_summaries_reproduced=True,
                    dataset_totals_match_source_group_totals=True,zero_support_retained=True,original_match_assignments_exact=True))


def comparison_tex(initial):
    lines=[r'% Generated by make_ml_tables.py; source keys and hashes are in core_evidence.json.',r'\begin{table}[t]',r'\centering\small',r'\setlength{\tabcolsep}{3pt}',
           r'\begin{tabular}{@{}lrrr@{}}',r'\toprule',r'Method & Acc. (\%) & Switches & Matches\\',r'\midrule']
    for r in initial['rows']:lines.append(f"{r['label']} & {r['accuracy_percent']:.2f} & {r['stable_switches']} & {r['correct_labelled_changes']}\\\\")
    lines.extend([r'\bottomrule',r'\end{tabular}',
        r'\caption{Initial reserved comparison on eight performances with paired phone and pickup recordings (16 files). Accuracy is duration-weighted. Switches occur within stable reference intervals; matches require correct ordered labels within 100\,ms (292 reference changes). Viterbi variants share $\lambda=8$.}',r'\label{tab:ml-comparison}',r'\end{table}',''])
    return '\n'.join(lines)


def sequence_tex(sequence):
    lines=[r'% Generated by make_ml_tables.py; source keys and hashes are in core_evidence.json.',r'\begin{table}[t]',r'\centering\small',r'\setlength{\tabcolsep}{4pt}',
           r'\begin{tabular}{@{}lrrr@{}}',r'\toprule',r'Method & Acc. (\%) & Switches & Lost L/T\\']
    for dataset,label in [('klangio','Klangio: 162 files, 81 groups'),('idmt','IDMT: 256 files, 64 groups')]:
        lines.extend([r'\midrule',r'\multicolumn{4}{l}{'+label+r'}\\'])
        for r in sequence['rows']:
            if r['dataset']==dataset:lines.append(f"{r['label']} & {r['accuracy_percent']:.2f} & {r['stable_switches']:,} & {r['lost_labelled_ids']}/{r['lost_timing_ids']}\\\\")
    lines.extend([r'\bottomrule',r'\end{tabular}',
        r'\caption{Sequence comparison on all 418 previously examined natural recordings. Accuracy is duration-weighted; switches occur in stable reference regions. Lost L/T counts originally matched labelled/timing reference IDs that are no longer matched. Sequence predictions use five folds grouped by source.}',r'\label{tab:ml-sequence}',r'\end{table}',''])
    return '\n'.join(lines)


def encoded(value):return json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n'


def outputs():
    INPUTS.clear();initial=initial_results();sequence=audited_sequence()
    evidence=dict(schema='course_ml_evidence_v1',initial_comparison=initial,sequence_comparison=sequence,source_sha256=dict(sorted(INPUTS.items())),
                  terminology=dict(accuracy='Correct supported chord duration divided by supported reference duration.',stable_switches='Predicted changes inside constant-reference intervals after 100-ms trimming at both ends.',
                                   correct_labelled_changes='One-to-one reference matches with the same ordered chord pair within 100 ms.',lost_labelled_timing_ids='Previously matched reference identities absent from the new match set, without cancellation by new matches.'),
                  scope_boundary='The initial reserved set was later reused in exploratory work and belongs to the larger natural-data scope. The two tables are not independent replications; no accuracy difference is pooled across their samples.')
    texts={ROOT/'report/ml_comparison_results.tex':comparison_tex(initial),ROOT/'report/ml_sequence_results.tex':sequence_tex(sequence),DEST/'core_evidence.json':encoded(evidence)}
    checks=dict(status='passed',generator=dict(path='report/make_ml_tables.py',sha256=sha(Path(__file__).read_bytes())),
                generated_artifacts={str(p.relative_to(ROOT)):sha(t.encode()) for p,t in texts.items()},source_files_checked=len(INPUTS),
                assertions=dict(initial=initial['checks'],sequence=sequence['checks'],scope_separation=True,deterministic_rendering=True,no_new_training_inference_or_prediction=True),
                numerical_checks=dict(continuous_total_absolute_tolerance=1e-9,conditional_audit_absolute_tolerance=1e-8,integer_counts_exact=True,relative_tolerance=0),
                language_audit=dict(overall_observation='Read the two generated captions, labels and numerical tables in full. They identify the sample scope and metric meanings without claiming a successful preservation method.',
                    location_rows=[dict(location='ml_comparison_results.tex, caption',original='Initial reserved comparison',issue_type='Scope qualification',evidence='Eight reserved performances were used at the time of the comparison; prior checkpoint exposure is retained in core_evidence.json and must remain in the report text.',priority='low',normal_academic_expression='Yes; this is a bounded description of the project split.',action='retain',revision='Keep the caption; describe checkpoint exposure in the surrounding report.'),
                                   dict(location='ml_sequence_results.tex, caption',original='Lost L/T',issue_type='Metric definition',evidence='Counts are lost original reference IDs, not net changes after new matches.',priority='low',normal_academic_expression='Yes; the compact header is defined in its caption.',action='retain',revision='Retain the definition and all negative full-output results.')],
                    recommendations=['Keep the two sample scopes separate in the prose.','Use the conditional NLL values only with their positive-cell and valid-group denominator.'],
                    overview_citations='Not applicable to these source-specific table descriptions; no literature overview claim is introduced.',
                    authorship_boundary='Writing features do not establish whether text was generated by AI.'))
    texts[DEST/'core_evidence_checks.json']=encoded(checks)
    return texts


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--check',action='store_true',help='Verify existing generated files without rewriting them.');args=parser.parse_args()
    result=outputs()
    for path,text in result.items():
        if args.check:require(path.exists() and path.read_text()==text,'Deterministic generated artifact: '+str(path))
        else:path.parent.mkdir(parents=True,exist_ok=True);path.write_text(text)
    print(('Verified' if args.check else 'Wrote')+' four deterministic ML table/evidence files from completed summaries.')


if __name__=='__main__':main()
