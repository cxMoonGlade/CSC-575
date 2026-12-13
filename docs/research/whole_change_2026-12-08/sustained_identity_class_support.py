"""Read fixed feasibility vectors and report class and marginal coverage."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DEFAULT = ROOT / 'results/whole_change/sustained_identity_data_feasibility_final'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def relative(path):
    return str(Path(path).resolve().relative_to(ROOT))


def run(folder):
    start = time.perf_counter()
    path = folder / 'feasibility.json'
    original = json.loads(path.read_text())
    labels = original['class_order']
    roots = list(dict.fromkeys(label.split(':')[0] for label in labels))
    qualities = list(dict.fromkeys(label.split(':')[1] for label in labels))
    schemes = list(original['records'][0]['target_schemes'])
    def class_vector(rows, scheme):
        return np.sum([r['target_schemes'][scheme]['class_support_seconds'] for r in rows],axis=0) if rows else np.zeros(24)
    def report(rows, scheme):
        vector = class_vector(rows, scheme)
        group_vectors = [class_vector([r for r in rows if r['fit_group'] == g], scheme) for g in sorted({r['fit_group'] for r in rows})]
        root_ids = [[j for j, name in enumerate(labels) if name.split(':')[0] == root] for root in roots]
        quality_ids = [[j for j, name in enumerate(labels) if name.split(':')[1] == quality] for quality in qualities]
        def axis(names, indices):
            return [{'name': name, 'support_seconds': float(vector[index].sum()),
                     'positive_groups': sum(float(g[index].sum()) > 0 for g in group_vectors)} for name,index in zip(names,indices)]
        return {'records': len(rows), 'groups': len(group_vectors), 'support_seconds': float(vector.sum()),
                'classes': [{'label': label, 'support_seconds': float(vector[j]), 'positive_groups': sum(float(g[j]) > 0 for g in group_vectors)}for j,label in enumerate(labels)],
                'absent_classes': [label for j,label in enumerate(labels) if vector[j] == 0],
                'roots': axis(roots, root_ids), 'qualities': axis(qualities, quality_ids),
                'absent_roots': [r['name'] for r in axis(roots,root_ids) if r['support_seconds'] == 0],
                'absent_qualities': [r['name'] for r in axis(qualities,quality_ids) if r['support_seconds'] == 0]}
    scopes=[]
    for dataset in ['klangio','idmt','pooled']:
        pool=[r for r in original['records'] if dataset=='pooled' or r['dataset']==dataset]
        scopes.append({'dataset':dataset,'scope':'all_available','fold':None,'schemes':{scheme:report(pool,scheme) for scheme in schemes}})
        for fold in range(5):
            for kind in ['training','heldout']:
                selected=[r for r in pool if (r['fold']==fold)==(kind=='heldout')]
                scopes.append({'dataset':dataset,'scope':kind,'fold':fold,'schemes':{scheme:report(selected,scheme) for scheme in schemes}})
    absent_training=[]
    for row in scopes:
        if row['scope']=='training':
            absent_training.append({'dataset':row['dataset'],'fold':row['fold'],
                                    'absent_classes_by_scheme':{k:v['absent_classes'] for k,v in row['schemes'].items()},
                                    'absent_roots_by_scheme':{k:v['absent_roots'] for k,v in row['schemes'].items()},
                                    'absent_qualities_by_scheme':{k:v['absent_qualities'] for k,v in row['schemes'].items()}})
    label='A#:min'; j=labels.index(label)
    files=[{k:r[k] for k in ('id','dataset','fit_group','fold','channel','tempo')} | {
        'support_seconds_by_scheme':{scheme:r['target_schemes'][scheme]['class_support_seconds'][j] for scheme in schemes}}
        for r in original['records'] if any(r['target_schemes'][scheme]['class_support_seconds'][j]>0 for scheme in schemes)]
    output={'schema':'sustained_identity_class_support_v1','input':relative(path),'input_sha256':digest(path),
            'class_order':labels,'root_order':roots,'quality_order':qualities,'all_scopes':scopes,'training_absence_inventory':absent_training,
            'A_sharp_minor_all_supporting_files':files,
            'limits':['Marginal support does not prove a compositional head can generalize to an unseen root-quality combination.',
                      'No fold, label, target, selection or model changed; all three geometric target definitions are inherited unchanged.',
                      'The native-selected-frame scheme preserves event multiplicity, so its seconds are loss mass and not unique temporal coverage.']}
    dest=folder/'class_support.json'
    with dest.open('x')as stream:json.dump(output,stream,indent=2,sort_keys=True,allow_nan=False);stream.write('\n')
    with (folder/'class_support_run.json').open('x')as stream:
        json.dump({'status':'complete','script':relative(__file__),'script_sha256':digest(__file__),'input_sha256':digest(path),
                   'output_sha256':digest(dest),'internal_seconds_before_run_write':time.perf_counter()-start,
                   'scope':'Additional arithmetic regrouping of existing feasibility class vectors only; no features/fit/prediction.'},stream,indent=2);stream.write('\n')
    print(json.dumps({'scopes':len(scopes),'A_sharp_minor_files':len(files),'training_absence_inventory':absent_training}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder',type=Path,default=DEFAULT)
    run(parser.parse_args().folder.resolve())
