"""Check every source-group omission using the existing coverage vectors."""
import hashlib
import json
from pathlib import Path
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
FOLDER = ROOT / 'results/whole_change/sustained_identity_data_feasibility_final'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run():
    started = time.perf_counter()
    path = FOLDER / 'feasibility.json'
    existing = json.loads(path.read_text())
    labels, groups = existing['class_order'], existing['groups']
    schemes = list(groups[0]['schemes'])
    if len(groups) != 145 or len({g['group'] for g in groups}) != 145:
        raise ValueError('Need all original source groups')
    schemes_report = {}
    for scheme in schemes:
        matrix = np.array([g['schemes'][scheme]['class_support_seconds'] for g in groups])
        if matrix.shape != (145, 24) or not np.isfinite(matrix).all() or np.any(matrix < 0):
            raise ValueError('Invalid existing class coverage')
        coverage = [{'label': label, 'positive_source_groups': int(np.count_nonzero(matrix[:, j] > 0)),
                     'support_seconds': float(matrix[:, j].sum()),
                     'source_groups': [g['group'] for k, g in enumerate(groups) if matrix[k, j] > 0]}
                    for j, label in enumerate(labels)]
        omissions = []
        for k, group in enumerate(groups):
            keep = np.arange(145) != k
            training = matrix[keep].sum(axis=0)
            zero = [labels[j] for j in np.flatnonzero(training == 0)]
            omissions.append({'omitted_group': group['group'], 'remaining_groups': 144,
                              'training_class_support_seconds': training.tolist(), 'zero_training_classes': zero,
                              'heldout_supported_classes_absent_in_training': [labels[j] for j in range(24) if matrix[k, j] > 0 and training[j] == 0]})
        schemes_report[scheme] = {'class_coverage': coverage,
            'minimum_positive_source_groups_per_class': min(r['positive_source_groups'] for r in coverage),
            'single_source_group_classes': [r['label'] for r in coverage if r['positive_source_groups'] == 1],
            'omissions': omissions, 'all_145_omissions_preserve_all_24_training_classes': all(not row['zero_training_classes'] for row in omissions)}
    result = {'schema': 'sustained_identity_logo_coverage_v1', 'input_sha256': digest(path), 'schemes': schemes_report,
        'scope': 'Enumerated coverage feasibility only; no new fold chosen, old folds unchanged, no training or model selection.',
        'limits': ['Positive group support does not establish adequate sample size, independent performers, acoustic label validity, or generalization.',
                   'Sparse sampled-frame support preserves repeated native event indices as before; no new target geometry.',
                   'A feasible leave-one-source-group-out design would incur its own fitting and validation cost; none is measured by this coverage calculation.']}
    output = FOLDER / 'logo_coverage.json'
    with output.open('x') as stream: json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False); stream.write('\n')
    with (FOLDER / 'logo_coverage_run.json').open('x') as stream:
        json.dump({'status': 'complete', 'script_sha256': digest(__file__), 'input_sha256': digest(path), 'output_sha256': digest(output),
                   'internal_seconds_before_run_write': time.perf_counter()-started, 'omissions': 145, 'schemes': len(schemes),
                   'model_fits': 0, 'old_fold_changes': 0}, stream, indent=2); stream.write('\n')
    print(json.dumps({scheme: {k: v for k, v in report.items() if k not in ['class_coverage','omissions']} for scheme, report in schemes_report.items()}))


if __name__ == '__main__':
    run()
