"""Freeze original material, capture fixed local features, and form event inputs."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import hashlib
import importlib.metadata
import json
from pathlib import Path
import random
import shutil
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import overlap_context_replay as prior
from chordrec.model import chord_templates

DEFAULT = ROOT / 'results/whole_change/cell_identity'
OLD = prior.DEFAULT
PROTOCOL = HERE / 'cell_identity_protocol.md'
F_DIM, P_DIM, INPUT_DIM = 768, 12, 780
P_ATOL = 1e-12
SEED = 20261208
relative, digest, read, save, verify = prior.relative, prior.digest, prior.read_json, prior.save, prior.verify


def frame_edges(times, duration):
    times = np.asarray(times, np.float64)
    if (times.ndim != 1 or not len(times) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0)
            or not np.isfinite(duration) or duration <= 0 or times[0] < 0 or times[-1] > duration):
        raise ValueError('Invalid original frame clock')
    edges = np.r_[0., (times[:-1] + times[1:]) / 2, float(duration)]
    if np.any(np.diff(edges) <= 0):
        raise ValueError('Frame cells must have positive duration')
    return edges


def validate_event_times(times, duration):
    values = np.asarray(times, np.float64)
    if (values.ndim != 1 or not np.isfinite(values).all() or not np.isfinite(duration) or duration <= 0
            or np.any(np.diff(values) < 0) or np.any(values < 0) or np.any(values >= duration)):
        raise ValueError('Expected original nondecreasing event times inside duration')
    return values


def point_cells(frame_times, values, times, duration):
    """Read a piecewise-constant frame cell; a shared midpoint belongs right."""
    times = validate_event_times(times, duration)
    edges = frame_edges(frame_times, duration)
    values = np.asarray(values)
    if values.ndim != 2 or len(values) != len(edges) - 1 or not np.isfinite(values).all():
        raise ValueError('Frame vectors and clock differ')
    indices = np.searchsorted(edges[1:-1], times, side='right')
    return np.asarray(values[indices], np.float64), indices


def mean_cells(frame_times, values, times, duration, zero_width_point):
    """Integrate fixed frame cells; zero-width events retain their point value."""
    times = validate_event_times(times, duration)
    edges = frame_edges(frame_times, duration)
    values = np.asarray(values, np.float64)
    fallback = np.asarray(zero_width_point, np.float64)
    if (values.ndim != 2 or len(values) != len(edges)-1 or not np.isfinite(values).all()
            or fallback.shape != (len(times), values.shape[1]) or not np.isfinite(fallback).all()):
        raise ValueError('Invalid frame or zero-width vectors')
    if not len(times):
        return np.empty((0, values.shape[1]), np.float64)
    ends = np.r_[times[1:], duration]
    widths = ends - times
    # This is the same integral convention as frozen projection_cells.
    cumulative = np.c_[np.zeros(values.shape[1]), np.cumsum(values.T * np.diff(edges), axis=1)]
    integrated = np.array([np.interp(ends, edges, row) - np.interp(times, edges, row) for row in cumulative]).T
    return np.divide(integrated, widths[:, None], out=fallback.copy(), where=widths[:, None] > 0)


def deframe_features(segments, actual_samples):
    values = np.asarray(segments)
    geometry = prior.segment_geometry(actual_samples)
    if values.dtype != np.float32 or values.shape != (*geometry['retained_mask'].shape, F_DIM) or not np.isfinite(values).all():
        raise ValueError('Expected finite original segment-by-1001-by-768 float32 features')
    # Preserve the original adapter's sample-count slice after frame deframing.
    return values[geometry['retained_mask']][:actual_samples], geometry


@contextmanager
def capture_local_features(loaded_model):
    """Copy the sole fixed GRU input without replacing it or changing outputs."""
    layer = loaded_model.model.chords_model.gru
    if any(module.training for module in loaded_model.modules()):
        raise ValueError('The original model must remain in eval mode')
    if layer._forward_pre_hooks:
        raise ValueError('Unexpected pre-existing hook on the fixed layer')
    capture = {'batches': [], 'hook_calls': 0, 'device_copy_seconds_nested': 0., 'numpy_copy_seconds_nested': 0.}
    def hook(module, args):
        if module is not layer or len(args) != 1 or tuple(args[0].shape) != (1, 1001, F_DIM):
            raise ValueError('Unexpected fixed GRU input')
        tick = time.perf_counter()
        copied = args[0].detach().to(device='cpu', copy=True)
        capture['device_copy_seconds_nested'] += time.perf_counter()-tick
        tick = time.perf_counter()
        values = np.array(copied.numpy(), copy=True, order='C')
        if values.dtype != np.float32 or not np.isfinite(values).all():
            raise ValueError('Fixed GRU input must be finite float32')
        capture['batches'].append(values)
        capture['hook_calls'] += 1
        capture['numpy_copy_seconds_nested'] += time.perf_counter()-tick
        return None
    handle = layer.register_forward_pre_hook(hook)
    try:
        yield capture
    finally:
        handle.remove()


def model_state_hash(model):
    """Hash parameters and buffers, including names, shapes and dtypes."""
    if any(module.training for module in model.modules()):
        raise ValueError('Training mode changed')
    value = hashlib.sha256()
    total = 0
    entries = []
    for kind, iterator in (('parameter', model.named_parameters()), ('buffer', model.named_buffers())):
        for name, tensor in sorted(iterator):
            array = np.array(tensor.detach().to(device='cpu', copy=True).numpy(), copy=True, order='C')
            if array.dtype.kind in 'fc' and not np.isfinite(array).all():
                raise ValueError('Nonfinite model state')
            header = json.dumps([kind, name, str(array.dtype), list(array.shape)], separators=(',', ':')).encode()
            value.update(len(header).to_bytes(8, 'little'))
            value.update(header)
            value.update(array.tobytes())
            total += array.nbytes
            entries.append([kind, name, str(array.dtype), list(array.shape)])
    return {'sha256': value.hexdigest(), 'bytes': total, 'entries': entries}


def observe_record(record, raw_features, native, projection):
    times = validate_event_times(native['events']['times'], record['duration'])
    indices = np.asarray(native['events']['indices'])
    frame_times = np.asarray(native['frames']['times'], np.float64)
    raw = np.asarray(raw_features)
    if (len(times) != record['event_count'] or indices.shape != times.shape or indices.dtype.kind not in 'iu'
            or raw.dtype != np.float32 or raw.ndim != 2 or raw.shape[1] != F_DIM
            or not np.isfinite(raw).all() or len(frame_times) > len(raw)
            or not np.array_equal(frame_times, np.arange(len(frame_times), dtype=float) / prior.FPS)
            or np.any(frame_times >= record['duration'])
            or not np.array_equal(indices, np.rint(times * prior.FPS).astype(int))
            or np.any(indices >= len(frame_times)) or np.any(indices < 0)):
        raise ValueError('Native point index or original feature geometry differs; do not clip')
    p_times, chroma = np.asarray(projection['times'], float), np.asarray(projection['chroma'])
    if float(projection['duration']) != record['duration'] or chroma.shape != (P_DIM, len(p_times)):
        raise ValueError('Original projected-chroma source differs')
    f_point = np.asarray(raw[indices], np.float64)
    p_point, p_indices = point_cells(p_times, chroma.T, times, record['duration'])
    f_cell = mean_cells(frame_times, raw[:len(frame_times)], times, record['duration'], f_point)
    p_cell = mean_cells(p_times, chroma.T, times, record['duration'], p_point)
    reconstructed = (chord_templates() @ p_cell.T).T
    expected = np.asarray(native['evidence']['projection'])
    if expected.shape != (len(times), 24) or not np.isfinite(expected).all():
        raise ValueError('Invalid original event P')
    delta = float(np.max(np.abs(reconstructed-expected))) if expected.size else 0.
    if not np.allclose(reconstructed, expected, rtol=0, atol=P_ATOL):
        raise ValueError('Original event P is not reproduced by the fixed chroma mean')
    widths = np.r_[times[1:], record['duration']] - times if len(times) else np.empty(0)
    arrays = {'times': times, 'indices': indices, 'point': np.c_[f_point, p_point], 'cell': np.c_[f_cell, p_cell],
              'cell_seconds': widths, 'positive_cell_duration': widths > 0, 'projection_point_indices': p_indices}
    meta = {'id': record['id'], 'events': len(times), 'input_columns': {'F': [0,F_DIM], 'P': [F_DIM, INPUT_DIM]},
            'point_and_cell_dtype': 'float64', 'zero_width_cells': int(np.count_nonzero(widths == 0)),
            'zero_width_rule': 'Retain the original point vector; target mass is zero, never divide by zero.',
            'duplicate_native_frame_indices': len(indices)-len(set(indices.tolist())),
            'original_P_verification': {'atol': P_ATOL, 'rtol': 0., 'max_abs_delta': delta, 'exact_equal': bool(np.array_equal(reconstructed, expected))},
            'no_mean_normalization': True, 'no_new_prediction_path': True, 'target_reference_contents_read': False}
    return arrays, meta


def source_paths():
    return [Path(__file__), ROOT/'tests/test_cell_identity_features.py', PROTOCOL,
            HERE/'cell_identity_head.py', ROOT/'tests/test_cell_identity_head.py',
            ROOT/'tests/test_cell_identity_head_independent.py',
            HERE/'cell_identity_study.py', ROOT/'tests/test_cell_identity_study.py',
            HERE/'overlap_context_replay.py', ROOT/'tests/test_overlap_context_replay.py',
            HERE/'grouped_identity.py', HERE/'anchor_temporal.py', HERE/'identity_pair_diagnostic.py',
            HERE.parent/'whole_change_2026-12-06/third_state_exposed.py',
            *sorted((ROOT/'chordrec').glob('*.py'))]


def build_manifest(old_study=OLD):
    started = time.perf_counter()
    old_study = Path(old_study).resolve()
    old, frozen = prior.check(old_study)
    complete = read(old_study/'replay_complete.json')
    if (not complete['all_original_outputs_exact'] or complete['freeze_sha256'] != digest(old_study/'freeze.json')
            or complete['manifest_sha256'] != digest(old_study/'manifest.json')):
        raise ValueError('The original replay is not complete')
    inputs = {**frozen['inputs'], **frozen['sources']}
    for path in (old_study/'manifest.json', old_study/'freeze.json', old_study/'replay_complete.json'):
        inputs[relative(path)] = digest(path)
    legacy_path = prior.N13/'manifest.json'
    if digest(legacy_path) != inputs[relative(legacy_path)]:
        raise ValueError('Inherited grouping changed')
    legacy = {r['id']:r for r in read(legacy_path)['records'] if r['role']=='real_oof'}
    records = []
    for original in old['records']:
        row = dict(original)
        row.update(fit_group=row['dataset']+':'+row['source_group'], legacy_fold=legacy[row['id']]['fold'])
        for key in ('target','reference'):
            if inputs[row[key]] != row[key+'_sha256']:
                raise ValueError('Target/reference bytes are not bound')
        if row['fit_group'] != legacy[row['id']]['fit_group']:
            raise ValueError('Canonical source grouping differs')
        records.append(row)
    groups = [{'group':name,'dataset':name.split(':')[0], 'members':sorted(r['id']for r in records if r['fit_group']==name)}
              for name in sorted({r['fit_group']for r in records})]
    order = sorted(r['id']for r in records)
    random.Random(SEED).shuffle(order)
    if (len(records)!=418 or len(groups)!=145 or sum(r['event_count']for r in records)!=38567
            or Counter(r['dataset']for r in records)!={'klangio':162,'idmt':256} or order!=old['processing_order']):
        raise ValueError('Original full natural inventory changed')
    return {'schema':'cell_identity_manifest_v1','records':records,'groups':groups,'processing_order':order,
            'external_context':old['external_context'],'shuffle_seed':SEED,'original_torch_loader_seed':0,
            'counts':{'records':418,'groups':145,'events':38567,'zero_reference_support_inherited':26},
            'historical_binding_limit':old['historical_binding_limit'],
            'input_schema':{'point':[None,780],'cell':[None,780],'F_columns':[0,768],'P_columns':[768,780]},
            'legacy_folds_used_for_new_training':False,'target_reference_contents_read':False,
            'build_internal_seconds':time.perf_counter()-started}, inputs


def prepare(study=DEFAULT, *, test_record=None):
    study = Path(study).resolve()
    if study.exists():
        raise FileExistsError('Preserve prior attempts')
    if test_record is None or not Path(test_record).is_file():
        raise ValueError('Provide the completed pre-execution test record')
    sources = {relative(p):digest(p)for p in source_paths()}
    tests = read(test_record)
    if (tests.get('status') != 'passed' or tests.get('sources') != sources
            or not isinstance(tests.get('passed'), int) or tests['passed'] <= 0
            or tests.get('failures') != 0 or tests.get('errors') != 0
            or tests.get('sources_unchanged') is not True):
        raise ValueError('Require passed pre-execution tests bound to all current sources')
    manifest, inputs = build_manifest()
    inputs[relative(test_record)] = digest(test_record)
    study.mkdir(parents=True)
    save(study/'manifest.json',manifest)
    for name in sources:
        destination=study/'source_snapshot'/name
        destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(ROOT/name,destination)
    save(study/'freeze.json',{'schema':'cell_identity_freeze_v1','sources':sources,'inputs':inputs,
         'manifest_sha256':digest(study/'manifest.json'),'test_record':relative(test_record),
         'versions':{name:importlib.metadata.version(name)for name in ('numpy','scipy','mir_eval','threadpoolctl')},
         'target_reference_contents_read':False,'representation':'loaded_model.model.chords_model.gru input,768 dimensions',
         'original_P_atol':P_ATOL,'original_P_rtol':0.,'python':sys.version})
    return manifest,read(study/'freeze.json')


def check(study=DEFAULT):
    study=Path(study).resolve()
    frozen,manifest=read(study/'freeze.json'),read(study/'manifest.json')
    if (frozen['schema']!='cell_identity_freeze_v1' or manifest['schema']!='cell_identity_manifest_v1'
            or digest(study/'manifest.json')!=frozen['manifest_sha256'] or frozen['target_reference_contents_read']):
        raise ValueError('Invalid cell identity freeze')
    verify(frozen['sources']); verify(frozen['inputs'])
    for name,expected in frozen['sources'].items():
        if digest(study/'source_snapshot'/name)!=expected:
            raise ValueError('Source snapshot changed')
    records=manifest['records']
    if (len(records)!=418 or len({r['id']for r in records})!=418 or len(manifest['groups'])!=145
            or sorted(manifest['processing_order'])!=sorted(r['id']for r in records)):
        raise ValueError('Incomplete fixed material')
    for record in records:
        for key in ('target','reference'):
            if frozen['inputs'].get(record[key])!=record[key+'_sha256']:
                raise ValueError('Unbound later target attachment input')
    return manifest,frozen


def extract(study=DEFAULT):
    started=time.perf_counter()
    study=Path(study).resolve()
    manifest,frozen=check(study)
    validation_seconds=time.perf_counter()-started
    folder=study/'features'
    folder.mkdir()
    current,completed=None,[]
    try:
        expected=manifest['external_context']
        tick=time.perf_counter()
        model,context=prior.adapter.load_model(expected['source_path'],expected['checkpoint_path'],expected['device'],expected['cpu_threads'])
        load_seconds=time.perf_counter()-tick
        for key in prior.CONTEXT_KEYS:
            if json.loads(json.dumps(context[key]))!=expected[key]:
                raise ValueError('Original loaded-model context changed: '+key)
        tick=time.perf_counter()
        original_state=model_state_hash(model)
        initial_state_seconds=time.perf_counter()-tick
        warmup_seconds=prior.adapter.warmup(model,context)
        tick=time.perf_counter()
        if model_state_hash(model)!=original_state:
            raise ValueError('Warmup changed parameters or buffers')
        warmup_state_seconds=time.perf_counter()-tick
        import librosa
        from klangio.modules.strumming_crnn import infer_utils
        save(folder/'context.json',{**context,'versions':{k:importlib.metadata.version(k)for k in ('numpy','torch','librosa','soundfile','torchlibrosa','soxr')},
             'pre_validation_seconds':validation_seconds,'model_loading_outer_seconds':load_seconds,
             'warmup_seconds':warmup_seconds,'initial_state_hash_seconds':initial_state_seconds,
             'post_warmup_state_hash_seconds':warmup_state_seconds,'initial_model_state':original_state,
             'shuffle_seed':SEED,'original_torch_loader_seed':0})
        by_id={r['id']:r for r in manifest['records']}
        for ordinal,current in enumerate(manifest['processing_order']):
            record=by_id[current]
            destination=folder/current
            tick=time.perf_counter()
            with prior.capture_original(librosa,infer_utils) as captured, capture_local_features(model) as local:
                metadata=prior.adapter.predict_audio(model,context,ROOT/record['audio'],destination/'adapter',threshold=.3)
            adapter_seconds=time.perf_counter()-tick
            tick=time.perf_counter()
            geometry,reproduction=prior.compare_replay(record,destination/'adapter',captured)
            compare_seconds=time.perf_counter()-tick
            if local['hook_calls']!=captured['model_batch_calls'] or local['hook_calls']!=len(geometry['segment_starts_samples']):
                raise ValueError('Hook calls differ from original segment forward calls')
            tick=time.perf_counter()
            segments=np.concatenate(local.pop('batches'),axis=0)
            raw,rebuilt_geometry=deframe_features(segments,captured['actual_resampled_samples'])
            for key in geometry:
                prior.exact(geometry[key],rebuilt_geometry[key],'local geometry:'+key)
            if raw.shape!=(metadata['raw_frames'],F_DIM):
                raise ValueError('Original raw output and local-feature clocks differ')
            deframe_seconds=time.perf_counter()-tick
            tick=time.perf_counter()
            state=model_state_hash(model)
            if state!=original_state:
                raise ValueError('Extraction changed model parameters or buffers')
            state_hash_seconds=time.perf_counter()-tick
            tick=time.perf_counter()
            np.save(destination/'segments.npy',segments,allow_pickle=False)
            np.save(destination/'raw.npy',raw,allow_pickle=False)
            np.savez(destination/'geometry.npz',**geometry)
            export_seconds=time.perf_counter()-tick
            reproduction.update(id=current,processing_index=ordinal,segment_count=len(segments),feature_dimension=F_DIM,
                raw_feature_frames=len(raw),cropped_feature_frames=metadata['retained_frames'],
                actual_resampled_samples=captured['actual_resampled_samples'],padded_samples=int(geometry['padded_samples']),
                hook_calls=local['hook_calls'],model_batch_calls=captured['model_batch_calls'],additional_forward_calls=0,
                forward_batch_size=1,
                model_state_sha256=state['sha256'],parameters_and_buffers_unchanged=True,
                target_reference_contents_read=False,
                feature_payload_bytes=segments.nbytes+raw.nbytes,
                costs={'adapter_outer_seconds':adapter_seconds,'comparison_seconds':compare_seconds,
                    'local_deframe_seconds':deframe_seconds,'model_state_hash_seconds':state_hash_seconds,
                    'feature_export_seconds':export_seconds,
                    'device_copy_seconds_nested':local['device_copy_seconds_nested'],
                    'numpy_copy_seconds_nested':local['numpy_copy_seconds_nested'],
                    'original_capture_seconds_nested':captured['capture_seconds_nested'],
                    'audio_loading_resampling_seconds_nested':metadata['audio_loading_resampling_seconds'],
                    'enframe_seconds_nested':metadata['enframe_seconds'],
                    'network_spectrogram_and_local_hook_seconds_nested':metadata['network_including_spectrogram_seconds'],
                    'postprocessing_seconds_nested':metadata['postprocessing_seconds'],
                    'adapter_hash_native_io_residual_seconds':adapter_seconds-metadata['audio_to_intervals_seconds']},
                cost_scope='Hook copies are inside original network/adapter time. Model load/warmup, state hashing, comparison, deframing and feature export are separate. All are inside whole-process wall; do not add nested phases again.')
            save(destination/'reproduction.json',reproduction)
            completed.append(current)
            del segments,raw,captured,local,geometry,rebuilt_geometry
            print(json.dumps({'completed':len(completed),'total':len(manifest['records']),'id':current,'exact':True}),flush=True)
        tick=time.perf_counter()
        verify(frozen['inputs']); verify(frozen['sources'])
        if model_state_hash(model)!=original_state:
            raise ValueError('Final model state changed')
        post_validation_seconds=time.perf_counter()-tick
        tick=time.perf_counter()
        artifacts={relative(p):digest(p)for p in sorted(folder.rglob('*'))if p.is_file()}
        hashing_seconds=time.perf_counter()-tick
        save(study/'feature_artifacts.json',artifacts)
        save(study/'extraction_complete.json',{'schema':'cell_identity_extraction_complete_v1','status':'complete',
            'records':completed,'all_original_outputs_exact':True,'parameters_and_buffers_unchanged':True,
            'additional_forward_calls':0,'target_reference_contents_read':False,
            'model_state_sha256':original_state['sha256'],'freeze_sha256':digest(study/'freeze.json'),
            'manifest_sha256':frozen['manifest_sha256'],'artifacts_sha256':digest(study/'feature_artifacts.json'),
            'post_validation_seconds':post_validation_seconds,'output_hash_seconds':hashing_seconds,
            'feature_output_bytes':sum(p.stat().st_size for p in folder.rglob('*')if p.is_file()),
            'internal_seconds_before_marker_write':time.perf_counter()-started,
            'cost_scope':'Original model replay plus fixed-feature capture only; external GNU time includes startup/final publication.'})
    except Exception as error:
        save(folder/'failure.json',{'status':'failed','current_id':current,'completed_records':completed,
             'exception':type(error).__name__,'message':str(error),'target_reference_contents_read':False,
             'internal_seconds_before_failure_write':time.perf_counter()-started})
        raise


def completed_extraction(study=DEFAULT):
    study=Path(study).resolve()
    manifest,frozen=check(study)
    marker=read(study/'extraction_complete.json')
    if ((study/'features/failure.json').exists() or marker['schema']!='cell_identity_extraction_complete_v1'
            or marker['status']!='complete' or marker['records']!=manifest['processing_order']
            or not marker['all_original_outputs_exact'] or not marker['parameters_and_buffers_unchanged']
            or marker['additional_forward_calls']!=0 or marker['target_reference_contents_read']
            or marker['freeze_sha256']!=digest(study/'freeze.json') or marker['manifest_sha256']!=frozen['manifest_sha256']
            or marker['artifacts_sha256']!=digest(study/'feature_artifacts.json')):
        raise ValueError('Require complete unchanged-model exact reproduction')
    expected={relative(study/'features/context.json')}
    for row in manifest['records']:
        folder=study/'features'/row['id']
        expected.update(relative(folder/'adapter'/name)for name in prior.FILES.values())
        expected.update(relative(folder/name)for name in ('segments.npy','raw.npy','geometry.npz','reproduction.json'))
    actual={relative(p)for p in (study/'features').rglob('*')if p.is_file()}
    artifacts=read(study/'feature_artifacts.json')
    if set(artifacts)!=expected or actual!=expected:
        raise ValueError('Fixed feature artifact inventory differs')
    verify(artifacts)
    for row in manifest['records']:
        folder=study/'features'/row['id']
        reproduction=read(folder/'reproduction.json')
        if (reproduction['id']!=row['id'] or not reproduction['all_original_outputs_exact']
                or not reproduction['parameters_and_buffers_unchanged']
                or reproduction['model_state_sha256']!=marker['model_state_sha256']
                or reproduction['target_reference_contents_read'] or reproduction['additional_forward_calls']!=0
                or reproduction['hook_calls']!=reproduction['model_batch_calls']
                or reproduction['hook_calls']!=reproduction['segment_count']):
            raise ValueError('Per-record reproduction barrier differs')
        geometry=prior.segment_geometry(reproduction['actual_resampled_samples'])
        segments=np.load(folder/'segments.npy',mmap_mode='r',allow_pickle=False)
        raw=np.load(folder/'raw.npy',mmap_mode='r',allow_pickle=False)
        expected_raw=min(int(reproduction['actual_resampled_samples']),int(geometry['retained_mask'].sum()))
        if (segments.dtype!=np.float32 or segments.shape!=(*geometry['retained_mask'].shape,F_DIM)
                or raw.dtype!=np.float32 or raw.shape!=(expected_raw,F_DIM)
                or reproduction['raw_feature_frames']!=expected_raw
                or reproduction['cropped_feature_frames']!=row['native_validation']['frames']):
            raise ValueError('Saved feature header/record geometry differs')
    return manifest,marker


def observe(study=DEFAULT):
    started=time.perf_counter()
    study=Path(study).resolve()
    manifest,extraction=completed_extraction(study)
    pre_validation_seconds=time.perf_counter()-started
    folder=study/'observations'
    folder.mkdir()
    current,records,costs=None,[],[]
    try:
        for record in manifest['records']:
            current=record['id']
            tick=time.perf_counter()
            native=prior.load_native(record)
            prior.validate_native(record,native)
            raw=np.load(study/'features'/current/'raw.npy',mmap_mode='r',allow_pickle=False)
            with np.load(ROOT/record['projection'],allow_pickle=False)as data:
                projection={key:data[key]for key in ('times','chroma','duration')}
            load_seconds=time.perf_counter()-tick
            tick=time.perf_counter()
            arrays,meta=observe_record(record,raw,native,projection)
            computation_seconds=time.perf_counter()-tick
            tick=time.perf_counter()
            np.savez(folder/(current+'.npz'),**arrays)
            save(folder/(current+'.json'),meta)
            costs.append({'id':current,'loading_and_native_validation_seconds':load_seconds,
                          'fixed_integration_seconds':computation_seconds,'output_write_seconds':time.perf_counter()-tick})
            records.append({'id':current,'events':len(arrays['times']),'zero_width_cells':meta['zero_width_cells'],
                            'original_P_max_abs_delta':meta['original_P_verification']['max_abs_delta']})
            del raw,native,projection,arrays,meta
        tick=time.perf_counter()
        frozen=read(study/'freeze.json')
        verify(frozen['sources']); verify(frozen['inputs'])
        verify(read(study/'feature_artifacts.json'))
        post_validation_seconds=time.perf_counter()-tick
        tick=time.perf_counter()
        artifacts={relative(p):digest(p)for p in sorted(folder.iterdir())if p.is_file()}
        hashing_seconds=time.perf_counter()-tick
        save(study/'observations_complete.json',{'schema':'cell_identity_observations_complete_v1','status':'complete','records':records,
             'events':sum(r['events']for r in records),'zero_width_cells':sum(r['zero_width_cells']for r in records),
             'freeze_sha256':digest(study/'freeze.json'),'manifest_sha256':digest(study/'manifest.json'),
             'extraction_complete_sha256':digest(study/'extraction_complete.json'),'artifacts':artifacts,
             'target_reference_contents_read':False,'new_prediction_paths':False,'costs':costs,
             'pre_validation_seconds_nested':pre_validation_seconds,'post_validation_seconds_nested':post_validation_seconds,
             'output_hash_seconds_nested':hashing_seconds,'output_bytes':sum(p.stat().st_size for p in folder.iterdir()if p.is_file()),
             'internal_seconds_before_marker_write':time.perf_counter()-started})
    except Exception as error:
        save(study/'observation_failure.json',{'status':'failed','current_id':current,'completed_records':[r['id']for r in records],
             'exception':type(error).__name__,'message':str(error),'target_reference_contents_read':False,
             'internal_seconds_before_failure_write':time.perf_counter()-started})
        raise


def completed_observations(study=DEFAULT):
    study=Path(study).resolve()
    manifest,frozen=check(study)
    extraction=read(study/'extraction_complete.json')
    marker=read(study/'observations_complete.json')
    if ((study/'observation_failure.json').exists() or (study/'features/failure.json').exists()
            or marker['schema']!='cell_identity_observations_complete_v1' or marker['status']!='complete'
            or marker['freeze_sha256']!=digest(study/'freeze.json') or marker['manifest_sha256']!=frozen['manifest_sha256']
            or marker['extraction_complete_sha256']!=digest(study/'extraction_complete.json')
            or marker['target_reference_contents_read'] or marker['new_prediction_paths']
            or extraction['status']!='complete' or not extraction['all_original_outputs_exact']
            or not extraction['parameters_and_buffers_unchanged'] or extraction['additional_forward_calls']!=0
            or extraction['target_reference_contents_read'] or extraction['freeze_sha256']!=marker['freeze_sha256']):
        raise ValueError('All acoustic observations must precede target attachment')
    if extraction['artifacts_sha256'] != digest(study/'feature_artifacts.json'):
        raise ValueError('Feature provenance inventory changed after observation')
    expected={relative(study/'observations'/(r['id']+extension))for r in manifest['records']for extension in ('.npz','.json')}
    actual={relative(p)for p in (study/'observations').rglob('*')if p.is_file()}
    if set(marker['artifacts'])!=expected or actual!=expected:
        raise ValueError('Observation files differ from fixed inventory')
    verify(marker['artifacts'])
    if [r['id']for r in marker['records']]!=[r['id']for r in manifest['records']]:
        raise ValueError('Observation completion index differs')
    if marker['events']!=sum(r['event_count']for r in manifest['records']):
        raise ValueError('Original event denominator differs')
    widths_total=0
    for record,summary in zip(manifest['records'],marker['records']):
        meta=read(study/'observations'/(record['id']+'.json'))
        if meta['id']!=record['id'] or meta['events']!=record['event_count'] or summary['events']!=record['event_count']:
            raise ValueError('Per-record observation identity or count differs')
        consistency=meta['original_P_verification']
        if (meta['target_reference_contents_read'] or not meta['no_new_prediction_path']
                or consistency['atol']!=P_ATOL or consistency['rtol']!=0
                or not 0<=consistency['max_abs_delta']<=P_ATOL):
            raise ValueError('Saved observation scope or original P consistency changed')
        with np.load(study/'observations'/(record['id']+'.npz'),allow_pickle=False)as data:
            if set(data.files)!={'times','indices','point','cell','cell_seconds','positive_cell_duration','projection_point_indices'}:
                raise ValueError('Observation array keys differ')
            times=validate_event_times(data['times'],record['duration'])
            if len(times)!=record['event_count'] or not np.array_equal(data['indices'],np.rint(times*prior.FPS).astype(int)):
                raise ValueError('Observation clock/index differs')
            with np.load(ROOT/record['native']['events'],allow_pickle=False)as original:
                prior.exact(data['times'],original['times'],'saved observation event times')
                prior.exact(data['indices'],original['indices'],'saved observation event indices')
            for key in ('point','cell'):
                if data[key].dtype!=np.float64 or data[key].shape!=(len(times),INPUT_DIM) or not np.isfinite(data[key]).all():
                    raise ValueError('Invalid saved input matrix')
            widths=np.r_[times[1:],record['duration']]-times if len(times)else np.empty(0)
            if not np.array_equal(data['cell_seconds'],widths) or not np.array_equal(data['positive_cell_duration'],widths>0):
                raise ValueError('Saved complete event cells differ')
            zeros=int(np.count_nonzero(widths==0))
            if meta['zero_width_cells']!=zeros or summary['zero_width_cells']!=zeros:
                raise ValueError('Zero-width event coverage differs')
            widths_total+=zeros
    if widths_total!=marker['zero_width_cells']:
        raise ValueError('Zero-width total differs')
    return manifest,marker


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('prepare','check','extract','extraction_complete','observe','complete'))
    parser.add_argument('--study',type=Path,default=DEFAULT)
    parser.add_argument('--test-record',type=Path)
    args=parser.parse_args()
    if args.stage=='prepare':
        prepare(args.study,test_record=args.test_record)
    else:
        {'check':check,'extract':extract,'extraction_complete':completed_extraction,'observe':observe,'complete':completed_observations}[args.stage](args.study)


if __name__=='__main__':
    main()
