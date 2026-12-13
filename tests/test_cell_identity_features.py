"""Synthetic tests of the fixed representation, temporal means and barriers."""
from contextlib import contextmanager
import copy
import importlib.util
import json
from pathlib import Path
import random
import shutil
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
SPEC=importlib.util.spec_from_file_location('cell_identity_features_test',ROOT/'docs/research/whole_change_2026-12-08/cell_identity_features.py')
f=importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(f)


class Tensor:
    def __init__(self,value): self.value=np.asarray(value)
    @property
    def shape(self): return self.value.shape
    def detach(self): return self
    def to(self,*,device,copy):
        assert device=='cpu' and copy
        return Tensor(self.value.copy())
    def numpy(self): return self.value


class Layer:
    training=False
    def __init__(self): self._forward_pre_hooks={}
    def register_forward_pre_hook(self,hook):
        self._forward_pre_hooks[0]=hook
        return SimpleNamespace(remove=lambda:self._forward_pre_hooks.pop(0))
    def call(self,value):
        for hook in self._forward_pre_hooks.values():
            assert hook(self,(value,)) is None
        return value


class Model:
    training=False
    def __init__(self):
        self.layer=Layer()
        self.model=SimpleNamespace(chords_model=SimpleNamespace(gru=self.layer))
        self.weight=Tensor(np.array([1.,2.],np.float32))
        self.buffer=Tensor(np.array(0,np.int64))
    def modules(self): return [self,self.layer]
    def named_parameters(self): return iter([('weight',self.weight)])
    def named_buffers(self): return iter([('counter',self.buffer)])


def test_hook_is_read_only_owned_float32_copy_and_removed_after_exception():
    model=Model(); source=np.ones((1,1001,768),np.float32); tensor=Tensor(source)
    with f.capture_local_features(model)as saved:
        assert model.layer.call(tensor) is tensor
        assert np.array_equal(source,saved['batches'][0])
        source[0,0,0]=9
        assert saved['batches'][0][0,0,0]==1
        assert saved['hook_calls']==1
    assert not model.layer._forward_pre_hooks
    with pytest.raises(RuntimeError):
        with f.capture_local_features(model): raise RuntimeError('synthetic forward failure')
    assert not model.layer._forward_pre_hooks


@pytest.mark.parametrize('shape,dtype', [((2,1001,768),np.float32),((1,1000,768),np.float32),((1,1001,24),np.float32),((1,1001,768),np.float64)])
def test_hook_rejects_changed_layer_geometry_or_dtype(shape,dtype):
    model=Model()
    with pytest.raises(ValueError):
        with f.capture_local_features(model): model.layer.call(Tensor(np.zeros(shape,dtype)))
    assert not model.layer._forward_pre_hooks


def test_parameter_and_buffer_hash_covers_values_and_scalar_shape():
    model=Model(); original=f.model_state_hash(model)
    assert f.model_state_hash(model)==original
    model.buffer.value[...]=1
    assert f.model_state_hash(model)!=original
    model.buffer.value=np.array([0],np.int64)
    assert f.model_state_hash(model)!=original
    model.buffer.value=np.array(0,np.int64);model.weight.value[0]=3
    assert f.model_state_hash(model)!=original
    model.training=True
    with pytest.raises(ValueError): f.model_state_hash(model)


def test_piecewise_point_midpoint_right_and_full_cell_mean_without_normalization():
    clock=np.array([0.,.2,.4]); values=np.array([[2.,0.],[0.,4.],[3.,6.]])
    times=np.array([.05,.1,.35]); duration=.5
    points,ids=f.point_cells(clock,values,times,duration)
    assert ids.tolist()==[0,1,2]
    assert np.array_equal(points,values[ids])
    means=f.mean_cells(clock,values,times,duration,points)
    # .1.. .35 has .2s of second frame and .05s of the third.
    assert np.allclose(means,[[2,0],[.6,4.4],[3,6]],rtol=0,atol=1e-14)
    assert np.linalg.norm(means[1])>1


def test_zero_width_cell_retains_point_and_empty_events_preserve_shape():
    frame=np.array([0.,.2,.4]);values=np.array([[2.],[4.],[6.]])
    times=np.array([.1,.1,.4]);point,ids=f.point_cells(frame,values,times,.5)
    means=f.mean_cells(frame,values,times,.5,point)
    assert means[0,0]==point[0,0]==4
    assert f.mean_cells(frame,values,[],.5,np.empty((0,1))).shape==(0,1)
    with pytest.raises(ValueError):f.point_cells(frame,values,[.5],.5)
    with pytest.raises(ValueError):f.point_cells(frame,values,[.2,.1],.5)


@pytest.mark.parametrize('samples,segments,frames', [(1,1,1),(160000,1,1001),(160001,3,2000),(320000,3,2000),(320001,5,3000)])
def test_exact_old_deframe_and_sample_slice(samples,segments,frames):
    source=np.empty((segments,1001,768),np.float32)
    for i in range(segments):source[i]=np.arange(1001)[:,None]+i*10000
    raw,geometry=f.deframe_features(source,samples)
    if segments==1: oracle=source[0][:samples]
    else:
        pieces=[source[0,:750]]+[source[k,250:750]for k in range(1,segments-1)]+[source[-1,250:1000]]
        oracle=np.concatenate(pieces)[:samples]
    assert raw.shape==(frames,768) and np.array_equal(raw,oracle)
    assert int(geometry['padded_samples'])>=samples


def observation_fixture(times=(.01,.025)):
    duration=.04
    times=np.asarray(times,np.float64);indices=np.rint(times*100).astype(np.int64)
    clock=np.arange(4,dtype=float)/100
    raw=np.repeat(np.arange(640,dtype=np.float32)[:,None],768,axis=1)
    ptime=np.array([0.,.02,.04]);chroma=np.zeros((12,3));chroma[0,0]=1;chroma[2,1]=1;chroma[4,2]=1
    # Independent elementary interval overlaps form the original P fixture.
    pedges=[0.,.01,.03,.04];end=np.r_[times[1:],duration]
    means=[]
    for a,b in zip(times,end):
        if a==b: means.append(chroma[:,np.searchsorted(pedges[1:-1],a,side='right')])
        else: means.append(sum((max(0.,min(b,pedges[k+1])-max(a,pedges[k]))*chroma[:,k]for k in range(3)),np.zeros(12))/(b-a))
    means=np.asarray(means).reshape(-1,12)
    old=(f.chord_templates()@means.T).T
    native={'events':{'times':times,'indices':indices},'frames':{'times':clock},'evidence':{'projection':old}}
    return {'id':'synthetic','duration':duration,'event_count':len(times)},raw,native,{'times':ptime,'chroma':chroma,'duration':duration}


def test_observation_uses_fixed_point_and_cell_inputs_and_verifies_old_P():
    args=observation_fixture();arrays,meta=f.observe_record(*args)
    assert set(arrays)=={'times','indices','point','cell','cell_seconds','positive_cell_duration','projection_point_indices'}
    assert arrays['point'].shape==arrays['cell'].shape==(2,780)
    assert arrays['point'].dtype==arrays['cell'].dtype==np.float64
    assert np.array_equal(arrays['point'][:,:768],args[1][args[2]['events']['indices']])
    assert np.allclose(arrays['cell'][:,0],[5/3,3],rtol=0,atol=1e-14)
    assert arrays['projection_point_indices'].tolist()==[1,1]
    assert meta['original_P_verification']['max_abs_delta']<1e-12
    args[2]['evidence']['projection'][0,0]+=.01
    with pytest.raises(ValueError,match='not reproduced'):f.observe_record(*args)


def test_duplicate_native_indices_and_zero_width_events_survive():
    arrays,meta=f.observe_record(*observation_fixture((.011,.014,.025)))
    assert arrays['indices'].tolist()==[1,1,2] and meta['duplicate_native_frame_indices']==1
    assert np.array_equal(arrays['point'][0],arrays['point'][1])
    arrays,meta=f.observe_record(*observation_fixture((.01,.01,.025)))
    assert meta['zero_width_cells']==1 and np.array_equal(arrays['point'][0],arrays['cell'][0])
    assert arrays['positive_cell_duration'].tolist()==[False,True,True]
    arrays,meta=f.observe_record(*observation_fixture(()))
    assert arrays['point'].shape==(0,780) and meta['events']==0


def test_native_index_outside_original_crop_fails_instead_of_clipping():
    args=observation_fixture((.039,))
    assert args[2]['events']['indices'].tolist()==[4]
    with pytest.raises(ValueError,match='do not clip'):f.observe_record(*args)


def patch_roots(tmp_path,monkeypatch):
    monkeypatch.setattr(f,'ROOT',tmp_path)
    monkeypatch.setattr(f.prior,'ROOT',tmp_path)


def synthetic_observed_study(tmp_path,monkeypatch):
    patch_roots(tmp_path,monkeypatch)
    record,raw,native,p=observation_fixture()
    event_path=tmp_path/'old_events.npz';np.savez(event_path,**native['events'])
    record['native']={'events':'old_events.npz'}
    study=tmp_path/'study';study.mkdir()
    manifest={'records':[record],'processing_order':[record['id']]}
    f.save(study/'manifest.json',manifest)
    frozen={'inputs':{},'sources':{},'manifest_sha256':f.digest(study/'manifest.json')}
    f.save(study/'freeze.json',frozen)
    f.save(study/'feature_artifacts.json',{})
    extraction={'status':'complete','all_original_outputs_exact':True,'parameters_and_buffers_unchanged':True,
                'additional_forward_calls':0,'target_reference_contents_read':False,'freeze_sha256':f.digest(study/'freeze.json'),
                'artifacts_sha256':f.digest(study/'feature_artifacts.json')}
    f.save(study/'extraction_complete.json',extraction)
    output=study/'features'/record['id'];output.mkdir(parents=True);np.save(output/'raw.npy',raw)
    pp=tmp_path/'projection.npz';np.savez(pp,**p);record['projection']='projection.npz'
    monkeypatch.setattr(f,'check',lambda ignored:(manifest,frozen))
    monkeypatch.setattr(f,'completed_extraction',lambda ignored:(manifest,extraction))
    monkeypatch.setattr(f.prior,'load_native',lambda ignored:native)
    monkeypatch.setattr(f.prior,'validate_native',lambda *ignored:None)
    return study,manifest


def test_observation_completion_barrier_before_any_target_attachment(tmp_path,monkeypatch):
    study,manifest=synthetic_observed_study(tmp_path,monkeypatch)
    with pytest.raises(FileNotFoundError):f.completed_observations(study)
    f.observe(study)
    checked,marker=f.completed_observations(study)
    assert checked==manifest and marker['events']==2
    assert not marker['target_reference_contents_read']
    assert not marker['new_prediction_paths']
    with pytest.raises(FileExistsError):f.observe(study)


@pytest.mark.parametrize('mutation',['extra','missing','times','count','failure','feature_ledger'])
def test_observation_barrier_rejects_incomplete_or_wrong_record_arrays(tmp_path,monkeypatch,mutation):
    study,_=synthetic_observed_study(tmp_path,monkeypatch);f.observe(study)
    marker=f.read(study/'observations_complete.json')
    path=study/'observations/synthetic.npz'
    if mutation=='extra':f.save(study/'observations/extra.json',{})
    elif mutation=='missing':path.unlink()
    elif mutation=='times':
        with np.load(path)as z:values={k:z[k]for k in z.files}
        values['times'][0]+=.001
        np.savez(path,**values)
        marker['artifacts'][f.relative(path)]=f.digest(path)
    elif mutation=='count':marker['records'][0]['events']=1
    elif mutation=='failure':f.save(study/'observation_failure.json',{'status':'failed'})
    elif mutation=='feature_ledger':(study/'feature_artifacts.json').write_text('{"unexpected":"input"}')
    (study/'observations_complete.json').write_text(json.dumps(marker))
    with pytest.raises(ValueError):f.completed_observations(study)


@pytest.mark.parametrize('mutation',['status','source','failures','errors','sources_unchanged'])
def test_prepare_requires_passed_tests_for_current_sources(tmp_path,monkeypatch,mutation):
    patch_roots(tmp_path,monkeypatch)
    source=tmp_path/'source.py';source.write_text('value = 1\n')
    monkeypatch.setattr(f,'source_paths',lambda:[source])
    tests={'status':'passed','sources':{'source.py':f.digest(source)},'passed':1,
           'failures':0,'errors':0,'sources_unchanged':True}
    if mutation=='status':tests['status']='failed'
    elif mutation=='source':source.write_text('value = 2\n')
    elif mutation=='sources_unchanged':tests[mutation]=False
    else:tests[mutation]=1
    marker=tmp_path/'tests.json';f.save(marker,tests)
    study=tmp_path/'study'
    with pytest.raises(ValueError,match='passed pre-execution tests'):
        f.prepare(study,test_record=marker)
    assert not study.exists()


def extraction_fixture(tmp_path,monkeypatch,*,corrupt=None):
    patch_roots(tmp_path,monkeypatch)
    # Reuse only the earlier synthetic native-output writer, never real recordings.
    spec=importlib.util.spec_from_file_location('old_replay_fixture',ROOT/'tests/test_overlap_context_replay.py')
    old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
    record,captured=old.native_fixture(tmp_path,monkeypatch,empty=True)
    record['event_count']=0
    record['native_validation']=f.prior.validate_native(record,f.prior.load_native(record))
    model=Model();context=old.context()
    study=tmp_path/'study';study.mkdir()
    manifest={'records':[record],'processing_order':[record['id']],'external_context':context}
    f.save(study/'manifest.json',manifest)
    frozen={'inputs':{},'sources':{},'manifest_sha256':f.digest(study/'manifest.json')}
    f.save(study/'freeze.json',frozen)
    monkeypatch.setattr(f,'check',lambda ignored:(manifest,frozen))
    monkeypatch.setattr(f.prior.adapter,'load_model',lambda *args:(model,dict(context)))
    monkeypatch.setattr(f.prior.adapter,'warmup',lambda *args:0.)
    monkeypatch.setattr(f.importlib.metadata,'version',lambda name:'synthetic')
    librosa=ModuleType('librosa')
    librosa.load=lambda *args,**kwargs:(np.zeros(captured['actual_resampled_samples'],np.float32),16000)
    infer=ModuleType('klangio.modules.strumming_crnn.infer_utils')
    def forward(model,x,batch_size):
        assert batch_size==1
        model.layer.call(Tensor(np.full((1,1001,768),.125,np.float32)))
        return captured['segment_outputs']
    infer.forward=forward
    package=ModuleType('klangio.modules.strumming_crnn');package.infer_utils=infer
    for name,module in [('librosa',librosa),('klangio',ModuleType('klangio')),('klangio.modules',ModuleType('klangio.modules')),
                        ('klangio.modules.strumming_crnn',package),('klangio.modules.strumming_crnn.infer_utils',infer)]:
        monkeypatch.setitem(sys.modules,name,module)
    def predict(model,context,audio,output,threshold):
        assert threshold==.3
        waveform,rate=librosa.load(audio,sr=16000)
        result=infer.forward(model,np.zeros((1,160000)),batch_size=1)
        assert result is captured['segment_outputs'] and rate==16000
        output.mkdir(parents=True)
        for key,name in f.prior.FILES.items():shutil.copyfile(tmp_path/record['native'][key],output/name)
        if corrupt=='state':model.buffer.value[...]+=1
        if corrupt=='csv':(output/'prediction.csv').write_text('wrong original output\n')
        return f.read(output/'metadata.json')
    monkeypatch.setattr(f.prior.adapter,'predict_audio',predict)
    return study,model,infer,forward


def test_extraction_exact_outputs_feature_geometry_and_unmodified_model(tmp_path,monkeypatch):
    study,model,infer,forward=extraction_fixture(tmp_path,monkeypatch)
    state=f.model_state_hash(model)
    f.extract(study)
    manifest,marker=f.completed_extraction(study)
    assert marker['all_original_outputs_exact'] and marker['parameters_and_buffers_unchanged']
    assert marker['additional_forward_calls']==0 and not marker['target_reference_contents_read']
    assert model.layer._forward_pre_hooks=={} and infer.forward is forward
    assert f.model_state_hash(model)==state
    folder=study/'features'/manifest['records'][0]['id']
    assert np.load(folder/'segments.npy').shape==(1,1001,768)
    assert np.load(folder/'raw.npy').shape==(1001,768)
    assert np.all(np.load(folder/'raw.npy')==.125)
    with pytest.raises(FileExistsError):f.extract(study)


@pytest.mark.parametrize('corrupt',['state','csv'])
def test_extraction_stops_before_completion_on_state_or_baseline_failure(tmp_path,monkeypatch,corrupt):
    study,model,infer,forward=extraction_fixture(tmp_path,monkeypatch,corrupt=corrupt)
    with pytest.raises(ValueError):f.extract(study)
    assert (study/'features/failure.json').is_file()
    assert not (study/'extraction_complete.json').exists()
    assert model.layer._forward_pre_hooks=={} and infer.forward is forward


def test_preparation_inherits_all_groups_and_only_hash_binds_targets(tmp_path,monkeypatch):
    patch_roots(tmp_path,monkeypatch)
    old=tmp_path/'old';old.mkdir();n13=tmp_path/'n13';n13.mkdir()
    monkeypatch.setattr(f.prior,'N13',n13)
    records=[]
    for dataset,groups,members in [('klangio',81,2),('idmt',64,4)]:
        for k in range(groups):
            for member in range(members):
                records.append({'id':f'{dataset}_{k}_{member}','dataset':dataset,'source_group':f'group_{k}',
                                'event_count':1,'target':'opaque_target','reference':'opaque_reference',
                                'zero_reference_support_inherited':False})
    records[0]['event_count']=38567-417
    opaque={}
    for name in ['opaque_target','opaque_reference']:
        (tmp_path/name).write_bytes(b'not semantically readable JSON or NPZ')
        opaque[name]=f.digest(tmp_path/name)
    for row in records:
        row['target_sha256']=opaque['opaque_target'];row['reference_sha256']=opaque['opaque_reference']
    legacy={'records':[{**r,'role':'real_oof','fit_group':r['dataset']+':'+r['source_group'],'fold':j%5}for j,r in enumerate(records)]}
    f.save(n13/'manifest.json',legacy)
    order=sorted(r['id']for r in records);random.Random(20261208).shuffle(order)
    manifest={'records':records,'processing_order':order,'external_context':{},'historical_binding_limit':'synthetic'}
    f.save(old/'manifest.json',manifest)
    frozen={'inputs':{**opaque,'n13/manifest.json':f.digest(n13/'manifest.json')},'sources':{}}
    f.save(old/'freeze.json',frozen)
    f.save(old/'replay_complete.json',{'all_original_outputs_exact':True,'freeze_sha256':f.digest(old/'freeze.json'),
                                    'manifest_sha256':f.digest(old/'manifest.json')})
    monkeypatch.setattr(f.prior,'check',lambda ignored:(manifest,frozen))
    original_read=f.read
    def guarded(path):
        assert Path(path).name not in opaque
        return original_read(path)
    monkeypatch.setattr(f,'read',guarded)
    built,inputs=f.build_manifest(old)
    assert len(built['records'])==418 and len(built['groups'])==145
    assert [g['group']for g in built['groups']]==sorted(g['group']for g in built['groups'])
    assert built['original_torch_loader_seed']==0 and built['shuffle_seed']==20261208
    assert all('fold'not in row and 'legacy_fold'in row for row in built['records'])
    assert all(inputs[row['target']]==row['target_sha256']for row in built['records'])
