"""Synthetic geometry and persisted-observation checks for the independent audit."""
import importlib.util
import json
from pathlib import Path
import shutil

import numpy as np
import pytest

PATH = Path(__file__).resolve().parents[1]/"docs/research/whole_change_2026-12-08/cell_identity_observation_audit.py"
SPEC = importlib.util.spec_from_file_location("cell_identity_observation_audit_tests", PATH)
a = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(a)


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.mark.parametrize("samples,count,frames", [(1,1,1),(160000,1,1001),(160001,3,2000),(320001,5,3000)])
def test_independent_deframe_preserves_endpoint_and_sample_slice(samples, count, frames):
    segments = np.empty((count,1001,768), np.float32)
    for i in range(count):
        segments[i] = (i*10000+np.arange(1001))[:,None]
    raw, geometry = a.rebuild_deframe(segments, samples)
    assert raw.shape == (frames,768)
    assert raw[0,0] == 0
    if count > 1:
        assert raw[749,0] == 749 and raw[750,0] == 10250
        assert raw[-1,0] == (count-1)*10000+999
        assert not geometry["retained_mask"][:,1000].any()
    elif samples == 160000:
        assert raw[-1,0] == 1000


def test_direct_integral_uses_entire_cell_tail_and_midpoint_right_tie():
    clock = np.array([0.,.2,.4]); x = np.array([[2.,0.],[0.,4.],[3.,6.]])
    points, means, ids, bound = a.midpoint_integral(clock,x,[.05,.1,.35],.5)
    assert ids.tolist() == [0,1,2]
    assert np.array_equal(points,x[ids])
    assert np.allclose(means,[[2,0],[.6,4.4],[3,6]],rtol=0,atol=1e-14)
    assert np.all(bound >= 1e-10)
    with pytest.raises(ValueError,match="roundoff"):
        a.check_integral(means+.01,means,bound,"changed means")


def test_zero_width_has_point_value_and_empty_has_two_dimensional_shape():
    _, means, ids, _ = a.midpoint_integral([0.,.2,.4],[[2.],[4.],[6.]],[.1,.1,.4],.5)
    assert ids.tolist() == [1,1,2] and means[0,0] == 4
    points, means, ids, bound = a.midpoint_integral([0.,.2],[[1.],[2.]],[],.4)
    assert points.shape == means.shape == bound.shape == (0,1)
    assert ids.shape == (0,)


def test_normalized_reference_merges_same_label_without_losing_mixed_gap_or_prefix():
    reference = [[0,.25,"C:maj"],[.25,.75,"C:maj"],[.75,1.,"D:min"],
                 [1.,1.25,"N"],[1.5,2.,"D:min"]]
    target, support = a.target_integral([.5,1.,1.75],reference,2.)
    expected = np.zeros((3,24)); expected[0,0] = .25; expected[0,14] = .25
    expected[1,14] = .25; expected[2,14] = .25
    assert np.array_equal(target,expected)
    assert support == {"event_support_seconds":1.,"prefix_seconds":.5,"prefix_support_seconds":.5,
                       "full_support_seconds":1.5,"zero_support_cells":0,"mixed_cells":1}
    empty, info = a.target_integral([.5,1.],[],2.)
    assert not empty.any() and info["zero_support_cells"] == 2


def test_timer_requires_real_declared_fields_and_preserves_exit_failure(tmp_path):
    path = tmp_path/"time.txt"
    path.write_text("elapsed_seconds=2.31\nuser_seconds=1.20\nsystem_seconds=.30\nmax_rss_kib=104\nexit_status=0\n")
    assert a.parse_timer(path)["elapsed_seconds"] == 2.31
    path.write_text(path.read_text().replace("exit_status=0","exit_status=1"))
    with pytest.raises(ValueError,match="Failed"):
        a.parse_timer(path)


def synthetic_record(tmp_path, monkeypatch):
    monkeypatch.setattr(a,"ROOT",tmp_path)
    study = tmp_path/"study"; folder = study/"features/toy"; old = tmp_path/"old"
    (folder/"adapter").mkdir(parents=True); old.mkdir()
    duration = 10.01; samples = 160160
    segments = np.ones((3,1001,768),np.float32)
    segments[1] *= 2; segments[2] *= 3
    raw = np.concatenate([segments[0,:750],segments[1,250:750],segments[2,250:1000]])
    geometry = a.original_geometry(samples)
    np.save(folder/"segments.npy",segments);np.save(folder/"raw.npy",raw)
    np.savez(folder/"geometry.npz",**geometry)
    times = np.array([.011,.014,5.005,9.98]); indices = np.rint(times*100).astype(int)
    allclock = np.arange(2000,dtype=float)/100; keep = allclock < duration; clock = allclock[keep]
    e = np.zeros((2000,24),np.float32);e[:,0] = 1
    s = np.zeros((2000,3),np.float32)
    np.savez(old/"raw_outputs.npz",chords_output=e,reg_strums_output=s)
    np.savez(old/"frames.npz",times=clock,chord_scores=e[keep],strum_scores=s[keep])
    labels = np.array(["C:maj"]*4); actions = np.array(["down"]*4)
    np.savez(old/"events.npz",times=times,indices=indices,chord_scores=e[indices],labels=labels,actions=actions)
    (old/"events.csv").write_text("time,action,label,index\n"+"".join(f"{t},down,C:maj,{i}\n" for t,i in zip(times,indices)))
    (old/"prediction.csv").write_text(f"start,end,label\n0.0,0.011,N\n0.011,{duration},C:maj\n")
    (old/"joint.csv").write_text(f"start,end,label\n0,0.011,N\n0.011,{duration},C:maj\n")
    metadata = {key:"synthetic" for key in a.CONTEXT}
    metadata.update(audio_path="synthetic.wav",audio_sha256="a"*64,original_sample_rate=16000,duration=duration,
                    onset_threshold=.3,events=4,excluded_padded_events=0,raw_frames=2000,retained_frames=len(clock))
    dump(old/"metadata.json",metadata)
    for name in a.FILES.values(): shutil.copy2(old/name,folder/"adapter"/name)
    pclock=np.array([0.,2.,4.,6.,8.,10.]); chroma=np.zeros((12,6));chroma[0]=1
    np.savez(old/"projection.npz",times=pclock,chroma=chroma,duration=duration)
    pmean=np.zeros((4,12));pmean[:,0]=1
    # Build expected whole-cell F means using the production-style cumulative
    # integral, to contrast the audit's direct local-overlap reconstruction.
    fedges=np.r_[0.,(clock[:-1]+clock[1:])/2,duration]
    cumulative=np.r_[0.,np.cumsum(raw[:len(clock),0]*np.diff(fedges))]
    ends=np.r_[times[1:],duration]; widths=ends-times
    fmean=(np.interp(ends,fedges,cumulative)-np.interp(times,fedges,cumulative))/widths
    point=np.c_[raw[indices].astype(float),pmean]
    cell=np.c_[np.repeat(fmean[:,None],768,axis=1),pmean]
    templates=np.zeros((24,12))
    for q,third in enumerate((4,3)):
        for root in range(12): templates[q*12+root,[(root+j)%12 for j in (0,third,7)]]=1/np.sqrt(3)
    projection=(templates@pmean.T).T
    np.savez(old/"evidence.npz",times=times,neural=e[indices],projection=projection,path_joint_model=np.zeros(4,int))
    observations=study/"observations";observations.mkdir()
    np.savez(observations/"toy.npz",times=times,indices=indices,point=point,cell=cell,cell_seconds=widths,
             positive_cell_duration=widths>0,projection_point_indices=np.array([0,0,3,5]))
    dump(observations/"toy.json",dict(id="toy",events=4,zero_width_cells=0,no_mean_normalization=True,
         no_new_prediction_path=True,target_reference_contents_read=False,duplicate_native_frame_indices=1,
         original_P_verification=dict(atol=1e-12,rtol=0.,max_abs_delta=0.,exact_equal=True)))
    reference=[[0.,.02,"C:maj"],[.02,7.,"D:min"],[8.,duration,"C:maj"]]
    dump(old/"reference.json",dict(id="toy",reference=reference))
    # Closed-form target durations, including a mixed first positive cell and gap.
    target=np.zeros((4,24));target[0,0]=.003;target[1,0]=.006;target[1,14]=4.985
    target[2,14]=1.995;target[2,0]=1.98;target[3,0]=.03
    np.savez(old/"target.npz",target_seconds=target)
    training=dict(targets=target,cell_seconds=widths,group_ids=np.array(["klangio:toy"]*4),point=point,cell=cell)
    support=dict(event_support_seconds=float(target.sum()),prefix_seconds=.011,prefix_support_seconds=.011,
                 full_support_seconds=9.01,zero_support_cells=0,mixed_cells=2)
    row=dict(id="toy",lo=0,hi=4,event_count=4,fit_group="klangio:toy",cell_seconds=float(widths.sum()),**support)
    reproduction=dict(id="toy",all_original_outputs_exact=True,parameters_and_buffers_unchanged=True,
         additional_forward_calls=0,target_reference_contents_read=False,model_state_sha256="b"*64,
         actual_resampled_samples=samples,segment_count=3,hook_calls=3,model_batch_calls=3,forward_batch_size=1,
         feature_dimension=768,raw_feature_frames=2000,cropped_feature_frames=len(clock),padded_samples=320000,
         feature_payload_bytes=segments.nbytes+raw.nbytes)
    dump(folder/"reproduction.json",reproduction)
    record=dict(id="toy",dataset="klangio",source_group="toy",duration=duration,event_count=4,audio_sha256="a"*64,
                native={key:str((old/name).relative_to(tmp_path)) for key,name in a.FILES.items()},
                evidence="old/evidence.npz",joint_prediction="old/joint.csv",projection="old/projection.npz",
                reference="old/reference.json",target="old/target.npz",zero_reference_support_inherited=False)
    return record,study,{"initial_model_state":{"sha256":"b"*64}},{"model_state_sha256":"b"*64},training,row


def test_persisted_record_pipeline_reconstructs_all_observations_and_targets(tmp_path,monkeypatch):
    args=synthetic_record(tmp_path,monkeypatch)
    result=a.audit_record(*args)
    assert result["events"] == 4 and result["segments"] == 3
    assert result["duplicate_native_indices"] == 1
    assert result["cells_shorter_than_F_hop"] == 1
    assert result["mixed_cells"] == 2
    assert result["target_max_abs_difference"] < 1e-12
    assert result["F_cell_verification"]["max_abs_difference"] < 1e-10


@pytest.mark.parametrize("mutation",["cell","raw","native_csv","target"])
def test_persisted_corruption_is_detected_without_refitting(tmp_path,monkeypatch,mutation):
    args=synthetic_record(tmp_path,monkeypatch);record,study,_,_,training,_=args
    if mutation == "cell":
        path=study/"observations/toy.npz";data=a.archive(path);data["cell"][0,0]+=.01;np.savez(path,**data)
    elif mutation == "raw":
        path=study/"features/toy/raw.npy";data=np.load(path);data[0,0]+=.01;np.save(path,data)
    elif mutation == "native_csv":
        path=study/"features/toy/adapter/events.csv";path.write_text(path.read_text().replace("down","up"))
    else:
        path=tmp_path/record["target"];data=a.archive(path);data["target_seconds"][0,0]+=.01;np.savez(path,**data)
    with pytest.raises(ValueError): a.audit_record(*args)


def test_incomplete_real_stage_preserves_audit_failure_and_never_reads_observations(tmp_path):
    study=tmp_path/"incomplete";study.mkdir();output=tmp_path/"audit"
    with pytest.raises(FileNotFoundError): a.audit(study,output)
    result=json.loads((output/"run.json").read_text())
    assert result["status"] == "failed" and result["phase"] == "completion_barrier"
    assert result["completed_records"] == 0
    with pytest.raises(FileExistsError): a.audit(study,output)
