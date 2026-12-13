"""Synthetic full-pipeline checks without real audio, features or annotations."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

PATH=Path(__file__).resolve().parents[1]/"docs/research/whole_change_2026-12-08/cell_identity_study.py"
SPEC=importlib.util.spec_from_file_location("cell_identity_study_tests",PATH)
study_module=importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(study_module)


def dump(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,sort_keys=True)+"\n")


def toy(tmp_path,monkeypatch,variant=False):
    m=study_module
    root=tmp_path/"root";folder=root/"study";folder.mkdir(parents=True)
    monkeypatch.setattr(m,"ROOT",root)
    monkeypatch.setattr(m,"FIT_BACKEND","numpy")
    original_inventory=m.group_inventory
    # Retain production grouping semantics; disable only fixed real-corpus counts.
    if hasattr(original_inventory,"_original"):
        original_inventory=original_inventory._original
    def inventory(records,*args,**kwargs):
        return original_inventory(records,production=False)
    inventory._original=original_inventory
    monkeypatch.setattr(m,"group_inventory",inventory)
    times=np.arange(24,dtype=float)+.25;duration=24.25
    reference0=[[0.,.75,m.LABELS[0]],[.75,2.25,m.LABELS[1]]]+[[i+.25,i+1.25,m.LABELS[i]] for i in range(2,24)]
    target0=np.eye(24);target0[0]=0;target0[0,:2]=.5
    records=[];bindings={};observations={}
    specs=[("a_line","klangio","a","line",False),("a_phone","klangio","a","phone",False),
           ("b_mic","idmt","b","acoustic_mic",False),("c_zero","idmt","c","ibanez",True)]
    for ident,dataset,group,channel,zero in specs:
        reference=[] if zero else [row.copy() for row in reference0]
        target=np.zeros((24,24)) if zero else target0.copy()
        if variant and group=="a":
            for row in reference:
                row[2]=m.LABELS[(m.LABELS.index(row[2])+5)%24]
            target=np.roll(target,5,axis=1)
        neural=np.eye(24);projection=np.roll(np.eye(24),1,axis=1)
        evidence=root/"prior"/f"{ident}_evidence.npz";evidence.parent.mkdir(exist_ok=True)
        np.savez(evidence,times=times,neural=neural,projection=projection,path_joint_model=np.arange(24))
        target_path=root/"prior"/f"{ident}_target.npz";np.savez(target_path,target_seconds=target)
        reference_path=root/"prior"/f"{ident}_reference.json"
        baseline=m.path_intervals(times,np.arange(24),duration)
        metric=m.evaluate_intervals(reference,baseline,duration,tolerance=.1,stable_margin=.1)
        dump(reference_path,{"id":ident,"reference":reference,"old_joint_metrics":metric})
        point=np.ones((24,780));point[:,768:]=np.arange(12)/12+1
        if variant and group=="a":point[:,:768]+=100
        cell=point.copy();cell[:,:768]+=.1
        observed=folder/"observations"/f"{ident}.npz";observed.parent.mkdir(exist_ok=True)
        np.savez(observed,times=times,indices=np.rint(times*100).astype(int),point=point,cell=cell,
                 cell_seconds=np.ones(24),positive_cell_duration=np.ones(24,bool),projection_point_indices=np.arange(24))
        record=dict(id=ident,dataset=dataset,population="synthetic_"+dataset,source_group=group,channel=channel,
            piece_id=group if dataset=="idmt" else None,tempo="slow" if dataset=="idmt" else None,
            duration=duration,event_count=24,zero_reference_support_inherited=zero,
            reference=m.relative(reference_path),target=m.relative(target_path),evidence=m.relative(evidence))
        for key in ("reference","target","evidence"):
            record[key+"_sha256"]=m.digest(root/record[key]);bindings[record[key]]=record[key+"_sha256"]
        observations[m.relative(observed)]=m.digest(observed)
        records.append(record)
    manifest={"records":records}
    dump(folder/"manifest.json",manifest)
    dump(folder/"freeze.json",{"inputs":bindings,"manifest_sha256":m.digest(folder/"manifest.json")})
    marker={"status":"complete","artifacts":observations,"freeze_sha256":m.digest(folder/"freeze.json"),
            "target_reference_contents_read":False}
    dump(folder/"observations_complete.json",marker)
    def completed(where):
        assert where==folder
        frozen=json.loads((folder/"freeze.json").read_text())
        assert m.digest(folder/"manifest.json")==frozen["manifest_sha256"]
        for name,value in {**frozen["inputs"],**marker["artifacts"]}.items():
            if m.digest(root/name)!=value:raise ValueError("Toy frozen bytes changed")
        if json.loads((folder/"observations_complete.json").read_text())!=marker:
            raise ValueError("Toy observation marker changed")
        return manifest,marker
    monkeypatch.setattr(m.features,"completed_observations",completed)
    return m,folder,manifest


def test_toy_end_to_end_complete_logo_and_full_identity_traces(tmp_path,monkeypatch):
    m,folder,manifest=toy(tmp_path,monkeypatch)
    true_evaluate=m.evaluate_intervals
    monkeypatch.setattr(m,"evaluate_intervals",lambda *a,**k:pytest.fail("metrics before full prediction completion"))
    attached=m.attach_targets(folder)
    assert attached==dict(status="complete",records=4,events=96,groups=3,fits_expected=18)
    fitted=m.fit_predict(folder)
    assert fitted["fit_count"]==18 and fitted["method_rows"]==24 and fitted["baseline_rows"]==8
    marker=json.loads((folder/"prediction_complete.json").read_text())
    assert marker["heldout_metrics_evaluated"] is False
    for row in marker["fits"]:
        w,fit,report=m.load_fit(m.ROOT/row["report"])
        assert report["heldout_group"] not in w["training_groups"]
        assert w["training_groups"]==report["training_groups"]
        assert len(w["training_groups"])==2 and fit["report"]["accepted"]
        assert not set(report["heldout_record_ids"])&set(report["training_record_ids"])
        if report["heldout_group"]=="klangio:a":
            assert report["heldout_record_ids"]==["a_line","a_phone"]
        assert fit["report"]["zero_support_groups"]==(0 if report["heldout_group"]=="idmt:c" else 1)
    monkeypatch.setattr(m,"evaluate_intervals",true_evaluate)
    evaluated=m.evaluate(folder)
    assert evaluated["method_rows"]==32 and evaluated["candidate"]=="cell_FC"
    rows=json.loads((folder/"evaluation/per_record.json").read_text())
    baseline=next(r for r in rows if r["id"]=="a_line" and r["method"]=="joint_model")
    candidate=next(r for r in rows if r["id"]=="a_line" and r["method"]=="cell_FC")
    assert baseline["metrics"]["change_matches"]==22
    assert baseline["prefix_support_seconds"]==.25
    assert baseline["mixed_cells"]==1
    assert candidate["labelled_trace"]["lost"] and candidate["timing_trace"]["lost"]
    summary=json.loads((folder/"evaluation/summaries.json").read_text())
    idmt=next(r for r in summary["rows"] if r["level"]=="dataset" and r["name"]=="idmt" and r["method"]=="cell_FC")
    assert idmt["zero_event_support_groups"]==1 and idmt["defined_ce_groups"]==1
    assert not summary["any_ablation_promoted"]
    assert not any(r["complete_output_criterion"] for r in summary["predeclared_candidate_contrasts"])


def test_heldout_group_label_and_feature_changes_do_not_change_its_model(tmp_path,monkeypatch):
    snapshots=[]
    for variant in (False,True):
        with monkeypatch.context() as context:
            m,folder,_=toy(tmp_path/str(variant),context,variant)
            m.attach_targets(folder);m.fit_predict(folder)
            marker=json.loads((folder/"prediction_complete.json").read_text())
            selected={}
            for row in marker["fits"]:
                if row["heldout_group"]=="klangio:a":
                    w,fit,_=m.load_fit(m.ROOT/row["report"])
                    selected[row["method"]]=(w["mean"],w["U"],fit["theta"])
            snapshots.append(selected)
    assert snapshots[0].keys()==snapshots[1].keys()==set(m.METHODS)
    for method in snapshots[0]:
        for before,after in zip(snapshots[0][method],snapshots[1][method]):
            np.testing.assert_array_equal(before,after)


def test_observation_barrier_precedes_target_or_reference_access(tmp_path,monkeypatch):
    m,folder,manifest=toy(tmp_path,monkeypatch)
    def fail(*args):raise ValueError("incomplete observations")
    monkeypatch.setattr(m.features,"completed_observations",fail)
    monkeypatch.setattr(m,"read_json",lambda p:pytest.fail("read before observation barrier"))
    monkeypatch.setattr(m,"archive",lambda p:pytest.fail("archive before observation barrier"))
    with pytest.raises(ValueError,match="incomplete observations"):m.attach_targets(folder)
    assert not (folder/"training").exists()


def test_mutated_bound_target_rejected_before_semantic_read(tmp_path,monkeypatch):
    m,folder,manifest=toy(tmp_path,monkeypatch)
    (m.ROOT/manifest["records"][0]["target"]).write_bytes(b"not an npz")
    monkeypatch.setattr(m,"read_json",lambda p:pytest.fail("semantic target/reference access"))
    with pytest.raises(ValueError,match="Toy frozen bytes changed"):m.attach_targets(folder)
    assert not (folder/"training").exists()


def test_training_inventory_rejects_an_unpublished_file(tmp_path,monkeypatch):
    m,folder,_=toy(tmp_path,monkeypatch);m.attach_targets(folder)
    (folder/"training/extra.npy").write_bytes(b"unexpected")
    with pytest.raises(ValueError,match="directory differs"):m.completed_targets(folder)


def test_failed_fit_preserved_without_completion_or_reference_evaluation(tmp_path,monkeypatch):
    m,folder,manifest=toy(tmp_path,monkeypatch);m.attach_targets(folder)
    original=m.head.fit_softmax;calls=[]
    def failing(*args,**kwargs):
        calls.append(1)
        if len(calls)==2:raise m.head.NumericalFitError({"accepted":False,"failure_kind":"synthetic_gate"})
        return original(*args,**kwargs)
    monkeypatch.setattr(m.head,"fit_softmax",failing)
    with pytest.raises(m.head.NumericalFitError):m.fit_predict(folder)
    failed=json.loads((folder/"fit_failure.json").read_text())
    assert len(failed["completed_fits"])==1 and not failed["heldout_metrics_evaluated"]
    assert not (folder/"prediction_complete.json").exists()
    refs={m.ROOT/r["reference"] for r in manifest["records"]}
    original_read=m.read_json
    def read(path):
        assert Path(path) not in refs,"evaluation reference read after failed fit"
        return original_read(path)
    monkeypatch.setattr(m,"read_json",read)
    with pytest.raises((ValueError,FileNotFoundError)):m.evaluate(folder)
    assert not (folder/"evaluation").exists()


def test_fit_serialization_preserves_rank_zero_and_model_bindings(tmp_path,monkeypatch):
    m,folder,_=toy(tmp_path,monkeypatch)
    stats=m.head.group_statistics(np.ones((4,2)),np.ones(4),["a","a","b","b"])
    w=m.head.prepare_whitener(stats,["a","b"]);h=m.head.transform(np.ones((4,2)),w)
    fit=m.head.fit_softmax(h,np.eye(24)[[0,1,0,1]],["a","a","b","b"],["a","b"])
    destination=folder/"single_fit";m.store_fit(destination,w,fit,{"test":True})
    restored,model,report=m.load_fit(destination/"fit.json")
    assert restored["rank"]==0 and restored["U"].shape==(2,0)
    np.testing.assert_array_equal(m.head.predict(h,fit)["logits"],m.head.predict(h,model)["logits"])
    with (destination/"arrays.npz").open("ab") as stream:stream.write(b"mutation")
    with pytest.raises(ValueError,match="binding changed"):m.load_fit(destination/"fit.json")


@pytest.mark.parametrize("mutation",["extra_file","duplicate_row","missing_fit"])
def test_prediction_inventory_barrier_is_exact(tmp_path,monkeypatch,mutation):
    m,folder,_=toy(tmp_path,monkeypatch);m.attach_targets(folder);m.fit_predict(folder)
    path=folder/"prediction_complete.json";marker=json.loads(path.read_text())
    if mutation=="extra_file":(folder/"predictions/extra").write_text("extra")
    elif mutation=="duplicate_row":marker["records"][0]=marker["records"][1];dump(path,marker)
    else:marker["fits"].pop();dump(path,marker)
    with pytest.raises(ValueError):m.completed_predictions(folder)


@pytest.mark.parametrize("mutation",["unaccepted_fit","wrong_owner"])
def test_invalid_fit_or_ownership_rejected_before_reference_read(tmp_path,monkeypatch,mutation):
    m,folder,manifest=toy(tmp_path,monkeypatch);m.attach_targets(folder);m.fit_predict(folder)
    marker_path=folder/"prediction_complete.json";marker=json.loads(marker_path.read_text())
    if mutation=="unaccepted_fit":
        fitpath=m.ROOT/marker["fits"][0]["report"]
        report=json.loads(fitpath.read_text());report["fit_report"]["accepted"]=False;dump(fitpath,report)
        marker["fits"][0]["report_sha256"]=m.digest(fitpath)
        marker["artifacts"][m.relative(fitpath)]=m.digest(fitpath)
    else:
        marker["records"][0]["fit_report"]=marker["records"][-1]["fit_report"]
    dump(marker_path,marker)
    refs={m.ROOT/r["reference"] for r in manifest["records"]}
    read_json=m.read_json
    def read(path):
        assert Path(path) not in refs,"reference read before validating saved fits"
        return read_json(path)
    monkeypatch.setattr(m,"read_json",read)
    with pytest.raises(ValueError):m.evaluate(folder)
    assert not (folder/"evaluation").exists()


def test_logo_support_failure_does_not_choose_another_split():
    m=study_module
    targets=np.eye(24);groups=np.array(["a"]*12+["b"]*12)
    with pytest.raises(ValueError,match="lacks a supported chord class"):
        m.logo_support(targets,groups,["a","b"])


def test_production_group_inventory_keeps_channels_tempi_and_instruments():
    m=study_module
    rows=[]
    for group in range(81):
        rows += [dict(id=f"k{group}_{channel}",dataset="klangio",source_group=f"k{group}",channel=channel)
                 for channel in ("phone","line")]
    for group in range(64):
        rows += [dict(id=f"i{group}_{channel}_{tempo}",dataset="idmt",source_group=f"i{group}",channel=channel,tempo=tempo)
                 for channel in ("acoustic_mic","ibanez") for tempo in ("slow","fast")]
    assert len(m.group_inventory(rows))==145
    rows[0]["channel"]="line"
    with pytest.raises(ValueError,match="channels"):m.group_inventory(rows)
