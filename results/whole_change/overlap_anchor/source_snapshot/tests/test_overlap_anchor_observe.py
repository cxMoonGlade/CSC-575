"""Synthetic checks of unique original runs and the target-free barrier."""
import copy
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "overlap_anchor_observe_test", ROOT / "docs/research/whole_change_2026-12-08/overlap_anchor_observe.py")
o = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(o)


def inherited_fixture(times, e, p, duration):
    """Construct a small old-format prediction document, with no references."""
    a = np.argmax(e, axis=1)
    ends = np.r_[times[1:], duration] if len(times) else []
    groups = []
    for j, state in enumerate(a):
        if groups and groups[-1][2] == state:
            groups[-1][1] = j + 1
        else:
            groups.append([j, j + 1, int(state)])
    runs = []
    for k, (lo, hi, state) in enumerate(groups):
        weights = np.asarray(ends[lo:hi]) - times[lo:hi]
        # A zero-width synthetic event shares a positive-width run here.
        mean = np.sum(p[lo:hi] * weights[:, None], axis=0) / weights.sum()
        winner = int(np.argmax(mean))
        runs.append(dict(run_index=k, event_start=lo, event_end_exclusive=hi, event_count=hi-lo,
                         start=float(times[lo]), end=float(ends[hi-1]), duration_seconds=float(ends[hi-1]-times[lo]),
                         state=state, label=o.CHORD_LABELS[state], projection_mean=mean.tolist(),
                         projection_top1_state=winner, projection_top1_label=o.CHORD_LABELS[winner]))
    result = dict(schema="whole_relabel_v1", action="relabel", chord_labels=list(o.CHORD_LABELS),
                  duration=duration, epsilon=1e-12, event_times=times.tolist(), original_path=a.tolist(),
                  runs=runs, aba_rows=[], eligible_run_indices=[], deleted_run_indices=[],
                  relabelled_run_indices=[], vetoed_run_indices=[])
    for k in range(1, len(runs)-1):
        left, middle, right = runs[k-1:k+2]
        aa, bb = left["state"], middle["state"]
        if right["state"] != aa:
            continue
        margins = [r["projection_mean"][bb] - r["projection_mean"][aa] for r in (left, middle, right)]
        anchors = left["projection_top1_state"] == right["projection_top1_state"] == aa
        below = margins[1] < min(margins[0], margins[2]) - 1e-12
        c = middle["projection_top1_state"]
        selected = bool(anchors and below)
        operation = "ineligible" if not selected else "delete" if c == aa else "relabel"
        out = c if selected else bb
        row = dict(run_index=k, left_run_index=k-1, right_run_index=k+1, a_state=aa, b_state=bb,
                   a=o.CHORD_LABELS[aa], b=o.CHORD_LABELS[bb], event_start=middle["event_start"],
                   event_end_exclusive=middle["event_end_exclusive"], start=middle["start"], end=middle["end"],
                   left_margin=margins[0], middle_margin=margins[1], right_margin=margins[2],
                   left_projection_argmax=left["projection_top1_state"], right_projection_argmax=right["projection_top1_state"],
                   anchors_agree=anchors, inner_below_both=below, eligible=selected,
                   middle_projection_top1_state=c, middle_projection_top1_label=o.CHORD_LABELS[c],
                   output_state=out, output_label=o.CHORD_LABELS[out], operation=operation,
                   deleted=operation == "delete", relabelled=operation == "relabel", vetoed=False)
        result["aba_rows"].append(row)
        if selected:
            result["eligible_run_indices"].append(k)
            result["deleted_run_indices" if operation == "delete" else "relabelled_run_indices"].append(k)
    return {"full_state_relabel": result}


def fixture(path=(1, 1, 2, 1, 1, 2, 1), *, times=None):
    n = len(path)
    times = np.arange(n, dtype=float) + .25 if times is None else np.asarray(times, float)
    duration = float(n + .5)
    e = np.zeros((n, 24), dtype=np.float32)
    if n:
        e[np.arange(n), path] = 1
    p = np.zeros((n, 24))
    for j, state in enumerate(path):
        p[j, 1] = 1 if state == 1 else 2
    alt = e.copy()
    available = np.ones(n, bool)
    record = dict(id="synthetic", dataset="klangio", population="synthetic", source_group="recording_x",
                  in_primary_natural_scope=True, duration=duration, event_count=n)
    arrays = dict(times=times, E=e, P=p, a=np.asarray(path, int), b=np.argmax(p, axis=1),
                  alternate_E=alt, alternate_available=available)
    return record, arrays


def complete_fixture(record, arrays):
    geometry = [dict(id=record["id"], event_index=j, time=float(t), a=int(arrays["a"][j]), b=int(arrays["b"][j]),
                     z=int(np.argmax(arrays["alternate_E"][j])) if arrays["alternate_available"][j] else None,
                     geometry_group="core" if arrays["alternate_available"][j] else "no_alternate",
                     core=bool(arrays["alternate_available"][j])) for j, t in enumerate(arrays["times"])]
    old = inherited_fixture(arrays["times"], arrays["E"], arrays["P"], record["duration"])
    return record, arrays, geometry, old


def test_unique_runs_shared_anchors_and_all_aba_memberships():
    args = complete_fixture(*fixture())
    value = o.observe_record(*args)
    assert value["duration"] == 7.5
    assert len(value["events"]) == 7 and len(value["runs"]) == 5
    assert [r["center_run_index"] for r in value["abas"]] == [1, 2, 3]
    assert value["runs"][2]["anchor_for"] == [1, 3]
    assert value["runs"][2]["middle_for"] == [2]
    assert value["counts"]["unique_anchor_events"] == 7
    assert value["counts"]["unique_middle_events"] == 4
    assert [r["center_run_index"] for r in value["abas"] if r["eligible"]] == [1, 3]
    assert value["events"][0]["time"] == .25  # No fabricated prefix event.
    assert value["events"][-1]["end"] == 7.5
    assert all(r["id"] == "synthetic" for r in value["events"])
    assert not {"path", "prediction", "target", "reference", "outcome"}.intersection(value)
    assert o.validate_saved_observation(value, args[0])["events"] == 7


def test_exact_ties_alternate_status_and_rank_are_not_thresholded():
    record, arrays = fixture((2, 2, 2, 2))
    arrays["alternate_available"][0] = False
    arrays["alternate_E"][0] = 0
    arrays["alternate_E"][2, 0] = 1  # Original class remains tied top; lower index wins.
    arrays["alternate_E"][3, 0] = np.nextafter(np.float32(1), np.float32(2))
    arrays["P"][1] = 0
    arrays["P"][1, [0, 2]] = 1
    arrays["b"] = np.argmax(arrays["P"], axis=1)
    value = o.observe_record(*complete_fixture(record, arrays))
    assert [r["alt_status"] for r in value["events"]] == list(o.ALT_STATUS)
    missing, same, tied, strict = value["events"]
    assert missing["z"] is None and missing["z_in_E"] is None and missing["alternate_top_states"] is None
    assert same["P_relation"] == "different_argmax" and same["P_a_is_top"]
    assert same["P_top_states"] == [0, 2] and same["P_a_signed_margin"] == 0
    assert tied["alternate_top_states"] == [0, 2] and tied["alternate_a_is_top"]
    assert not strict["alternate_a_is_top"] and strict["alternate_top_ties"] == 1
    scores = np.zeros(24)
    scores[[0, 2, 5]] = 1
    assert o.state_rank(scores, 5) == {"score": 1., "ordinal_rank": 3, "rank_interval": [1, 3]}
    assert o.vector_summary(scores)["runner_up"] == 2


def test_margins_use_float64_scalar_subtraction_of_original_float32():
    record, arrays = fixture((1,))
    arrays["E"][0, 1], arrays["E"][0, 0] = np.float32(.9), np.float32(.1)
    value = o.observe_record(*complete_fixture(record, arrays))["events"][0]
    expected = float(np.float32(.9)) - float(np.float32(.1))
    assert value["E_winner_margin"] == expected
    assert expected != float(np.float32(.9) - np.float32(.1))


def test_empty_events_and_zero_width_cell_are_preserved():
    args = complete_fixture(*fixture(()))
    value = o.observe_record(*args)
    assert value["events"] == value["runs"] == value["abas"] == []
    assert value["counts"]["events"] == 0
    args = complete_fixture(*fixture((1, 1, 2), times=[.25, .25, 2.25]))
    value = o.observe_record(*args)
    assert len(value["events"]) == 3 and value["events"][0]["cell_seconds"] == 0
    assert value["runs"][0]["lo"] == 0 and value["runs"][0]["hi"] == 2


@pytest.mark.parametrize("bad", ["shape", "nan", "reversed", "argmax", "geometry", "eligibility", "omitted_aba"])
def test_mismatched_original_evidence_is_rejected(bad):
    record, arrays, geometry, old = complete_fixture(*fixture())
    if bad == "shape": arrays["P"] = arrays["P"][:, :-1]
    elif bad == "nan": arrays["E"][0, 0] = np.nan
    elif bad == "reversed": arrays["times"][1] = 0
    elif bad == "argmax": arrays["a"][0] = 0
    elif bad == "geometry": geometry[0]["z"] = 3
    elif bad == "eligibility": old["full_state_relabel"]["aba_rows"][0]["eligible"] = False
    elif bad == "omitted_aba": old["full_state_relabel"]["aba_rows"].pop(1)
    with pytest.raises(ValueError): o.observe_record(record, arrays, geometry, old)


def test_own_input_loader_never_opens_target_reference_or_actions(tmp_path, monkeypatch):
    monkeypatch.setattr(o, "ROOT", tmp_path)
    record, arrays, geometry, old = complete_fixture(*fixture())
    record.update(observation_npz="acoustic.npz", observation_json="geometry.json", old_observables="old.json",
                  target="do_not_open_target", reference="do_not_open_reference", old_isolated_actions="do_not_open_actions")
    np.savez(tmp_path / "acoustic.npz", **arrays)
    o.save(tmp_path / "geometry.json", geometry)
    o.save(tmp_path / "old.json", old)
    original_read = o.read
    def guarded(path):
        assert Path(path).name in {"geometry.json", "old.json"}
        return original_read(path)
    monkeypatch.setattr(o, "read", guarded)
    value = o.observe_record(record, *o.load_prediction_inputs(record))
    assert value["counts"]["events"] == 7


def test_supplementary_source_has_no_fabricated_alternate(tmp_path, monkeypatch):
    monkeypatch.setattr(o, "ROOT", tmp_path)
    record, arrays, _, old = complete_fixture(*fixture())
    record.update(in_primary_natural_scope=False, evidence="evidence.npz", old_observables="old.json",
                  alternate_missing_reason="single_segment_constructed_control_not_replayed")
    np.savez(tmp_path / "evidence.npz", times=arrays["times"], neural=arrays["E"], projection=arrays["P"], path_joint_model=arrays["a"])
    o.save(tmp_path / "old.json", old)
    value = o.observe_record(record, *o.load_prediction_inputs(record))
    assert value["counts"]["alternate_available"] == 0
    assert all(r["z"] is None and not r["core"] and r["alternate_missing_reason"] == record["alternate_missing_reason"] for r in value["events"])
    assert not value["in_primary_natural_scope"]


def synthetic_study(tmp_path, monkeypatch):
    monkeypatch.setattr(o, "ROOT", tmp_path)
    record, arrays, geometry, old = complete_fixture(*fixture())
    manifest = {"records": [record]}
    study = tmp_path / "study"
    study.mkdir()
    o.save(study / "manifest.json", manifest)
    frozen = {"manifest_sha256": o.digest(study / "manifest.json"), "inputs": {}, "sources": {}}
    o.save(study / "freeze.json", frozen)
    monkeypatch.setattr(o, "check", lambda ignored: (manifest, frozen))
    monkeypatch.setattr(o, "load_prediction_inputs", lambda ignored: (arrays, geometry, old))
    return study, manifest


def test_complete_barrier_and_no_reentry(tmp_path, monkeypatch):
    study, manifest = synthetic_study(tmp_path, monkeypatch)
    with pytest.raises(FileNotFoundError): o.completed_observations(study)
    o.observe(study)
    actual, marker = o.completed_observations(study)
    assert actual == manifest and marker["totals"]["events"] == 7
    assert marker["target_reference_or_outcome_contents_read"] is False
    with pytest.raises(FileExistsError): o.observe(study)
    o.save(study / "observations/extra.json", {})
    with pytest.raises(ValueError, match="inventory"): o.completed_observations(study)


@pytest.mark.parametrize("mutation", ["duplicate_index", "count", "roles", "artifact_hash", "failure"])
def test_complete_barrier_rejects_tampered_partial_or_inconsistent_artifacts(tmp_path, monkeypatch, mutation):
    study, _ = synthetic_study(tmp_path, monkeypatch)
    o.observe(study)
    marker_path = study / "observations_complete.json"
    marker = o.read(marker_path)
    path = study / "observations/synthetic.json"
    if mutation == "duplicate_index": marker["records"].append(marker["records"][0])
    elif mutation == "count": marker["records"][0]["events"] += 1
    elif mutation == "roles":
        value = o.read(path)
        value["runs"][2]["anchor_for"] = [1]
        path.write_text(json.dumps(value))
        marker["artifacts"][o.relative(path)] = o.digest(path)
    elif mutation == "artifact_hash": path.write_text("{}")
    elif mutation == "failure": o.save(study / "observation_failure.json", {"status": "failed"})
    marker_path.write_text(json.dumps(marker))
    with pytest.raises(ValueError): o.completed_observations(study)


def test_observation_failure_never_publishes_completion(tmp_path, monkeypatch):
    study, _ = synthetic_study(tmp_path, monkeypatch)
    def fail(ignored): raise ValueError("synthetic incomplete acoustic input")
    monkeypatch.setattr(o, "load_prediction_inputs", fail)
    with pytest.raises(ValueError): o.observe(study)
    assert (study / "observation_failure.json").is_file()
    assert not (study / "observations_complete.json").exists()


def metadata_chain(tmp_path):
    """A complete-sized manifest fixture; acoustic/target payloads remain opaque."""
    context, anchor, n13 = (tmp_path / name for name in ("context", "anchor", "n13"))
    opaque = {}
    for name in ("target.npz", "reference.json", "actions.json", "old_observables.json", "control.npz"):
        path = tmp_path / name
        path.write_bytes(b"opaque bytes, deliberately not JSON or NPZ")
        opaque[name] = o.digest(path)
    natural = []
    for k in range(418):
        natural.append(dict(id=f"natural_{k}", dataset="klangio" if k < 162 else "idmt", population="synthetic",
                            source_group=f"group_{k//2}", channel="synthetic", duration=50000.,
                            event_count=38150 if k == 0 else 1))
    control = dict(id=o.CONTROL, dataset="constructed", population="constructed_exposed", source_group="fender_A2_10",
                   channel="constructed", duration=4.5, event_count=7, evidence="control.npz")
    rows = natural + [control]
    evaluation = [{"id": r["id"], "old_observables": "old_observables.json", "old_isolated_actions": "actions.json"} for r in rows]
    o.save(anchor / "manifest.json", {"records": rows, "evaluation_records": evaluation})
    o.save(anchor / "freeze.json", {"manifest_sha256": o.digest(anchor / "manifest.json"),
                                   "acoustic_inputs": {"control.npz": opaque["control.npz"]},
                                   "evaluation_inputs": {key: opaque[key] for key in ("old_observables.json", "actions.json")}})
    records13 = [{**r, "role": "real_oof" if j < 418 else "constructed", "full_support_seconds": 0 if j < 26 else 1,
                  "target": "target.npz", "reference": "reference.json"} for j, r in enumerate(rows)]
    o.save(n13 / "manifest.json", {"records": records13})
    o.save(n13 / "freeze.json", {"inputs": {o.relative(anchor / "freeze.json"): o.digest(anchor / "freeze.json"),
                                           "target.npz": opaque["target.npz"], "reference.json": opaque["reference.json"]}})
    o.save(context / "manifest.json", {"records": natural})
    o.save(context / "freeze.json", {"manifest_sha256": o.digest(context / "manifest.json"),
        "inputs": {o.relative(n13 / name): o.digest(n13 / name) for name in ("manifest.json", "freeze.json")}})
    o.save(context / "replay_artifacts.json", {})
    o.save(context / "replay_complete.json", {"status": "complete", "all_original_outputs_exact": True,
        "freeze_sha256": o.digest(context / "freeze.json"), "manifest_sha256": o.digest(context / "manifest.json"),
        "artifacts_sha256": o.digest(context / "replay_artifacts.json")})
    folder = context / "observations"
    folder.mkdir()
    for row in natural:
        for extension in (".npz", ".json"):
            (folder / (row["id"] + extension)).write_bytes(b"opaque acoustic artifact")
    (folder / "cutpoints.json").write_bytes(b"opaque fixed cutpoints")
    o.save(context / "observations_complete.json", {"freeze_sha256": o.digest(context / "freeze.json"),
        "input_replay_complete_sha256": o.digest(context / "replay_complete.json"),
        "reference_or_target_contents_read": False, "records": 418, "events": 38567,
        "artifacts": {o.relative(p): o.digest(p) for p in folder.iterdir()}})
    return context, anchor, n13


def test_manifest_binds_all_opaque_annotation_inputs_without_reading_them(tmp_path, monkeypatch):
    monkeypatch.setattr(o, "ROOT", tmp_path)
    args = metadata_chain(tmp_path)
    original_read = o.read
    read_names = []
    def guarded(path):
        name = Path(path).name
        assert name in {"manifest.json", "freeze.json", "replay_complete.json", "replay_artifacts.json", "observations_complete.json"}
        read_names.append(name)
        return original_read(path)
    monkeypatch.setattr(o, "read", guarded)
    manifest, inputs = o.build_manifest(*args)
    assert len(manifest["records"]) == 419
    assert sum(r["event_count"] for r in manifest["records"] if r["in_primary_natural_scope"]) == 38567
    assert sum(r["zero_reference_support_inherited"] for r in manifest["records"] if r["in_primary_natural_scope"]) == 26
    assert manifest["expected_old_action_cases"] == {"natural": 36, "supplementary": 1}
    for row in manifest["records"]:
        for key in ("target", "reference", "old_isolated_actions", "old_observables"):
            assert inputs[row[key]] == row[key + "_sha256"]
    assert not {"reference.json", "actions.json", "old_observables.json"}.intersection(read_names)
    (tmp_path / "target.npz").write_bytes(b"changed opaque target")
    with pytest.raises(ValueError, match="Inherited hash changed"):
        o.build_manifest(*args)
