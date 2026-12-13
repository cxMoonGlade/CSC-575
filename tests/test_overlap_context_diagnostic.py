"""Synthetic checks of fixed-event contexts, target joins and summaries."""
import copy
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "overlap_context_diagnostic_test", ROOT / "docs/research/whole_change_2026-12-08/overlap_context_diagnostic.py")
d = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(d)


def segment_fixture(length, specifications=()):
    padded = ((length + 159999) // 160000) * 160000
    starts = np.arange(0, padded - 160000 + 1, 80000)
    n = len(starts)
    mask = np.zeros((n, 1001), bool)
    if n == 1:
        mask[:] = True
    else:
        mask[0, :750] = True
        mask[1:-1, 250:750] = True
        mask[-1, 250:1000] = True
    e, s = np.zeros((n, 1001, 24), np.float32), np.zeros((n, 1001, 3), np.float32)
    e[:, :, 0] = .75
    for i in range(n):
        s[i, :, 0] = i / 10
        s[i, :, 1] = np.arange(1001) / 2000
    p = np.zeros((len(specifications), 24))
    indices = np.array([row[0] for row in specifications], dtype=np.int64)
    for j, (g, a, b, z) in enumerate(specifications):
        # Independent expression of the publisher's first/central/last slices.
        selected = 0 if g < 750 else min((g - 250) // 500, n - 1)
        k = g - 500 * selected
        e[selected, k] = 0.; e[selected, k, a] = .75
        p[j, b] = .9
        candidates = [(i, g - 500 * i) for i in range(n)
                      if 0 <= g - 500 * i < (1001 if n == 1 else 1000) and i != selected]
        if candidates:
            i, k = candidates[0]
            e[i, k] = 0.; e[i, k, z] = .625
    raw_e, raw_s = e[mask], s[mask]
    times = indices.astype(float) / 100
    arrays = {"chords_output": e, "reg_strums_output": s,
              "actual_resampled_samples": np.asarray(length), "padded_samples": np.asarray(padded),
              "segment_starts_samples": starts,
              "global_frame_indices": np.arange(n)[:, None] * 500 + np.arange(1001)[None, :],
              "retained_mask": mask}
    native = {"events": {"times": times, "indices": indices, "chord_scores": raw_e[indices]},
              "evidence": {"times": times, "neural": raw_e[indices], "projection": p,
                           "path_joint_model": np.argmax(raw_e[indices], axis=1)},
              "raw": {"chords_output": raw_e, "reg_strums_output": raw_s},
              "frames": {"times": np.arange(len(raw_e))[np.arange(len(raw_e)) * 160 < length] / 100}}
    record = {"id": "synthetic", "dataset": "klangio", "population": "synthetic",
              "source_group": "one", "channel": "synthetic", "event_count": len(times)}
    return record, arrays, native


def empty_metrics():
    return {"change_pairs": [], "boundary_pairs": [], "stable_switch_times": [],
            "change_matches": 0, "boundary_matches": 0, "stable_switches": 0}


def event_fixture():
    specs = [(100, 0, 5, 0), (600, 0, 5, 5), (700, 0, 5, 2),
             (750, 5, 5, 5), (850, 5, 5, 2), (1000, 0, 5, 0)]
    return segment_fixture(320000, specs)


@pytest.mark.parametrize("length", [1, 160000, 160001, 320000, 320001])
def test_all_selected_frames_reconstruct_original_slice_schedule(length):
    _, arrays, _ = segment_fixture(length)
    n = len(arrays["segment_starts_samples"])
    encoded = np.arange(n * 1001).reshape(n, 1001)
    expected = (encoded[0] if n == 1 else np.concatenate(
        [encoded[0, :750], *[encoded[i, 250:750] for i in range(1, n - 1)], encoded[-1, 250:1000]]))
    for global_frame, value in enumerate(expected):
        geometry = d.contexts_for_frame(global_frame, length)
        selected = geometry["selected"]
        assert encoded[selected["segment"], selected["local_frame"]] == value
        assert len(geometry["views"]) in (1, 2)
        assert sum(v["retained"] for v in geometry["views"]) == 1


def test_endpoint_and_seam_conventions_are_not_shifted_by_one_frame():
    one = d.contexts_for_frame(1000, 160000)
    assert one["selected"]["local_frame"] == 1000 and one["alternate"] is None
    assert one["dropped_endpoint_views"] == []
    assert one["seam_distance_frames"] is None
    for g, segment, local in [(749, 0, 749), (750, 1, 250), (1249, 1, 749), (1250, 2, 250)]:
        result = d.contexts_for_frame(g, 320000)
        assert (result["selected"]["segment"], result["selected"]["local_frame"]) == (segment, local)
        if g in (750, 1250):
            assert result["seam_distance_frames"] == 0
    endpoint = d.contexts_for_frame(1000, 320000)
    assert endpoint["dropped_endpoint_views"] == [0]
    assert [(v["segment"], v["local_frame"]) for v in endpoint["views"]] == [(1, 500), (2, 0)]
    with pytest.raises(ValueError):
        d.contexts_for_frame(2000, 320000)


@pytest.mark.parametrize("g,group", [(100, "no_alternate"), (514, "local_edge"), (515, "core"),
                                     (985, "core"), (986, "local_edge"), (1501, "no_alternate")])
def test_local_support_boundaries_and_coverage_precedence(g, group):
    result = d.contexts_for_frame(g, 320000)
    assert result["geometry_group"] == group
    assert result["core"] == (group == "core")


def test_real_endpoint_can_have_two_views_with_distinct_padding():
    result = d.contexts_for_frame(1199, 192000)
    assert len(result["views"]) == 2
    assert result["geometry_group"] == "real_frontend_padding"
    assert [v["context_padding_samples"] for v in result["views"]] == [48000, 128000]
    context_only = d.contexts_for_frame(900, 200000)
    assert context_only["geometry_group"] == "context_padding"
    assert all(v["local_complete"] and v["real_frontend_complete"] for v in context_only["views"])
    assert [v["context_real_samples"] for v in context_only["views"]] == [160000, 120000]


@pytest.mark.parametrize("frame,length", [(-1, 160000), (1.5, 160000), (0, 0), (0, 160000.5)])
def test_invalid_geometry_is_rejected(frame, length):
    with pytest.raises(ValueError):
        d.contexts_for_frame(frame, length)


def test_observation_uses_original_event_grid_and_candidate_space():
    record, segments, native = event_fixture()
    arrays, rows = d.observe_record(record, segments, native)
    assert [r["choice_relation"] for r in rows] == ["no_alternate", "support_P", "third", "shared_candidate", "third_from_agreement", "keep_E"]
    assert [r["original_label_switch"] for r in rows] == [False, False, False, True, False, True]
    np.testing.assert_array_equal(arrays["times"], native["events"]["times"])
    np.testing.assert_array_equal(arrays["selected_E"], native["evidence"]["neural"])
    assert rows[0]["z"] is None and rows[0]["alternate_b_minus_a"] is None
    assert arrays["alternate_available"].tolist() == [False, True, True, True, True, True]
    assert rows[1]["alternate_b_minus_a"] == .625
    assert rows[2]["alternate_b_minus_a"] == 0.
    assert rows[3]["dE"] == rows[3]["dP"] == 0.
    assert rows[5]["dropped_endpoint_views"] == [0]
    # Agreement and a third-class readout remain observations, not replacements.
    np.testing.assert_array_equal(arrays["a"], [0, 0, 0, 5, 5, 0])


def test_exact_ties_and_missing_alternate_are_different():
    record, segments, native = segment_fixture(320000, [(600, 3, 3, 0)])
    segments["chords_output"][1, 100] = 0.
    segments["chords_output"][1, 100, [1, 7]] = .5
    _, rows = d.observe_record(record, segments, native)
    assert rows[0]["z"] == 1 and rows[0]["alternate_top_ties"] == 2
    assert rows[0]["choice_relation"] == "third_from_agreement"
    assert d.choice_relation(3, 3, None) == "no_alternate"


def test_event_beyond_cropped_true_frames_is_preserved():
    record, segments, native = segment_fixture(31952, [(200, 0, 5, 0)])
    native["events"]["times"][:] = 1.996
    assert len(native["frames"]["times"]) == 200
    arrays, rows = d.observe_record(record, segments, native)
    assert rows[0]["frame_outside_true_crop"]
    assert rows[0]["global_frame"] == 200 and rows[0]["time"] == 1.996
    assert not rows[0]["real_frontend_complete"]
    assert arrays["E"].shape == (1, 24)


def test_retained_score_or_geometry_mutation_is_not_a_new_prediction():
    record, segments, native = event_fixture()
    wrong = copy.deepcopy(segments)
    wrong["chords_output"][0, 600, 0] = np.nextafter(np.float32(.75), np.float32(1))
    with pytest.raises(ValueError, match="Retained"):
        d.observe_record(record, wrong, native)
    wrong = copy.deepcopy(segments); wrong["retained_mask"][0, 750] = True
    with pytest.raises(ValueError, match="geometry"):
        d.observe_record(record, wrong, native)
    wrong = copy.deepcopy(native); wrong["evidence"]["times"][0] += .01
    with pytest.raises(ValueError, match="alignment"):
        d.observe_record(record, segments, wrong)


def test_empty_record_retains_empty_arrays_and_no_invented_event():
    record, segments, native = segment_fixture(16000)
    arrays, rows = d.observe_record(record, segments, native)
    assert rows == [] and arrays["E"].shape == arrays["alternate_E"].shape == (0, 24)
    assert d.annotate_rows([], np.zeros((0, 24)), {"id": record["id"], "old_joint_metrics": empty_metrics()}) == []


def test_cutpoints_use_all_original_disagreements_without_targets_or_core_selection():
    rows = [{"dataset": "klangio", "source_disagreement": True, "dE": e, "dP": p,
             "core": core, "target_support_seconds": 0.} for e, p, core in [(1, 8, True), (3, 6, False), (5, 4, False), (7, 2, False)]]
    rows += [{"dataset": "klangio", "source_disagreement": False, "dE": 1000, "dP": 1000, "core": True},
             {"dataset": "idmt", "source_disagreement": False, "dE": 0., "dP": 0., "core": True}]
    cuts = d.fixed_cutpoints(rows)
    assert cuts["datasets"]["klangio"] == {"events": 4, "dE": 4., "dP": 5.}
    assert cuts["datasets"]["idmt"] == {"events": 0, "dE": None, "dP": None}
    changed = copy.deepcopy(rows)
    for r in changed:
        r["core"] = not r["core"]; r["target_support_seconds"] = 900.
    assert d.fixed_cutpoints(changed) == cuts
    at_tie = {"dataset": "klangio", "source_disagreement": True, "dE": 4., "dP": 5.}
    assert d.margin_bin(at_tie, cuts) == "low_E__low_P"
    assert d.margin_bin(rows[-1], cuts) == "source_agreement"


def test_mixed_targets_keep_both_wrong_unsupported_and_zero_gain_separate():
    record, segments, native = event_fixture()
    _, rows = d.observe_record(record, segments, native)
    target = np.zeros((6, 24))
    target[0, [0, 5, 2]] = [.2, .7, .1]
    target[1, [0, 5]] = [.8, .2]
    target[2, 2] = 1.  # Both original candidates wrong; the alternate third has support.
    target[3, 5] = 1.  # Original candidates agree: positive support, zero difference.
    target[4, [5, 2]] = [.4, .6]
    # Last cell has no reference support at all.
    ref = {"id": record["id"], "old_joint_metrics": empty_metrics()}
    before = copy.deepcopy(rows)
    result = d.annotate_rows(rows, target, ref)
    assert rows == before
    assert [r["effect"] for r in result] == ["beneficial", "harmful", "both_wrong", "equal_supported", "equal_supported", "unsupported"]
    assert result[0]["gain_seconds"] == pytest.approx(.5)
    assert result[1]["gain_seconds"] == pytest.approx(-.6)
    assert result[2]["t_z"] == 1. and result[2]["gain_seconds"] == 0.
    assert result[0]["t_z"] is None
    assert result[4]["a"] == result[4]["b"] == 5 and result[4]["z"] == 2
    assert all("new_path" not in r for r in result)
    invalid = target.copy(); invalid[0, 0] = -1
    with pytest.raises(ValueError):
        d.annotate_rows(rows, invalid, ref)
    with pytest.raises(ValueError):
        d.annotate_rows(rows, target, {**ref, "id": "wrong_record"})


def test_numerical_zero_classification_does_not_erase_continuous_gain():
    record, segments, native = segment_fixture(320000, [(600, 0, 5, 5)])
    _, rows = d.observe_record(record, segments, native)
    target = np.zeros((1, 24)); target[0, 0] = .5; target[0, 5] = .5 + .5e-9
    annotated = d.annotate_rows(rows, target, {"id": record["id"], "old_joint_metrics": empty_metrics()})
    assert annotated[0]["effect"] == "equal_supported"
    summary = d.aggregate_group(annotated)
    assert 0 < summary["positive_gain_seconds"] < 1e-9
    assert summary["beneficial_fraction_among_nonzero_effects"] is None


def test_old_edges_are_descriptions_not_current_identity_correctness():
    record, segments, native = segment_fixture(320000, [(100, 0, 5, 5), (600, 0, 5, 5), (700, 5, 0, 0), (800, 0, 5, 5), (900, 5, 0, 0)])
    _, rows = d.observe_record(record, segments, native)
    metrics = empty_metrics()
    metrics.update(change_pairs=[{"reference_time": 7., "prediction_time": 7., "before": "C:maj", "after": "F:maj"}],
                   boundary_pairs=[{"reference_time": 7., "prediction_time": 7., "before": None, "after": None},
                                   {"reference_time": 8., "prediction_time": 8., "before": None, "after": None}],
                   stable_switch_times=[1., 9.], change_matches=1, boundary_matches=2, stable_switches=2)
    target = np.zeros((5, 24)); target[np.arange(5), [0, 5, 5, 0, 5]] = 1.
    annotated = d.annotate_rows(rows, target, {"id": record["id"], "old_joint_metrics": metrics})
    assert [r["edge_group"] for r in annotated] == ["initial", "no_switch", "labelled_match", "timing_only", "stable_interior"]
    assert annotated[0]["stable_switch"]  # Initial N-to-chord remains in the old trace.
    assert annotated[1]["effect"] == "beneficial" and not annotated[1]["original_label_switch"]
    assert annotated[4]["stable_switch"] and annotated[4]["effect"] == "harmful"
    assert annotated[4]["t_a"] == 1.  # A stable-interior output edge need not make its new label wrong.
    assert annotated[2]["old_labelled_identity"] == metrics["change_pairs"][0]


def test_old_timestamp_join_requires_a_unique_existing_event():
    rows = [{"time": 1.}, {"time": 2.}]
    assert d.join_old_times(rows, [1., 2. + .25e-8]) == [0, 1]
    with pytest.raises(ValueError):
        d.join_old_times(rows, [2. + 2e-8])
    with pytest.raises(ValueError):
        d.join_old_times([{"time": 1. - .25e-8}, {"time": 1. + .25e-8}], [1.])
    with pytest.raises(ValueError):
        d.join_old_times(rows, [1., 1.])


def test_summaries_keep_empty_margin_cells_and_edge_tables_separate():
    record, segments, native = event_fixture()
    _, rows = d.observe_record(record, segments, native)
    cuts = d.fixed_cutpoints(rows)
    target = np.zeros((6, 24)); target[:, 5] = 1.
    annotated = d.annotate_rows(rows, target, {"id": record["id"], "old_joint_metrics": empty_metrics()})
    result = d.summarize(annotated, cuts)
    assert sum(r["events"] for r in result["coverage"]) == 6
    overall = [r for r in result["rows"] if r["level"] == "dataset" and r["support"] == "all"]
    assert sum(r["events"] for r in overall) == 6
    margin = [r for r in result["rows"] if r["level"] == "margin_cell" and r["support"] == "all"]
    edges = [r for r in result["rows"] if r["level"] == "original_edge" and r["support"] == "all"]
    assert sum(r["events"] for r in margin) == sum(r["events"] for r in edges) == 4
    assert all("edge_group" not in r for r in margin)
    assert all("margin_cell" not in r for r in edges)
    empty = [r for r in margin if r["events"] == 0]
    assert empty and all(r["beneficial_fraction_among_nonzero_effects"] is None and r["dE_quartiles"] is None for r in empty)
    assert result["cutpoints"] == cuts


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, allow_nan=False))


@pytest.fixture
def observed_study(tmp_path, monkeypatch):
    monkeypatch.setattr(d, "ROOT", tmp_path)
    record, segments, native = event_fixture()
    study = tmp_path / "study"
    (study / "replay" / record["id"]).mkdir(parents=True)
    np.savez(study / "replay" / record["id"] / "segment_outputs.npz", **segments)
    write_json(study / "freeze.json", {"synthetic": True})
    write_json(study / "replay_complete.json", {"status": "complete"})
    manifest = {"records": [record], "processing_order": [record["id"]]}
    fake_replay = ModuleType("overlap_context_replay")
    fake_replay.completed_replay = lambda path: (manifest, {})
    fake_replay.load_native = lambda row: copy.deepcopy(native)
    monkeypatch.setitem(sys.modules, "overlap_context_replay", fake_replay)
    # No target/reference files exist while observation runs.
    d.observe(study)
    return study, record, native


def test_observation_completes_without_target_files(observed_study):
    study, record, native = observed_study
    marker = d.read(study / "observations_complete.json")
    assert marker["reference_or_target_contents_read"] is False
    assert marker["events"] == len(native["events"]["times"])
    assert len(marker["artifacts"]) == 3
    assert d.completed_observations(study)[0]["records"] == [record]
    with np.load(study / "observations" / (record["id"] + ".npz")) as data:
        np.testing.assert_array_equal(data["times"], native["events"]["times"])


@pytest.mark.parametrize("corruption", ["missing_artifact", "wrong_events", "wrong_freeze", "changed_bytes", "target_access_flag"])
def test_annotation_rejects_incomplete_observations_before_target_access(observed_study, monkeypatch, corruption):
    study, record, _ = observed_study
    path = study / "observations_complete.json"
    marker = d.read(path)
    if corruption == "missing_artifact":
        marker["artifacts"].pop(next(iter(marker["artifacts"])))
    elif corruption == "wrong_events":
        marker["events"] += 1
    elif corruption == "wrong_freeze":
        marker["freeze_sha256"] = "wrong"
    elif corruption == "changed_bytes":
        (study / "observations" / (record["id"] + ".json")).write_text("[]")
    else:
        marker["reference_or_target_contents_read"] = True
    write_json(path, marker)
    original_read = d.read
    def guarded_read(path):
        assert "grouped_identity" not in str(path), "Target provenance opened before observation barrier"
        return original_read(path)
    monkeypatch.setattr(d, "read", guarded_read)
    with pytest.raises(ValueError):
        d.annotate(study)
    assert not (study / "annotations").exists()
