"""Synthetic checks of support, missing events and the prediction barrier."""
import copy
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "continued_source_study", ROOT / "docs/research/whole_change_2026-12-08/continued_source_study.py")
s = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(s)


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, allow_nan=False))


def test_common_projection_uses_complete_windows_and_preserves_mean_norm():
    # The boundary frames are deliberately dominant but their windows cross
    # the interval. The two retained frames contain different chord tones.
    times = np.array([.24, .25, .75, .76])
    chroma = np.zeros((12, 4))
    chroma[[2, 6, 9], 0] = 100.
    chroma[0, 1], chroma[4, 2] = 1., 1.
    chroma[[2, 6, 9], 3] = 100.
    indices, scores = s.common_projection(times, chroma, [0., 1.], halfwindow=.25)
    assert indices.tolist() == [1, 2]
    # C major includes both retained pitches, and D major includes neither.
    assert scores[s.LABELS.index("C:maj")] == pytest.approx(1 / np.sqrt(3))
    assert scores[s.LABELS.index("D:maj")] == 0.
    assert scores[s.LABELS.index("A:min")] == pytest.approx(1 / np.sqrt(3))
    changed = chroma.copy(); changed[:, [0, 3]] = 999.
    np.testing.assert_array_equal(
        s.common_projection(times, changed, [0., 1.], halfwindow=.25)[1], scores)


def test_default_window_uses_8192_samples_at_22050_hz():
    half = 4096 / 22050
    times = np.array([2. + half - 1e-7, 2. + half, 3. - half, 3. - half + 1e-7])
    kept, _ = s.common_projection(times, np.ones((12, 4)), [2., 3.])
    assert kept.tolist() == [1, 2]


def test_missing_support_is_null_but_zero_chroma_is_a_finite_tie():
    indices, scores = s.common_projection([.5], np.zeros((12, 1)), [0., .2], halfwindow=.25)
    assert indices.size == 0 and scores is None
    indices, scores = s.common_projection([.5], np.zeros((12, 1)), [0., 1.], halfwindow=.25)
    assert indices.tolist() == [0]
    np.testing.assert_array_equal(scores, np.zeros(24))


@pytest.mark.parametrize("case", ["nan_support", "nan_time", "nan_chroma", "negative_chroma", "unordered", "zero_window"])
def test_common_projection_rejects_invalid_geometry_or_features(case):
    times, chroma, support, half = np.array([.4, .6]), np.ones((12, 2)), [0., 1.], .2
    if case == "nan_support":
        support[1] = float("nan")
    elif case == "nan_time":
        times[1] = float("nan")
    elif case == "nan_chroma":
        chroma[0, 0] = float("nan")
    elif case == "negative_chroma":
        chroma[0, 0] = -.1
    elif case == "unordered":
        times = times[::-1]
    else:
        half = 0.
    with pytest.raises(ValueError):
        s.common_projection(times, chroma, support, halfwindow=half)


def test_event_matching_is_one_to_one_and_never_invents_missing_events():
    assert s.matched_event([]) == []
    matches = s.matched_event([.51, 1.899, 2.03, 2.08, 2.5])
    assert [(r["target"], r["index"]) for r in matches] == [(.5, 0), (2., 2)]
    assert matches[1]["error_seconds"] == pytest.approx(.03)
    assert s.matched_event([.51, 1.899, 2.101])[0]["target"] == .5
    assert len(s.matched_event([.55], targets=(.5, .6), tolerance=.1)) == 1


def test_correctness_does_not_confuse_agreement_with_correctness():
    assert s.correctness("C:maj", "C:maj", "F:maj") == "both_wrong"
    assert s.correctness("C:maj", "G:maj", "F:maj") == "both_wrong"
    assert s.correctness("F:maj", "F:maj", "F:maj") == "both_correct"
    assert s.correctness("F:maj", "C:maj", "F:maj") == "E_only_correct"
    assert s.correctness("C:maj", "F:maj", "F:maj") == "P_only_correct"
    assert s.correctness(None, "F:maj", "F:maj") == "missing_event"
    assert s.attribution("C:maj", "C:maj", "C:maj") == "old_and_new"
    assert s.attribution("C:maj", "C:maj", "F:maj") == "old"
    assert s.attribution("F:maj", "C:maj", "F:maj") == "new"
    assert s.attribution("D:maj", "C:maj", "F:maj") == "other"
    assert s.attribution(None, "C:maj", "F:maj") == "missing"


def test_source_intent_reference_keeps_early_removed_gap_and_partial_attack():
    clip = {"components": {
        "old": {"label": "C:maj", "fade_end_sample": int(1.5 * 44100)},
        "new": {"label": "F:maj", "natural_end_sample": int(4.3 * 44100),
                "mapped_last_xml_onset_seconds": 2.214}}}
    reference = s.source_intent_reference(clip)
    assert reference == [[0., .5, "N"], [.5, 2., "C:maj"], [2., 4.3, "F:maj"], [4.3, 4.5, "N"]]
    prediction = [(0., .5, "N"), (.5, 1.5, "C:maj"), (1.5, 2., "N"),
                  (2., 4.3, "F:maj"), (4.3, 4.5, "N")]
    metrics = s.evaluate_intervals(reference, prediction, 4.5)
    assert metrics["scoreable_seconds"] == pytest.approx(3.8)
    assert metrics["correct_seconds"] == pytest.approx(3.3)
    assert metrics["change_reference_count"] == 1
    # The intervening N breaks the original C-to-F labelled change.
    assert metrics["change_matches"] == 0
    assert metrics["stable_switches"] == 1
    post = s.evaluate_intervals([[2., 4.3, "F:maj"]], prediction, 4.5)
    assert post["stable_switches"] == 0


def diagnostic(condition, pscore):
    return {"pair_id": "pair", "condition": condition, "relation": "root_plus5",
            "instrument": "synthetic", "fingering": "E1",
            "native_correctness": "missing_event", "oracle_correctness": "both_correct",
            "native_E": None, "native_P": None, "oracle_E": "F:maj", "oracle_P": "F:maj" if pscore is not None else None,
            "new_event_time": None, "tuning": 0.,
            "oracle_E_scores": np.zeros(24).tolist(),
            "oracle_P_scores": None if pscore is None else np.full(24, pscore).tolist()}


def test_pair_report_keeps_two_contrasts_without_pure_effect_subtraction():
    rows = [diagnostic("retain", 9.), diagnostic("at_remove", 4.), diagnostic("early_remove", 1.)]
    paired = s.paired_diagnostics(rows)
    assert [(r["left"], r["right"]) for r in paired] == [("retain", "at_remove"), ("at_remove", "early_remove")]
    assert [r["oracle_P_max_abs_difference"] for r in paired] == [5., 3.]
    assert all("difference_in_differences" not in r and "pure_effect" not in r for r in paired)
    rows[1]["oracle_P_scores"] = None
    paired = s.paired_diagnostics(rows)
    assert all(r["oracle_P_max_abs_difference"] is None for r in paired)
    with pytest.raises(ValueError):
        s.paired_diagnostics(rows[:2])


def test_pair_reports_reject_duplicate_condition_rows():
    rows = [diagnostic(c, 1.) for c in s.CONDITIONS]
    with pytest.raises(ValueError):
        s.paired_diagnostics(rows + [copy.deepcopy(rows[0])])


def test_paired_metrics_trace_reference_identity_not_prediction_timestamp():
    rows = []
    for i, condition in enumerate(s.CONDITIONS):
        row = {"pair_id": "pair", "method": "joint_model", "condition": condition,
               "relation": "root_plus5", "instrument": "synthetic", "fingering": "E1",
               "correct_seconds": float(i + 1), "duration_accuracy": (i + 1) / 4,
               "stable_switches": 2 - i, "change_matches": int(i < 2), "boundary_matches": 1,
               "post_correct_seconds": float(i), "post_duration_accuracy": i / 3,
               "post_stable_switches": int(i < 2)}
        row["change_pairs"] = ([{"reference_time": 2., "prediction_time": [1.98, 2.04][i],
                                 "before": "C:maj", "after": "F:maj"}] if i < 2 else [])
        row["boundary_pairs"] = [{"reference_time": 2., "prediction_time": [1.98, 2.04, 2.08][i],
                                  "before": None, "after": None}]
        rows.append(row)
    paired = s.paired_metrics(rows)
    assert paired[0]["change_old_lost"] == paired[0]["change_new_gained"] == []
    assert paired[1]["delta_correct_seconds"] == 1.
    assert paired[1]["delta_stable_switches"] == -1
    assert paired[1]["change_old_lost"] == [[2., "C:maj", "F:maj"]]
    assert paired[1]["boundary_old_lost"] == paired[1]["boundary_new_gained"] == []
    assert paired[1]["delta_change_matches"] == -1
    assert paired[0]["delta_post_stable_switches"] == 0
    assert paired[1]["delta_post_stable_switches"] == -1
    assert all(r["delta_direction"] == "right minus left" for r in paired)
    with pytest.raises(ValueError):
        s.paired_metrics(rows + [copy.deepcopy(rows[0])])


@pytest.fixture
def synthetic_run(tmp_path, monkeypatch, request):
    """Write synthetic arrays; no source audio or model is opened."""
    import chordrec.projection as projection

    monkeypatch.setattr(s, "ROOT", tmp_path)
    monkeypatch.setattr(s, "OUTPUT", tmp_path / "study")
    monkeypatch.setattr(s, "environment", lambda: {"synthetic": True})
    output = s.OUTPUT
    output.mkdir()
    sources = [{"source_id": "old", "label": "C:maj", "instrument": "synthetic", "fingering": "E1"},
               {"source_id": "new", "label": "F:maj", "instrument": "synthetic", "fingering": "E1"}]
    clips = []
    empty_support = getattr(request, "param", {}).get("empty_support", False)
    for relation, new_id in (("root_plus5", "new"), ("repeat", "old")):
        for condition in s.CONDITIONS:
            new_label = "F:maj" if new_id == "new" else "C:maj"
            clips.append({"id": f"{relation}__{condition}", "pair_id": relation,
                          "relation": relation, "condition": condition,
                          "old_source": "old", "new_source": new_id,
                          "oracle_common_interval_seconds": [2.49, 2.5] if empty_support else [2.2, 2.75],
                          "components": {"old": {"label": "C:maj"},
                                         "new": {"label": new_label, "natural_end_sample": int(4.3 * 44100)}}})
    design = {"source_records": sources, "clips": clips, "projection_config": {},
              "processing_order": [c["id"] for c in clips],
              "source_intent_references": {c["id"]: s.source_intent_reference(c) for c in clips}}
    write_json(output / "design.json", design)
    contract = tmp_path / "synthetic_contract.txt"
    contract.write_text("fixed synthetic input")
    write_json(output / "freeze.json", {"inputs": s.ledger([output / "design.json", contract]), "external_inputs": {}})
    audio = output / "audio"
    audio.mkdir()
    render_rows, external_rows = [], []
    frame_times = np.arange(450) / 100
    for clip in clips:
        key = clip["id"]
        path = audio / (key + ".wav")
        path.write_bytes(b"synthetic fixture; extraction is mocked")
        render_rows.append({"id": key, "audio": s.rel(path), "audio_sha256": s.digest(path)})
        folder = output / "external" / key
        folder.mkdir(parents=True)
        missed = clip["relation"] == "root_plus5"
        times = np.array([]) if missed else np.array([.5, 2.])
        neural = np.zeros((len(times), 24)); neural[:, 0] = 1.
        frames = np.zeros((len(frame_times), 24)); frames[:, 5 if missed else 0] = 1.
        np.savez(folder / "events.npz", times=times, chord_scores=neural)
        np.savez(folder / "frames.npz", times=frame_times, chord_scores=frames)
        np.savez(folder / "raw_outputs.npz", chords_output=frames)
        (folder / "events.csv").write_text("time,action,label,index\n")
        s.save_intervals(folder / "prediction.csv", s.path_intervals(times, np.zeros(len(times), dtype=int), 4.5))
        write_json(folder / "metadata.json", {"audio_sha256": s.digest(path), "events": len(times)})
        external_rows.append({"id": key})
    write_json(output / "render_run.json", {"rows": render_rows, "freeze_sha256": s.digest(output / "freeze.json")})
    write_json(output / "external/run.json", {
        "rows": external_rows, "freeze_sha256": s.digest(output / "freeze.json"),
        "inputs": s.ledger([output / "render_run.json", *audio.glob("*.wav")]),
        "outputs": s.ledger(p for p in (output / "external").rglob("*") if p.is_file())})
    calls = []

    def extracted(path, config):
        calls.append(Path(path).stem)
        times = np.arange(194) * 512 / 22050
        chroma = np.zeros((12, len(times)))
        chroma[[0, 5, 9] if Path(path).stem.startswith("root_plus5") else [0, 4, 7]] = 1 / np.sqrt(3)
        return {"times": times, "harmonic": chroma, "rms": np.ones(len(times)),
                "tuning": .125 if "retain" in Path(path).stem else -.125, "duration": 4.5}

    monkeypatch.setattr(projection, "extract_projected_features", extracted)
    return {"output": output, "design": design, "calls": calls, "contract": contract}


def test_synthetic_observe_evaluate_retains_missing_native_and_full_denominators(synthetic_run, monkeypatch):
    output, design = synthetic_run["output"], synthetic_run["design"]
    with monkeypatch.context() as guard:
        guard.setattr(s, "evaluate_intervals", lambda *a, **k: pytest.fail("Scoring before prediction completion"))
        guard.setattr(s, "common_projection", lambda *a, **k: pytest.fail("Oracle readout during prediction"))
        s.observe()
    assert synthetic_run["calls"] == design["processing_order"]
    run = s.read(output / "predictions/run.json")
    assert run["reference_metrics_computed"] is False
    assert len(run["outputs"]) == 6 * 4
    for row in run["rows"]:
        assert set(row["decoder_seconds"]) == set(s.METHODS)
        assert row["feature_extraction_including_io_resampling_seconds"] >= 0.
    s.evaluate()
    rows = s.read(output / "evaluation/per_clip.json")
    diagnostics = s.read(output / "evaluation/diagnostics.json")
    assert len(rows) == 18 and len(diagnostics) == 6
    for row in rows:
        assert row["scoreable_seconds"] == pytest.approx(3.8)
        assert row["post_scoreable_seconds"] == pytest.approx(2.3)
        assert row["post_stable_switches"] == 0
        if row["relation"] == "root_plus5" and row["method"] in ("joint_model", "raw_P"):
            assert row["correct_seconds"] == 0. and row["post_correct_seconds"] == 0.
            assert row["change_reference_count"] == 1 and row["change_matches"] == 0
            assert s.read_intervals(output / "predictions" / row["id"] / (row["method"] + ".csv")) == [(0., 4.5, "N")]
        if row["relation"] == "repeat":
            assert row["correct_seconds"] == pytest.approx(3.8)
            assert row["change_reference_count"] == 0 and row["stable_switches"] == 0
    for row in diagnostics:
        if row["relation"] == "root_plus5":
            assert row["native_E"] is None and row["native_P"] is None
            assert row["native_correctness"] == "missing_event"
            assert row["oracle_E"] == row["oracle_P"] == "F:maj"
            assert row["oracle_correctness"] == "both_correct"
        else:
            assert row["native_E_attribution"] == row["native_P_attribution"] == "old_and_new"
            assert len(row["attack_matches"]) == 2
    summaries = s.read(output / "evaluation/summaries.json")
    overall = [r for r in summaries["rows"] if r["scope"] == "overall"]
    assert len(overall) == 9
    assert all(r["clips"] == 2 and r["scoreable_seconds"] == pytest.approx(7.6) for r in overall)
    final = s.read(output / "evaluation/run.json")
    assert final["candidate_fitted"] is False and final["model_selected"] is False
    assert final["oracle_scores_are_diagnostics_only"] is True


@pytest.mark.parametrize("synthetic_run", [{"empty_support": True}], indirect=True)
def test_empty_oracle_support_does_not_erase_native_or_metric_rows(synthetic_run):
    s.observe()
    s.evaluate()
    output = synthetic_run["output"]
    rows = s.read(output / "evaluation/diagnostics.json")
    assert len(rows) == 6
    for row in rows:
        assert row["oracle_P"] is None and row["oracle_P_scores"] is None
        assert row["oracle_P_frame_indices"] == []
        assert row["oracle_correctness"] == "missing_common_projection_support"
        assert row["native_correctness"] == ("both_correct" if row["relation"] == "repeat" else "missing_event")
    assert len(s.read(output / "evaluation/per_clip.json")) == 18
    assert all(r["oracle_P_max_abs_difference"] is None for r in s.read(output / "evaluation/paired_diagnostics.json"))


@pytest.mark.parametrize("stage", ["external", "predictions"])
@pytest.mark.parametrize("corruption", ["missing_ledger_entry", "duplicate_id", "wrong_freeze", "changed_file", "changed_input"])
def test_completion_barrier_rejects_corruption_before_any_evaluation(synthetic_run, monkeypatch, stage, corruption):
    output = synthetic_run["output"]
    if stage == "predictions":
        s.observe()
    marker = output / stage / "run.json"
    run = s.read(marker)
    if corruption == "missing_ledger_entry":
        run["outputs"].pop(next(iter(run["outputs"])))
    elif corruption == "duplicate_id":
        run["rows"][-1]["id"] = run["rows"][0]["id"]
    elif corruption == "wrong_freeze":
        run["freeze_sha256"] = "0" * 64
    elif corruption == "changed_file":
        (s.ROOT / next(iter(run["outputs"]))).write_bytes(b"changed")
    else:
        run["inputs"][next(iter(run["inputs"]))] = "0" * 64
    write_json(marker, run)
    monkeypatch.setattr(s, "evaluate_intervals", lambda *a, **k: pytest.fail("Evaluation crossed an incomplete barrier"))
    with pytest.raises(ValueError):
        s.observe() if stage == "external" else s.evaluate()
    assert not (output / "evaluation").exists()
    if stage == "external":
        assert not (output / "predictions").exists()
        assert synthetic_run["calls"] == []


def test_frozen_input_mutation_stops_before_feature_extraction(synthetic_run):
    synthetic_run["contract"].write_text("changed after freeze")
    with pytest.raises(ValueError, match="Frozen input differs"):
        s.observe()
    assert synthetic_run["calls"] == []
    assert not (synthetic_run["output"] / "predictions").exists()


def test_no_prediction_completion_marker_means_no_evaluation(synthetic_run, monkeypatch):
    monkeypatch.setattr(s, "evaluate_intervals", lambda *a, **k: pytest.fail("Partial predictions were evaluated"))
    with pytest.raises(FileNotFoundError):
        s.evaluate()
    assert not (synthetic_run["output"] / "evaluation").exists()


def test_official_path_disagreement_stops_without_completion(synthetic_run):
    output = synthetic_run["output"]
    key = synthetic_run["design"]["processing_order"][0]
    prediction = output / "external" / key / "prediction.csv"
    s.save_intervals(prediction, [(0., 4.5, "F:maj")])
    marker = output / "external/run.json"
    run = s.read(marker)
    run["outputs"][s.rel(prediction)] = s.digest(prediction)
    write_json(marker, run)
    with pytest.raises(ValueError, match="Reconstructed joint output differs"):
        s.observe()
    assert not (output / "predictions/run.json").exists()
    assert not (output / "evaluation").exists()
