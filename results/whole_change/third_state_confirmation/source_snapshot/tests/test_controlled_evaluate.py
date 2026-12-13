import copy
import importlib.util
import inspect
import json
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="module")
def study():
    path = Path(__file__).resolve().parents[1] / "docs/research/whole_change_2026-12-06/controlled_evaluate.py"
    spec = importlib.util.spec_from_file_location("controlled_evaluate_audit", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def clip(pattern="ABA", anchor="major"):
    a, b = ("C:maj", "C:min") if anchor == "major" else ("C:min", "C:maj")
    reference = [(0, .5, "N"), (.5, 2, a), (2, 3.5, b), (3.5, 5, a), (5, 5.5, "N")]
    if pattern == "AAA":
        reference = [(0, .5, "N"), (.5, 5, a), (5, 5.5, "N")]
    return {"id": f"{anchor}-{pattern}", "anchor_source": anchor, "pair_id": "same-source-pair",
            "cross_instrument_group": "E1-08", "instrument": "synthetic-test", "fingering": "E1",
            "quality": anchor, "pattern": pattern, "middle_seconds": 1.5, "reattack": "none",
            "paired_label_contrast": anchor + "-m150-none", "sample_rate": 44100,
            "attack_samples": [22050, 88200, 154350], "chord_span_seconds": [.5, 5.0],
            "reference_intervals": reference, "duration_seconds": 5.5,
            "true_changes": [[2, a, b], [3.5, b, a]] if pattern == "ABA" else []}


def evidence(study):
    times = np.array([.5, 2, 2.5, 3.5])
    path = np.array([0, 12, 12, 0])
    neural = np.zeros((4, 24))
    neural[np.arange(4), path] = 1
    projection = np.zeros_like(neural)
    projection[:, 0] = [.2, 1, 1, .2]
    projection[:, 12] = [.5, .4, .4, .5]
    saved = dict(times=times, neural=neural, projection=projection, path_joint_model=path)
    frame_times = np.arange(550) / 100
    frame_scores = np.zeros((550, 24))
    frame_scores[:, 0] = .4
    frame_scores[:, 12] = .1
    frames = dict(times=frame_times, chord_scores=frame_scores, fps=100.,
                  chord_labels=np.asarray(study.LABELS[:24]))
    return saved, frames


def test_predictor_has_no_construction_target_argument_and_order_does_not_change_paths(study):
    assert tuple(inspect.signature(study.predict_methods).parameters) == (
        "features", "times", "scores", "config", "method_order")
    times = np.array([.5, 2., 3.5])
    scores = np.zeros((3, 24))
    scores[np.arange(3), [0, 12, 0]] = 1
    chroma = np.zeros((12, 12))
    chroma[[0, 4, 7]] = 1 / np.sqrt(3)
    features = dict(times=np.linspace(0, 5.5, 12), chroma=chroma, rms=np.ones(12), duration=5.5)
    first = study.predict_methods(features, times, scores, {"silence_db": -45}, study.METHODS)
    second = study.predict_methods(features, times, scores, {"silence_db": -45}, tuple(reversed(study.METHODS)))
    assert first[0] == second[0]
    np.testing.assert_array_equal(first[1]["joint_model"], [0, 12, 0])
    assert first[0]["joint_model"] == [(0., .5, "N"), (.5, 2., "C:maj"),
                                        (2., 3.5, "C:min"), (3.5, 5.5, "C:maj")]
    assert set(first[3]["decoder_seconds"]) == set(study.METHODS)


def test_zero_onsets_keeps_all_n_and_still_runs_projection(study):
    chroma = np.zeros((12, 8))
    chroma[[0, 4, 7]] = 1 / np.sqrt(3)
    features = dict(times=np.linspace(0, 5.5, 8), chroma=chroma, rms=np.ones(8), duration=5.5)
    predictions, paths, projection, _ = study.predict_methods(
        features, np.empty(0), np.empty((0, 24)), {}, study.METHODS)
    assert projection.shape == (0, 24)
    assert predictions["joint_model"] == predictions["relative"] == [(0, 5.5, "N")]
    assert predictions["projection_viterbi"] == [(0, 5.5, "C:maj")]
    assert paths["joint_model"].size == paths["relative"].size == 0
    target = clip()
    metric = study.evaluate_intervals(target["reference_intervals"], predictions["joint_model"], 5.5)
    assert metric["scoreable_seconds"] == metric["chord_to_n_seconds"] == 4.5
    assert metric["excluded_seconds"] == 1 and metric["duration_accuracy"] == 0
    assert metric["change_reference_count"] == 2 and metric["change_matches"] == 0
    assert study.compute_observables(dict(times=np.empty(0), neural=np.empty((0, 24)),
                                          path_joint_model=np.empty(0, dtype=int)), {}, 5.5) == []


def test_padding_overlap_does_not_change_observed_run_evidence(study):
    saved, frames = evidence(study)
    observed = study.compute_observables(saved, frames, 5.5)
    before = copy.deepcopy(observed)
    target = clip()
    predictions = study.path_intervals(saved["times"], saved["path_joint_model"], 5.5)
    metric = study.evaluate_intervals(target["reference_intervals"], predictions, 5.5)
    rows = study.annotate_observables(observed, metric, target["reference_intervals"], 5.5)
    assert observed == before
    episode = next(r for r in rows if r["is_aba"])
    assert episode["excursion_category"] == "true_excursion"
    assert episode["centre_start"] == 2 and episode["centre_end"] == 3.5
    assert episode["right_end"] == 5.5
    assert episode["right_chord_overlap_seconds"] == 1.5
    assert episode["right_padding_overlap_seconds"] == .5
    assert episode["left_padding_overlap_seconds"] == episode["centre_padding_overlap_seconds"] == 0
    assert episode["any_padding_overlap"]
    assert episode["projection_centre_margin"] == pytest.approx(-.6)
    assert episode["projection_right_margin"] == pytest.approx(.3)
    assert episode["whole_run_nonpositive"] and episode["absolute_inner_negative"]
    assert episode["isolated_effect"] == "harms"
    assert episode["isolated_correct_seconds_delta"] == -1.5
    assert episode["matched_ends_removed"] == 2


def test_same_observed_excursion_helps_aaa_but_harms_aba(study):
    saved, frames = evidence(study)
    observed = study.compute_observables(saved, frames, 5.5)
    prediction = study.path_intervals(saved["times"], saved["path_joint_model"], 5.5)
    effects = {}
    for pattern in ("AAA", "ABA"):
        target = clip(pattern)
        metric = study.evaluate_intervals(target["reference_intervals"], prediction, 5.5)
        rows = study.annotate_observables(observed, metric, target["reference_intervals"], 5.5)
        effects[pattern] = next(r for r in rows if r["is_aba"])
    assert effects["AAA"]["excursion_category"] == "false_excursion"
    assert effects["AAA"]["isolated_effect"] == "improves"
    assert effects["AAA"]["isolated_correct_seconds_delta"] == 1.5
    assert effects["AAA"]["matched_ends_removed"] == 0
    assert effects["ABA"]["isolated_effect"] == "harms"
    assert effects["AAA"]["local_projection_contrast"] == effects["ABA"]["local_projection_contrast"]


def test_missing_initial_attack_is_retained_and_latency_is_measured(study):
    target = clip()
    missing = study.attack_diagnostics([], [(0, 5.5, "N")], target)
    assert missing["missed_attacks"] == 3 and missing["matched_attacks"] == 0
    assert not missing["initial_attack_detected"]
    assert missing["first_chord_time"] is missing["first_n_to_chord_time"] is None
    measured = study.attack_diagnostics([.52, 3.48], [(0, .7, "N"), (.7, 5.5, "C:maj")], target)
    assert measured["matched_attacks"] == 2 and measured["missed_attacks"] == 1
    assert measured["initial_attack_latency_seconds"] == pytest.approx(.02)
    assert measured["first_chord_latency_seconds"] == pytest.approx(.2)
    assert measured["first_n_to_chord_time"] == .7


def test_short_real_excursion_keeps_two_edges_and_nonempty_stable_core(study):
    reference = [(0, .5, "N"), (.5, 2, "C:maj"), (2, 2.5, "C:min"),
                 (2.5, 4, "C:maj"), (4, 4.5, "N")]
    prediction = [(0, .6, "N"), (.6, 2, "C:maj"), (2, 2.5, "C:min"), (2.5, 4.5, "C:maj")]
    metric = study.evaluate_intervals(reference, prediction, 4.5)
    assert metric["scoreable_seconds"] == 3.5
    assert metric["correct_seconds"] == pytest.approx(3.4)
    assert metric["chord_to_n_seconds"] == pytest.approx(.1)
    assert metric["stable_seconds"] == pytest.approx(2.9)
    assert metric["change_matches"] == metric["change_reference_count"] == 2


def metric_rows(study):
    rows = []
    for anchor in ("major", "minor"):
        for pattern in ("AAA", "ABA"):
            target = clip(pattern, anchor)
            prediction = target["reference_intervals"]
            metric = study.evaluate_intervals(target["reference_intervals"], prediction, 5.5)
            attacks = study.attack_diagnostics([.5, 2, 3.5], prediction, target)
            for method in study.METHODS:
                rows.append({**{k: target[k] for k in study.IDENTITY_KEYS}, "method": method,
                             **metric, **attacks, "both_true_edges_retained": study.both_edges_retained(metric, target)})
    return rows


def test_reciprocal_anchors_stay_in_one_source_pair_and_contrasts_remain_paired(study):
    rows = metric_rows(study)
    groups = study.aggregate_results(rows)
    pair_rows = [r for r in groups if r["scope"] == "source_pair"]
    assert len(pair_rows) == 3
    for row in pair_rows:
        assert row["source_pairs"] == 1 and row["directed_anchors"] == 2
        assert row["audio_files"] == 4
        assert row["true_excursion_clips"] == row["both_true_edges_retained"] == 2
    contrasts = study.paired_contrasts(rows)
    assert len(contrasts["label_pairs"]) == 6
    assert len(contrasts["method_pairs"]) == 8
    assert {r["pair_id"] for r in contrasts["label_pairs"]} == {"same-source-pair"}
    assert all(r["delta_duration_accuracy"] == 0 for r in contrasts["method_pairs"])
    with pytest.raises(ValueError, match="Incomplete or repeated"):
        study.paired_contrasts(rows[:-1])


def saved_external(study, folder, empty=False):
    target = {**clip(), "sample_rate": 44100}
    expected = dict(source_sha256={"model.py": "source-hash"}, checkpoint_sha256="checkpoint-hash",
                    adapter_sha256="adapter-hash", chord_labels=list(study.LABELS[:24]),
                    sample_rate=16000, fps=100., segment_seconds=10.)
    metadata = {**expected, "audio_sha256": "audio-hash", "onset_threshold": .3,
                "duration": 5.5, "original_sample_rate": 44100,
                "events": 0 if empty else 1, "retained_frames": 550, "raw_frames": 1001}
    frame_scores = np.zeros((550, 24), dtype=np.float32)
    frame_scores[:, 0] = .8
    frame_times = np.arange(550) / 100
    indices = np.array([], dtype=int) if empty else np.array([50])
    events = dict(times=indices / 100, indices=indices, chord_scores=frame_scores[indices],
                  labels=np.array([] if empty else ["C:maj"]), chord_labels=np.asarray(study.LABELS[:24]))
    frames = dict(times=frame_times, chord_scores=frame_scores,
                  chord_labels=np.asarray(study.LABELS[:24]), fps=100., duration=5.5)
    folder.mkdir()
    (folder / "metadata.json").write_text(json.dumps(metadata))
    np.savez(folder / "events.npz", **events)
    np.savez(folder / "frames.npz", **frames)
    study.save_intervals(folder / "prediction.csv", [(0, 5.5, "N")] if empty else
                         [(0, .5, "N"), (.5, 5.5, "C:maj")])
    return target, expected, metadata, events, frames


def test_saved_external_zero_event_outputs_are_valid(study, tmp_path):
    folder = tmp_path / "external"
    target, expected, *_ = saved_external(study, folder, empty=True)
    events, frames, _, prediction = study.validate_external(folder, target, "audio-hash", expected)
    assert events["chord_scores"].shape == (0, 24)
    assert frames["chord_scores"].shape == (550, 24)
    assert prediction == [(0, 5.5, "N")]


@pytest.mark.parametrize("mismatch", ["audio", "checkpoint", "event_score", "frame_grid"])
def test_saved_external_rejects_mismatched_provenance_or_geometry(study, tmp_path, mismatch):
    folder = tmp_path / "external"
    target, expected, metadata, events, frames = saved_external(study, folder)
    study.validate_external(folder, target, "audio-hash", expected)
    if mismatch == "audio":
        metadata["audio_sha256"] = "other-audio"
    elif mismatch == "checkpoint":
        metadata["checkpoint_sha256"] = "other-checkpoint"
    elif mismatch == "event_score":
        events["chord_scores"][0, 0] = .7
    else:
        frames["times"][50] += .000001
    (folder / "metadata.json").write_text(json.dumps(metadata))
    np.savez(folder / "events.npz", **events)
    np.savez(folder / "frames.npz", **frames)
    with pytest.raises(ValueError):
        study.validate_external(folder, target, "audio-hash", expected)


def test_subframe_end_event_is_checked_against_uncropped_output(study, tmp_path):
    folder = tmp_path / "external"
    target, expected, metadata, events, _ = saved_external(study, folder)
    events["times"] = np.array([5.499])
    events["indices"] = np.array([550])
    raw = np.zeros((1001, 24), dtype=np.float32)
    raw[550] = events["chord_scores"][0]
    np.savez(folder / "events.npz", **events)
    np.savez(folder / "raw_outputs.npz", chords_output=raw, fps=100.)
    saved, _, _, _ = study.validate_external(folder, target, "audio-hash", expected)
    assert saved["indices"].tolist() == [550]
    raw[550, 0] = .2
    np.savez(folder / "raw_outputs.npz", chords_output=raw, fps=100.)
    with pytest.raises(ValueError, match="Cropped-edge"):
        study.validate_external(folder, target, "audio-hash", expected)


def test_absent_observations_have_explicit_zero_counterexample_denominators(study):
    summaries = study.failure_reports(metric_rows(study), [])
    overall = [r for r in summaries if r["scope"] == "overall"]
    assert {r["padding_stratum"] for r in overall} == {"all", "without_padding", "with_padding"}
    for row in overall:
        assert row["clips_in_scope"] == 4
        assert row["clips_with_observations"] == row["transition_rows"] == 0
        assert row["correct_transition_denominator"] == row["true_excursion_denominator"] == 0
        assert row["correct_transitions_nonpositive_local"] == row["true_excursions_nonpositive_whole_run"] == 0
