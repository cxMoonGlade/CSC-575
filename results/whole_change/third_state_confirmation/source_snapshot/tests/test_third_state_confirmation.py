"""Semantic checks for the prospective runner; no selected audio is opened."""
import copy
import importlib.util
import inspect
import json
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="module")
def study():
    path = Path(__file__).resolve().parents[1] / "docs/research/whole_change_2026-12-06/third_state_confirmation.py"
    spec = importlib.util.spec_from_file_location("prospective_study_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def records():
    result = []
    for cohort, names in (("klangio_primary", range(40)), ("klangio_constant_control", [4011])):
        for number in names:
            recording = f"recording_{number}"
            for channel in ("phone", "line"):
                identifier = f"{recording}_{channel}"
                result.append({"id": identifier, "recording": recording, "channel": channel,
                    "cohort": cohort, "dataset": "klangio", "group_id": recording,
                    "piece_id": None, "tempo": None, "genre": None,
                    "audio": f"synthetic/{identifier}.wav", "annotation": f"synthetic/{recording}.strums", "duration_seconds": 3.})
    for piece in range(64):
        for tempo in ("slow", "fast"):
            identifier, group = f"idmt_ibanez_{tempo}_synthetic_{piece}", f"synthetic_{piece}"
            result.append({"id": identifier, "recording": identifier, "channel": "ibanez",
                "cohort": "idmt_ibanez", "dataset": "idmt", "group_id": group,
                "piece_id": group, "tempo": tempo, "genre": "synthetic",
                "audio": f"synthetic/{identifier}.wav", "annotation": f"synthetic/{identifier}.csv", "duration_seconds": 3.})
    return result


def context():
    return {"source_sha256": {"model.py": "abc"}, "checkpoint_sha256": "ckpt", "adapter_sha256": "adapter",
            "chord_labels": ["C:maj"], "sample_rate": 16000, "fps": 100., "segment_seconds": 10., "device": "cuda", "cpu_threads": 1}


def test_exact_three_cohort_pair_coverage_including_the_metadata_only_selection(study):
    selected = json.loads((study.DATA / "selection.json").read_text())
    assert selected["status"] == "metadata_only"
    study.validate_records(selected["records"])
    rows = records()
    study.validate_records(rows)
    for broken in (rows[:-1], rows + rows[:1], rows[1:] + rows[1:2]):
        with pytest.raises(ValueError):
            study.validate_records(broken)
    wrong = copy.deepcopy(rows)
    wrong[-1]["tempo"] = "slow"
    with pytest.raises(ValueError, match="tempo pair"):
        study.validate_records(wrong)


def test_manifest_retains_all_records_and_never_embeds_reference_intervals(study):
    rows = records()
    for row in rows:
        row.update(sample_rate=44100, audio_sha256="a" * 64, annotation_sha256="b" * 64,
                   header={"frames": 132300, "sample_rate": 44100, "channels": 1, "format": "WAV", "subtype": "PCM_16", "duration_seconds": 3.},
                   reference_intervals=[[0., 3., "N"]])
    receipt = {"schema": "third_state_acquisition_receipt_v1", "status": "complete", "records": rows}
    saved = copy.deepcopy(receipt)
    manifest = study.manifest_from_receipt(receipt, {"fft": 4096}, context())
    assert len(manifest["records"]) == 210
    assert [r["id"] for r in manifest["records"]] == [r["id"] for r in rows]
    assert all("reference_intervals" not in r for r in manifest["records"])
    assert manifest["threshold"] == .3 and manifest["primary_cohorts"] == study.PRIMARY_COHORTS
    assert receipt == saved
    bad = copy.deepcopy(receipt)
    bad["records"][0]["duration_seconds"] += .1
    with pytest.raises(ValueError, match="header"):
        study.manifest_from_receipt(bad, {}, context())


def test_prediction_pass_finishes_before_any_reference_callback(study):
    calls = []
    def predict(row):
        calls.append(("predict", row))
        return {"row": row}
    def score(row, cost):
        assert cost == {"row": row}
        calls.append(("score", row))
    costs = study.prediction_then_scoring([0, 1, 2], predict, score, lambda costs: calls.append(("complete", len(costs))))
    assert calls == [("predict", 0), ("predict", 1), ("predict", 2), ("complete", 3), ("score", 0), ("score", 1), ("score", 2)]
    assert len(costs) == 3


def test_a_failed_prediction_pass_cannot_start_scoring(study):
    calls = []
    def predict(row):
        calls.append(("predict", row))
        if row == 1:
            raise ValueError("synthetic prediction failure")
        return {}
    with pytest.raises(ValueError, match="synthetic"):
        study.prediction_then_scoring([0, 1, 2], predict, lambda *x: calls.append("score"), lambda *x: calls.append("complete"))
    assert calls == [("predict", 0), ("predict", 1)]


def synthetic_prediction(study, empty=False):
    from chordrec.model import chord_templates
    templates = chord_templates()
    anchor = templates[0] + .8 * templates[1]
    anchor /= np.linalg.norm(anchor)
    features = {"chroma": np.column_stack([anchor, templates[7], anchor]), "times": np.array([.5, 1.5, 2.5]),
                "rms": np.ones(3), "duration": 3.}
    times = np.array([]) if empty else np.array([0., 1., 2.])
    neural = np.zeros((len(times), 24))
    if len(times):
        neural[np.arange(3), [0, 1, 0]] = 1.
    return times, study.predict_methods(features, times, neural, {})


def test_six_predictors_take_acoustic_arguments_and_retain_empty_events(study):
    assert tuple(inspect.signature(study.predict_methods).parameters) == ("features", "times", "scores", "config")
    times, (predictions, paths, projection, evidence, costs, checks) = synthetic_prediction(study, empty=True)
    assert set(predictions) == set(paths) == set(costs["decoder_seconds"]) == set(study.METHODS)
    assert projection.shape == (0, 24)
    for method in set(study.METHODS) - {"projection_viterbi8"}:
        assert predictions[method] == [(0.0, 3.0, "N")]
        assert paths[method].size == 0
    assert evidence["full_state_relabel"]["eligible_run_indices"] == []
    assert checks["full_state_relabel"]["retained_times"] == checks["third_state_veto"]["retained_times"] == []


def test_scoring_records_identity_damage_without_changing_decisions(study):
    times, (predictions, paths, projection, evidence, costs, checks) = synthetic_prediction(study)
    before = copy.deepcopy(evidence)
    reference = [(0., 1., "C:maj"), (1., 2., "C#:maj"), (2., 3., "C:maj")]
    rows, isolated, diagnostics, contrast, metrics = study.score_record(records()[0], reference, predictions, paths, times, evidence)
    assert evidence == before
    assert len(rows) == 6 and len(isolated) == 2 and len(diagnostics) == 1
    assert paths["full_state_relabel"].tolist() == [0, 7, 0]
    assert paths["third_state_veto"].tolist() == [0, 1, 0]
    assert metrics["full_state_relabel"]["boundary_matches"] == metrics["third_state_veto"]["boundary_matches"] == 2
    assert len(contrast["labelled_trace"]["lost"]) == 2
    assert contrast["timing_trace"]["lost"] == []
    assert diagnostics[0]["c_is_third"] and diagnostics[0]["eligible"]


def metric_rows(study, custom=None, zero_support=False):
    from chordrec.strum_metrics import evaluate_intervals
    from third_state_exposed_r2 import compare_metrics
    rows = []
    for index, record in enumerate(records()):
        reference = [(0., 3., "N" if zero_support and record["cohort"] == "idmt_ibanez" and index < 95 else "C:maj")]
        original = edited = [(0., 3., "C:maj")]
        if custom:
            reference, original, edited = custom(record, reference, original, edited)
        old = evaluate_intervals(reference, original, 3.)
        for method in study.METHODS:
            metric = evaluate_intervals(reference, edited if method in study.NEW_METHODS else original, 3.)
            rows.append({**record, "method": method, **metric, "original": old, **compare_metrics(old, metric)})
    return rows


def test_new_matches_cannot_offset_lost_identities_in_a_primary_cohort(study):
    aba = [(0., 1., "C:maj"), (1., 2., "G:maj"), (2., 3., "C:maj")]
    constant = [(0., 3., "C:maj")]
    def custom(record, reference, original, edited):
        if record["id"] == "recording_0_phone":
            return aba, aba, constant
        if record["id"] == "recording_1_phone":
            return aba, constant, aba
        if record["id"] == "recording_2_phone":
            return constant, [(0., .5, "C:maj"), (.5, .7, "F:maj"), (.7, 3., "C:maj")], constant
        return reference, original, edited
    summary, primary = study.aggregate_results(metric_rows(study, custom), records())
    outcome = primary["klangio_primary"]
    assert outcome["stable_switches_delta"] == -2 and outcome["correct_seconds_delta"] > 0
    assert outcome["labelled_matches_delta"] == outcome["timing_matches_delta"] == 0
    assert outcome["lost_labelled_identities"] == outcome["new_labelled_identities"] == 2
    assert outcome["lost_timing_identities"] == outcome["new_timing_identities"] == 2
    assert outcome["passes_joint_criterion"] and not outcome["strong_joint_criterion"]


def test_control_benefit_does_not_enter_primary_results(study):
    def custom(record, reference, original, edited):
        if record["cohort"] == "klangio_constant_control":
            original = [(0., .5, "C:maj"), (.5, .7, "F:maj"), (.7, 3., "C:maj")]
        return reference, original, edited
    summary, primary = study.aggregate_results(metric_rows(study, custom), records())
    assert all(row["stable_switches_delta"] == 0 and not row["strong_joint_criterion"] for row in primary.values())
    control = next(r for r in summary if r["scope"] == "cohort" and r["cohort"] == "klangio_constant_control" and r["method"] == "full_state_relabel")
    assert control["stable_switches_delta"] == -4 and control["every_file_duration_preserved"]
    assert control["audio_files"] == 2 and not control["primary_cohort"]
    assert set(primary) == {"klangio_primary", "idmt_ibanez"}


def test_zero_support_files_paired_groups_and_empty_branches_are_reported(study):
    rows = metric_rows(study, zero_support=True)
    summary, primary = study.aggregate_results(rows, records())
    assert primary["idmt_ibanez"]["zero_support_files"] == 13
    pieces = [r for r in summary if r["cohort"] == "idmt_ibanez" and r["scope"] == "source_group"]
    assert len(pieces) == 64 * 6 and all(r["audio_files"] == 2 for r in pieces)
    empty = [r for r in pieces if r["group"] == "synthetic_0"]
    assert all(r["duration_accuracy"] is None and r["strong_joint_criterion"] is None for r in empty)
    assert len([r for r in summary if r["cohort"] == "klangio_primary" and r["scope"] == "channel"]) == 2 * 6
    mechanism = study.mechanism_results([], [], records())
    assert len(mechanism["cohorts"]) == 3 and len(mechanism["isolated_branches"]) == 12
    assert all(not r["third_identity_action_tested_on_scoreable_material"] for r in mechanism["cohorts"])
    assert all(r["episodes"] == 0 for r in mechanism["isolated_branches"])
    with pytest.raises(ValueError, match="method rows"):
        study.aggregate_results(rows[:-1], records())


def test_frozen_context_hashes_and_actual_timing_dependencies_are_checked(study, tmp_path):
    original = context()
    equivalent = copy.deepcopy(original)
    equivalent["chord_labels"] = tuple(equivalent["chord_labels"])
    study.assert_context(equivalent, original)
    altered = copy.deepcopy(original)
    altered["cpu_threads"] = 2
    with pytest.raises(ValueError, match="cpu_threads"):
        study.assert_context(altered, original)
    path = tmp_path / "audio.bin"
    path.write_bytes(b"synthetic")
    hashes = {"audio.bin": study.digest(path)}
    study.verify_hashes(hashes, tmp_path)
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Frozen file changed"):
        study.verify_hashes(hashes, tmp_path)
    sources = study.source_files({"sources": {}})
    assert study.HERE / "third_state_timing.py" in sources
    assert study.ROOT / "docs/research/complementary_evidence_2026-12-04/time_methods.py" in sources
    assert study.ROOT / "chordrec/strum_external.py" in sources
