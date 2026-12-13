import copy
import importlib.util
import inspect
import json
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="module")
def study():
    path = Path(__file__).resolve().parents[1] / "docs/research/whole_change_2026-12-06/anchored_study.py"
    spec = importlib.util.spec_from_file_location("anchored_study_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def records():
    return [{"id": f"idmt_{tempo}_piece_{piece}", "piece_id": f"piece_{piece}",
             "tempo": tempo, "genre": "synthetic"}
            for tempo in ("slow", "fast") for piece in range(64)]


def test_all_inventory_files_are_paired_including_zero_support(study):
    inventory = json.loads(study.INVENTORY.read_text())
    rows = [{**r, "id": f"idmt_{r['tempo']}_{r['piece_id']}"} for r in inventory["records"]]
    groups = study.validate_pairs(rows)
    assert len(rows) == 128 and len(groups) == 64
    assert sum(r["zero_chord_support"] for r in rows) == 13
    assert len(study.validate_pairs(records())) == 64
    for bad in (rows[:-1], rows + rows[:1], rows[1:] + rows[1:2]):
        with pytest.raises(ValueError, match="Incomplete or repeated"):
            study.validate_pairs(bad)


def test_four_predictors_accept_only_acoustic_arrays_and_keep_zero_events(study):
    assert tuple(inspect.signature(study.predict_methods).parameters) == ("features", "times", "scores", "config")
    chroma = np.zeros((12, 10))
    chroma[[0, 4, 7]] = 1 / np.sqrt(3)
    features = {"chroma": chroma, "times": np.linspace(0, 3, 10), "rms": np.ones(10), "duration": 3.}
    predictions, paths, projection, evidence, costs = study.predict_methods(
        features, np.empty(0), np.empty((0, 24)), {})
    assert set(predictions) == set(study.METHODS)
    assert set(costs["decoder_seconds"]) == set(study.METHODS)
    assert projection.shape == (0, 24)
    for method in ("joint_model", "relative", "anchored_excursion"):
        assert predictions[method] == [(0, 3., "N")]
        assert len(paths[method]) == 0
    assert predictions["projection_viterbi8"] == [(0, 3., "C:maj")]
    assert evidence["runs"] == evidence["aba_rows"] == evidence["selected_run_indices"] == []


def candidate(study, selected=True, double=False):
    from chordrec.complement_decode import path_intervals
    from chordrec.whole_decode import anchored_excursion_path
    original = np.array([0, 12, 0, 12, 0] if double else [0, 12, 0])
    times = np.arange(len(original)) + .5
    neural = np.zeros((len(times), 24))
    neural[np.arange(len(times)), original] = 1
    projection = np.zeros_like(neural)
    projection[:, 0] = 1
    projection[:, 12] = np.where(original == 0, .8, .1 if selected else .9)
    duration = len(times) + .5
    edited, evidence = anchored_excursion_path(times, neural, projection, duration)
    paths = {method: edited if method == "anchored_excursion" else original.copy() for method in study.METHODS}
    predictions = {method: path_intervals(times, path, duration) for method, path in paths.items()}
    return times, paths, predictions, evidence, duration


def test_shared_anchors_remove_exactly_four_edges_and_isolated_effects_add(study):
    times, paths, predictions, evidence, duration = candidate(study, double=True)
    before = copy.deepcopy(evidence)
    reference = [(0, duration, "C:maj")]
    metrics, rows, checks = study.effects(reference, predictions, paths, times, evidence, duration)
    assert evidence == before
    assert evidence["selected_run_indices"] == [1, 3]
    assert len(checks["removed_edges"]) == 4
    assert checks["new_edges_subset_old"] and checks["removed_equals_twice_selected"]
    assert checks["combined_correct_seconds_delta"] == checks["sum_selected_isolated_correct_seconds_delta"] == 2
    assert checks["combined_stable_switches_delta"] == -4
    assert len(rows) == 3  # The unselected intervening B-A-B remains in the report.
    assert sum(r["selected"] for r in rows) == 2
    assert all(r["isolated_effect"] == "improves" for r in rows if r["selected"])
    assert metrics["anchored_excursion"]["scoreable_seconds"] == duration


def test_same_edit_can_destroy_true_changes_and_trace_their_identities(study):
    times, paths, predictions, evidence, duration = candidate(study)
    reference = [(0, 1.5, "C:maj"), (1.5, 2.5, "C:min"), (2.5, duration, "C:maj")]
    metrics, rows, checks = study.effects(reference, predictions, paths, times, evidence, duration)
    assert metrics["joint_model"]["change_matches"] == 2
    assert metrics["anchored_excursion"]["change_matches"] == 0
    assert rows[0]["excursion_category"] == "true_excursion"
    assert rows[0]["isolated_effect"] == "harms"
    assert checks["combined_correct_seconds_delta"] == -1
    trace = checks["match_trace"]
    assert {r["reference_time"] for r in trace["lost_reference_matches"]} == {1.5, 2.5}
    assert all(not r["reference_still_matched"] for r in trace["previous_matches"])
    assert set(checks["method_match_traces"]) == set(study.METHODS) - {"joint_model"}


def test_empty_candidate_set_preserves_predictions_and_reference_matches(study):
    times, paths, predictions, evidence, duration = candidate(study, selected=False)
    metrics, rows, checks = study.effects([(0, duration, "C:maj")], predictions, paths, times, evidence, duration)
    assert evidence["selected_run_indices"] == []
    assert len(rows) == 1 and not rows[0]["selected"]
    assert predictions["joint_model"] == predictions["anchored_excursion"]
    assert checks["removed_edges"] == []
    assert checks["combined_correct_seconds_delta"] == 0


def test_match_trace_distinguishes_reassignment_from_lost_reference(study):
    pair = {"reference_time": 1., "prediction_time": 1.02, "before": "C:maj", "after": "G:maj"}
    trace = study.match_trace({"change_pairs": [pair]}, {"change_pairs": [{**pair, "prediction_time": .97}]})
    assert trace["lost_reference_matches"] == trace["new_reference_matches"] == []
    assert trace["previous_matches"][0]["reference_still_matched"]
    assert not trace["previous_matches"][0]["same_prediction_retained"]


def test_structural_check_rejects_replacement_edges_or_incorrect_edit_count(study):
    original = [(0, 1, "C:maj"), (1, 2, "C:min"), (2, 3, "C:maj")]
    with pytest.raises(AssertionError):
        study.edge_check(original, [(0, 1, "C:maj"), (1, 3, "G:maj")], [1])
    with pytest.raises(AssertionError):
        study.edge_check(original, [(0, 3, "C:maj")], [])


def test_zero_support_rows_and_all_64_dependent_piece_pairs_remain_in_summary(study):
    from chordrec.strum_metrics import evaluate_intervals
    source = records()
    rows = []
    for record in source:
        number = int(record["piece_id"].split("_")[-1])
        empty = number < 6 or (number == 6 and record["tempo"] == "slow")
        metric = evaluate_intervals([(0, 2, "N" if empty else "C:maj")], [(0, 2, "C:maj")], 2)
        rows.extend({**record, "method": method, **metric} for method in study.METHODS)
    summary, contrasts = study.aggregate_results(rows, source)
    overall = [r for r in summary if r["scope"] == "overall"]
    assert len(overall) == 4
    assert all(r["audio_files"] == 128 and r["piece_groups"] == 64 and r["zero_support_files"] == 13 for r in overall)
    assert len([r for r in summary if r["scope"] == "piece"]) == 64 * 4
    assert len([r for r in contrasts if r["scope"] == "piece"]) == 64 * 3
    empty_pairs = [r for r in summary if r["scope"] == "piece" and r["group"] == "piece_0"]
    assert all(r["duration_accuracy"] is None and r["audio_files"] == 2 for r in empty_pairs)
    empty_contrasts = [r for r in contrasts if r["scope"] == "piece" and r["group"] == "piece_0"]
    assert all(r["passes_joint_criterion"] is None for r in empty_contrasts)
    mixed_pair = next(r for r in summary if r["scope"] == "piece" and r["group"] == "piece_6")
    assert mixed_pair["scoreable_seconds"] == 2 and mixed_pair["audio_files"] == 2
    for invalid in (rows[:-1], rows[1:] + rows[1:2]):
        with pytest.raises(ValueError, match="Missing or repeated"):
            study.aggregate_results(invalid, source)


def test_group_criterion_preserves_inherited_roundoff_tolerance(study):
    from chordrec.strum_metrics import evaluate_intervals
    source = records()
    metric = evaluate_intervals([(0, 2, "C:maj")], [(0, 2, "C:maj")], 2)
    rows = [{**record, "method": method, **metric} for record in source for method in study.METHODS]
    old = next(r for r in rows if r["method"] == "joint_model")
    new = next(r for r in rows if r["method"] == "anchored_excursion")
    old["stable_switches"] = 1
    new["correct_seconds"] -= 5e-10
    _, contrasts = study.aggregate_results(rows, source)
    overall = next(r for r in contrasts if r["scope"] == "overall" and r["method"] == "anchored_excursion")
    assert overall["delta_correct_seconds"] < 0
    assert overall["duration_accuracy_preserved"] and overall["lower_stable_switch_count"]
    assert overall["labelled_change_recall_preserved"] and overall["passes_joint_criterion"]
