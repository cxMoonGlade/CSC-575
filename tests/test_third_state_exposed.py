import copy
import importlib.util
import inspect
import json
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="module")
def study():
    path = Path(__file__).resolve().parents[1] / "docs/research/whole_change_2026-12-06/third_state_exposed.py"
    spec = importlib.util.spec_from_file_location("third_state_study_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def acoustic(double=False):
    path = np.array([0, 12, 0, 12, 0] if double else [0, 12, 0])
    times = np.arange(len(path)) + .5
    neural = np.eye(24)[path]
    projection = np.zeros_like(neural)
    projection[:, 0] = .8
    projection[:, 12] = np.where(path == 0, .5, .1)
    projection[1, 7] = 1  # Third-class identity at the first eligible centre.
    return times, neural, projection, path, len(path) + .5


def full_records(study):
    rows = []
    number = 0
    for population, count in zip(study.REAL_STRATA, (8, 8, 12, 12)):
        for _ in range(count):
            for channel in ("phone", "line"):
                rows.append(dict(id=f"recording_{number}_{channel}", population=population,
                                 source_group=f"recording_{number}", channel=channel, piece_id="", tempo="", genre=""))
            number += 1
    for pair in range(44):
        for variant in range(16):
            rows.append(dict(id=f"control_{pair}_{variant}", population="constructed_exposed",
                             source_group=f"pair_{pair}", channel="constructed", piece_id="", tempo="", genre=""))
    for tempo in ("slow", "fast"):
        for piece in range(64):
            rows.append(dict(id=f"idmt_{tempo}_piece_{piece}", population="idmt_128_exposed",
                             source_group=f"piece_{piece}", channel="acoustic_mic", piece_id=f"piece_{piece}",
                             tempo=tempo, genre="synthetic"))
    return rows


def test_all_912_groups_zero_support_and_per_clip_preservation_remain(study):
    records = full_records(study)
    study.validate_records(records)
    with pytest.raises(ValueError):
        study.validate_records(records[:-1])
    with pytest.raises(ValueError, match="Repeated"):
        study.validate_records(records[:-1] + records[-2:-1])
    ordinary = study.evaluate_intervals([(0, 3, "C:maj")],
                [(0, 1, "C:maj"), (1, 2, "C:min"), (2, 3, "C:maj")], 3)
    empty = study.evaluate_intervals([(0, 3, "N")], [(0, 3, "C:maj")], 3)
    rows = []
    for record in records:
        piece = int(record["piece_id"].split("_")[-1]) if record["piece_id"] else 99
        zero = record["population"] == "idmt_128_exposed" and (piece < 6 or piece == 6 and record["tempo"] == "slow")
        original = empty if zero else ordinary
        for method in study.METHODS:
            metric = dict(original)
            if method == "full_state_relabel" and not zero:
                metric["stable_switches"] -= 1
                if record["id"] == "control_0_0":
                    metric["correct_seconds"] -= .5
                elif record["id"] == "control_0_1":
                    metric["correct_seconds"] += .5
            rows.append({**record, "method": method, **metric, "original": original,
                         **study.compare_metrics(original, metric)})
    summary = study.aggregate_results(rows, records)
    idmt = [r for r in summary if r["scope"] == "population" and r["group"] == "idmt_128_exposed"]
    assert len(idmt) == 6 and all(r["files"] == 128 and r["source_groups"] == 64 and r["zero_support_files"] == 13 for r in idmt)
    assert len([r for r in summary if r["scope"] == "idmt_piece"]) == 64 * 6
    zero_piece = next(r for r in summary if r["scope"] == "idmt_piece" and r["group"] == "piece_0")
    assert zero_piece["duration_accuracy"] is None and zero_piece["strong_joint_criterion"] is None
    control = next(r for r in summary if r["group"] == "constructed_exposed" and r["method"] == "full_state_relabel")
    assert control["passes_joint_criterion"] and control["correct_seconds_delta"] == 0
    assert not control["controls_per_clip_preservation"] and not control["strong_joint_criterion"]


def test_third_state_actions_share_times_but_differ_in_identity(study):
    assert tuple(inspect.signature(study.predict_methods).parameters) == ("times", "neural", "projection", "duration")
    times, neural, projection, original, duration = acoustic()
    predictions, paths, evidence, costs = study.predict_methods(times, neural, projection, duration)
    checks = study.structural_checks(times, original, paths, evidence, duration)
    assert set(costs) == set(study.NEW_METHODS)
    np.testing.assert_array_equal(paths["full_state_relabel"], [0, 7, 0])
    np.testing.assert_array_equal(paths["third_state_veto"], original)
    assert checks["full_state_relabel"]["relabelled_count"] == checks["third_state_veto"]["vetoed_count"] == 1
    assert checks["full_state_relabel"]["removed_times"] == checks["third_state_veto"]["removed_times"] == []
    reference = [(0, .5, "N"), (.5, 1.5, "C:maj"), (1.5, 2.5, "G:maj"), (2.5, duration, "C:maj")]
    metrics = {m: study.evaluate_intervals(reference, p, duration) for m, p in predictions.items()}
    assert metrics["full_state_relabel"]["boundary_pairs"] == metrics["third_state_veto"]["boundary_pairs"]
    assert metrics["full_state_relabel"]["change_matches"] == 2 and metrics["third_state_veto"]["change_matches"] == 0
    actions = study.isolated_actions(times, original, evidence, reference, duration, metrics["third_state_veto"])
    assert len(actions) == 2 and all(r["c_is_third"] for r in actions)
    assert actions[0]["correct_seconds_delta"] == 1 and actions[1]["correct_seconds_delta"] == 0


def test_shared_anchors_and_inherited_observables_are_verified(study):
    from chordrec.whole_decode import anchored_excursion_path
    times, neural, projection, original, duration = acoustic(double=True)
    _, previous = anchored_excursion_path(times, neural, projection, duration)
    _, paths, evidence, _ = study.predict_methods(times, neural, projection, duration)
    for data in evidence.values():
        study.check_observables(data, previous)
    checks = study.structural_checks(times, original, paths, evidence, duration)
    assert checks["full_state_relabel"]["deleted_count"] == checks["third_state_veto"]["deleted_count"] == 1
    assert len(checks["full_state_relabel"]["removed_times"]) == 2
    changed = {k: v.copy() for k, v in paths.items()}
    changed["full_state_relabel"][2] = 7
    with pytest.raises(AssertionError, match="anchor"):
        study.structural_checks(times, original, changed, evidence, duration)
    invalid = copy.deepcopy(previous)
    invalid["runs"][0]["projection_mean"][0] += .01
    with pytest.raises(AssertionError, match="observable"):
        study.check_observables(evidence["full_state_relabel"], invalid)
    metric = study.evaluate_intervals([(0, 1, "C:maj")], [(0, 1, "C:maj")], 1)
    study.assert_metric_equal(metric, metric, "synthetic")
    with pytest.raises(AssertionError, match="Legacy metric"):
        study.assert_metric_equal({**metric, "correct_seconds": .5}, metric, "synthetic")


def test_reference_identity_loss_is_not_offset_by_new_matches(study):
    pair = {"reference_time": 1., "prediction_time": 1.01, "before": "C:maj", "after": "G:maj"}
    new_pair = {**pair, "reference_time": 2., "prediction_time": 2.01}
    for prefix in ("change", "boundary"):
        old, new = {f"{prefix}_pairs": [pair]}, {f"{prefix}_pairs": [new_pair]}
        trace = study.match_trace(old, new, prefix)
        assert trace["original_count"] == 1 and trace["retained_count"] == 0
        assert trace["lost"] == [pair] and trace["new"] == [new_pair]
        reassigned = study.match_trace(old, {f"{prefix}_pairs": [{**pair, "prediction_time": .99}]}, prefix)
        assert not reassigned["lost"] and len(reassigned["reassigned"]) == 1


def test_zero_events_keep_both_all_n_outputs_and_empty_actions(study):
    times, neural, projection = np.empty(0), np.empty((0, 24)), np.empty((0, 24))
    predictions, paths, evidence, _ = study.predict_methods(times, neural, projection, 2.)
    checks = study.structural_checks(times, np.empty(0, dtype=int), paths, evidence, 2.)
    assert all(predictions[m] == [(0, 2., "N")] and checks[m]["eligible_count"] == 0 for m in study.NEW_METHODS)
    original = study.evaluate_intervals([(0, 2, "C:maj")], [(0, 2, "N")], 2.)
    assert study.isolated_actions(times, [], evidence, [(0, 2, "C:maj")], 2., original) == []


def test_every_prediction_precedes_scoring_on_temporary_synthetic_files(study, tmp_path, monkeypatch):
    from chordrec.whole_decode import anchored_excursion_path
    times, neural, projection, original, duration = acoustic()
    old_path, old_evidence = anchored_excursion_path(times, neural, projection, duration)
    baseline = study.path_intervals(times, original, duration)
    deleted = study.path_intervals(times, old_path, duration)
    reference = [(0, duration, "C:maj")]
    records, legacy = [], {}
    for index in range(2):
        identifier = f"synthetic_{index}"
        source = tmp_path / "source" / identifier
        source.mkdir(parents=True)
        np.savez(source / "evidence.npz", times=times, neural=neural, projection=projection, path_joint_model=original)
        (source / "previous.json").write_text(json.dumps(old_evidence))
        study.save_intervals(source / "reference.csv", reference)
        baseline_paths = {}
        for method in study.BASELINES:
            prediction = deleted if method == "anchored_excursion" else baseline
            study.save_intervals(source / f"{method}.csv", prediction)
            baseline_paths[method] = str((source / f"{method}.csv").relative_to(tmp_path))
            legacy[identifier, method] = study.evaluate_intervals(reference, prediction, duration)
        records.append(dict(id=identifier, population="synthetic", source_group="pair", channel="test",
            piece_id="", tempo="", genre="", duration=duration, processing_index=index,
            arrays=str((source / "evidence.npz").relative_to(tmp_path)),
            previous_evidence=str((source / "previous.json").relative_to(tmp_path)),
            reference=str((source / "reference.csv").relative_to(tmp_path)), baselines=baseline_paths))
    output = tmp_path / "experiment"
    output.mkdir()
    manifest = {"records": records}
    for filename in ("manifest.json", "execution_freeze.json"):
        (output / filename).write_text(json.dumps(manifest))
    monkeypatch.setattr(study, "ROOT", tmp_path)
    monkeypatch.setattr(study, "check", lambda output: manifest)
    monkeypatch.setattr(study, "aggregate_results", lambda rows, records: [])
    prediction_count = 0
    original_predict, original_read = study.predict_methods, study.read_intervals
    def counted_predict(*args):
        nonlocal prediction_count
        prediction_count += 1
        return original_predict(*args)
    def observed_read(path):
        if Path(path).name == "reference.csv":
            assert prediction_count == 2
            assert (output / "evaluation/prediction_pass_complete.json").is_file()
        return original_read(path)
    def checked_legacy(manifest):
        assert prediction_count == 2
        return legacy
    monkeypatch.setattr(study, "predict_methods", counted_predict)
    monkeypatch.setattr(study, "read_intervals", observed_read)
    monkeypatch.setattr(study, "load_legacy_metrics", checked_legacy)
    study.run(output)
    result = json.loads((output / "evaluation/run.json").read_text())
    assert result["records"] == 2 and result["method_rows"] == 12 and result["isolated_action_rows"] == 4
    rows = json.loads((output / "evaluation/per_record.json").read_text())
    assert {r["method"] for r in rows} == set(study.METHODS)
