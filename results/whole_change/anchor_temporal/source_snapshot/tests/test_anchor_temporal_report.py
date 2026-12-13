"""Check reference matching, missingness and population accounting."""
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1] / "docs/research/whole_change_2026-12-08"
sys.path.insert(0, str(HERE))
import anchor_temporal as core
import anchor_temporal_report as report


def acoustic_fixture(times, path, *, own=True):
    n = len(times)
    return {
        "own_grid": own, "grid_id": "example", "measured_audio_id": "example" if own else "paired",
        "edge_times": times[1:], "edge_run_boundary": np.diff(path) != 0,
        "signals": {"raw_full": {"distance": [None] + [0.5] * (n - 2),
                                  "rank": [None] + [0.5] * (n - 2),
                                  "reason": ["left:zero_mean"] + [None] * (n - 2)}},
        "coverage": {"raw_full": [{"retained_fraction": 1.0, "zero_frame_weight_fraction": 0.0,
                                     "nominal_crossing_weight_fraction": 0.2}] * n},
    }


def test_matching_precedes_feature_missingness_and_keeps_nearby_unmatched_edge():
    times = np.array([0.2, 1.01, 1.04, 1.3, 1.5, 2.1, 2.3, 2.4, 2.7])
    path = np.zeros(len(times), dtype=int)
    attached = report.attach_reference(times, core.geometry(times, path, 3),
                                      [(0, 1, "C:maj"), (1, 2, "F:maj"), (2.2, 2.5, "F:maj")], 3)
    assert attached["edge_categories"] == ["matched_reference_change", "unmatched_nonstable",
        "stable_interior", "stable_interior", "outside_reference", "unmatched_nonstable",
        "unmatched_nonstable", "outside_reference"]
    record = {"id": "example", "population": "one", "source_group": "pair"}
    rows = report.edge_rows(record, acoustic_fixture(times, path), attached)
    assert rows[0]["reference_time"] == 1.0 and rows[0]["distance"] is None
    assert rows[1]["reference_category"] == "unmatched_nonstable"
    summaries = report.distribution_summaries([record], rows)
    cell = next(r for r in summaries if r["scope"] == "population" and r["representation"] == "raw"
                and r["view"] == "full" and r["original_edge_type"] == "internal"
                and r["reference_category"] == "matched_reference_change")
    assert cell["distance"] == {"total": 1, "finite": 0, "missing": 1, "q1": None, "median": None, "q3": None}
    assert cell["crossing_support_count"] == 1


def test_timing_jitter_inside_a_run_is_not_treated_as_an_unmatched_change():
    times, path = np.array([0.5, 1.0, 1.5]), np.array([0, 5, 5])
    pair = {"reference_time": 1.008, "prediction_time": 1.0, "before": "C:maj", "after": "F:maj"}
    attached = report.attach_reference(times, core.geometry(times, path, 2),
        [(0, 1.008, "C:maj"), (1.008, 2, "F:maj")], 2,
        {"change_pairs": [pair], "boundary_pairs": [pair]})
    change = attached["reference_changes"][0]
    assert change["inside_unchanged_run"] == 1
    assert change["matched_event_edge_type"] == "run_boundary"
    assert change["original_labelled_identity_matched"] is True
    assert change["original_timing_identity_matched"] is True


def test_detected_event_can_match_inside_a_constant_predicted_run():
    times, path = np.array([0.2, 1.0, 1.5]), np.array([0, 0, 0])
    attached = report.attach_reference(times, core.geometry(times, path, 2),
        [(0, 1, "C:maj"), (1, 2, "F:maj")], 2, {"change_pairs": [], "boundary_pairs": []})
    change = attached["reference_changes"][0]
    assert change["matched_event_edge_type"] == "internal"
    assert change["matched"] is True
    assert change["original_timing_identity_matched"] is False


def test_unobserved_reference_change_and_zero_support_are_retained():
    times, path = np.array([0.2, 1.6]), np.array([0, 0])
    structure = core.geometry(times, path, 2)
    attached = report.attach_reference(times, structure, [(0, 1, "C:maj"), (1, 2, "F:maj")], 2)
    assert attached["unmatched_reference_changes"] == [[1.0, "C:maj", "F:maj"]]
    empty = report.attach_reference(times, structure, [(0, 2, "N")], 2)
    assert empty["zero_reference_support"] is True
    assert empty["edge_categories"] == ["outside_reference"]
    assert empty["reference_changes"] == []


def test_counterpart_grid_cannot_enter_population_summary_rows():
    times, path = np.array([0.2, 1.0]), np.array([0, 0])
    with pytest.raises(ValueError, match="own grids"):
        report.edge_rows({}, acoustic_fixture(times, path, own=False), {})


def test_empty_recording_groups_remain_and_linear_quartiles_are_descriptive():
    records = [{"id": "a", "population": "one", "source_group": "pair"},
               {"id": "b", "population": "one", "source_group": "pair"}]
    summaries = report.distribution_summaries(records, [])
    assert len(summaries) == 4 * 2 * 2 * 2 * 4  # population, two records, shared source group
    assert all(r["total"] == 0 and r["distance"]["median"] is None for r in summaries)
    assert core.quantiles([0, 2, 4, None])["q1"] == 1.0
    assert core.quantiles([0, 2, 4, None])["q3"] == 3.0


def test_incomplete_acoustic_pass_stops_before_loading_references(monkeypatch, tmp_path):
    calls = []
    def reject(_):
        calls.append("barrier")
        raise ValueError("incomplete")
    def forbidden(*args, **kwargs):
        pytest.fail("evaluation validation ran before the acoustic barrier")
    monkeypatch.setattr(report, "require_acoustic_complete", reject)
    monkeypatch.setattr(report, "check", forbidden)
    with pytest.raises(ValueError, match="incomplete"):
        report.annotate(tmp_path)
    assert calls == ["barrier"]
    assert not (tmp_path / "annotations").exists()
