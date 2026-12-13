import pytest

from chordrec.onset_presentation import common_timing, grouped_cases, select_cases, summary_rows


def rows(deltas):
    result = []
    for index, change in enumerate(deltas):
        row = {"recording": f"r{index}", "channel": "phone", "method": "before",
               "duration_accuracy": 0.8, "scoreable_seconds": 20}
        result.extend([row, {**row, "method": "after", "duration_accuracy": 0.8 + change}])
    return result


def test_cases_retain_losses_and_choose_by_full_recording_gain():
    selected = select_cases(rows([0.1, -0.1, 0.02, 0.03, 0.08]), "before", "after")
    assert [row["recording"] for row in selected] == ["r0", "r3", "r1"]
    assert selected[-1]["delta_accuracy"] < 0


def test_tied_cases_remain_distinct_and_case_support_must_match():
    selected = select_cases(rows([0, 0, 0, 0]), "before", "after")
    assert len({row["id"] for row in selected}) == 3
    invalid = rows([0, 0, 0])
    invalid[1]["scoreable_seconds"] = 21
    with pytest.raises(ValueError, match="different reference support"):
        select_cases(invalid, "before", "after")


def test_players_deduplicate_recordings_without_losing_contrasts():
    selected = select_cases(rows([0.1, 0.02, -0.1]), "before", "after")
    selected.extend([{**selected[0], "candidate": "another", "family": "other"}])
    grouped = grouped_cases(selected)
    assert len(grouped) == 3
    assert len(grouped[0]["selections"]) == 2
    assert grouped[0]["selections"][1]["candidate"] == "another"


def test_common_timing_uses_intersection_of_all_methods_and_labels():
    def row(method, pairs):
        return {"recording": "r1", "channel": "phone", "method": method,
                "change_pairs": [{"reference_time": reference, "prediction_time": prediction,
                                  "before": "C:maj", "after": after}
                                 for reference, prediction, after in pairs]}
    values = [row("a", [(1, 0.92, "G:maj"), (2, 2.01, "A:min")]),
              row("b", [(1, 1.02, "G:maj"), (2, 2.01, "A:min")]),
              row("c", [(1, 1.01, "G:maj"), (2, 2.01, "G:maj")])]
    result = common_timing(values, ["a", "b", "c"])
    assert result["common_changes"] == 1
    assert result["mae_seconds"] == pytest.approx({"a": 0.08, "b": 0.02, "c": 0.01})


def test_common_timing_reports_empty_intersection_and_rejects_duplicates():
    assert common_timing([], ["a", "b"])["mae_seconds"] == {"a": None, "b": None}
    row = {"recording": "r", "channel": "phone", "method": "a", "change_pairs": [
        {"reference_time": 1, "prediction_time": 1, "before": "C:maj", "after": "G:maj"}]}
    with pytest.raises(ValueError, match="Duplicate"):
        common_timing([row, row], ["a", "b"])


def test_summary_rejects_different_reference_support(tmp_path):
    path = tmp_path / "summary.csv"
    path.write_text("method,channel,scoreable_seconds\na,pooled,10\nb,pooled,11\n")
    with pytest.raises(ValueError, match="different reference support"):
        summary_rows(path)
