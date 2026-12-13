"""Synthetic isolated actions, support decomposition and preservation identities."""
import copy
import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("whole_targets_test", ROOT / "docs/research/whole_change_2026-12-08/whole_action_targets.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
LABELS = m.core.LABELS


def fixture(path=(0, 1, 0), reference=None, *, times=None, identifier="toy"):
    path = np.asarray(path, int); times = np.arange(len(path), dtype=float) if times is None else np.asarray(times, float)
    duration = float(len(path))
    if reference is None: reference = [(0., duration, LABELS[0])]
    E = np.eye(24)[path]; P = E.copy()
    cuts = np.r_[0, np.flatnonzero(path[1:] != path[:-1])+1, len(path)] if len(path) else np.array([0])
    runs = [{"run_index": i, "lo": int(lo), "hi": int(hi), "state": int(path[lo])} for i, (lo, hi) in enumerate(zip(cuts[:-1], cuts[1:]))]
    abas = []
    for i in range(1, len(runs)-1):
        if runs[i-1]["state"] != runs[i+1]["state"]: continue
        lo, hi = runs[i]["lo"], runs[i]["hi"]; a, b = runs[i-1]["state"], runs[i]["state"]
        abas.append({"run_index": i, "left_run_index": i-1, "right_run_index": i+1, "event_start": lo, "event_end_exclusive": hi,
            "a_state": a, "b_state": b, "a": LABELS[a], "b": LABELS[b], "start": float(times[lo]), "end": float(times[hi]),
            "eligible": False, "anchors_agree": True, "inner_below_both": False, "operation": "ineligible", "output_state": b,
            "left_margin": -1., "middle_margin": 1., "right_margin": -1.})
    observed = {"id": identifier, "duration": duration, "events": [{} for _ in path], "runs": runs, "abas": abas}
    arrays = {"times": times, "a": path, "E": E, "P": P}
    target, _ = m.core.independent_cell_support(times, reference, duration)
    metric = m.core.evaluate_intervals(reference, m.core.intervals_from_path(times, path, duration), duration, tolerance=.1, stable_margin=.1)
    info = {"id": identifier, "reference": reference, "old_joint_metrics": metric}
    record = {"id": identifier, "dataset": "klangio", "population": "toy", "source_group": identifier, "duration": duration,
              "legacy_actions": {}, "legacy_baseline": None}
    return record, observed, arrays, info, target


def complete(args):
    return m.complete_record(*args, {})


def test_false_excursion_has_exact_two_edge_deletion_and_strong_target():
    result = complete(fixture())
    row = result["actions"][0]
    assert row["correct_seconds_delta"] == 1 and row["stable_switches_delta"] == -2
    assert row["isolated_strong_criterion"] and row["beneficial_and_preserving"]
    assert row["target_class"] == "isolated_strong"
    assert len(row["removed_original_edges"]) == 2 and not row["labelled_trace"]["lost"]


def test_real_excursion_is_preservation_failure_with_both_lost_ids():
    ref = [(0., 1., LABELS[0]), (1., 2., LABELS[1]), (2., 3., LABELS[0])]
    row = complete(fixture(reference=ref))["actions"][0]
    assert row["correct_seconds_delta"] == -1 and row["stable_switches_delta"] == 0
    assert row["labelled_matches_delta"] == row["timing_matches_delta"] == -2
    assert len(row["labelled_trace"]["lost"]) == len(row["timing_trace"]["lost"]) == 2
    assert row["target_class"] == "preservation_failure"


def test_duration_gain_and_fewer_stable_switches_do_not_cancel_real_ID_loss():
    ref = [(0., 1., LABELS[0]), (1., 1.2, LABELS[1]), (1.2, 3., LABELS[0])]
    row = complete(fixture(reference=ref))["actions"][0]
    assert row["correct_seconds_delta"] == pytest.approx(.6)
    assert row["stable_switches_delta"] == -1
    assert row["duration_gain_but_identity_lost"] and row["nonloss_duration_and_stable_reduction_but_identity_lost"]
    assert not row["isolated_strong_criterion"] and row["preservation_failure"]


def test_zero_support_and_no_ABA_records_are_kept():
    unsupported = complete(fixture(reference=[]))
    assert unsupported["zero_reference_support"]
    assert unsupported["actions"][0]["target_class"] == "remaining_neutral"
    assert unsupported["actions"][0]["zero_middle_reference_support"]
    unchanged = complete(fixture(path=(0, 0, 0), reference=[]))
    assert unchanged["actions"] == [] and unchanged["event_count"] == 3


def test_middle_mixed_targets_preserve_other_classes_and_n14_conditional_scope():
    row = {"event_start": 1, "event_end_exclusive": 4, "a_state": 0, "b_state": 1}
    target = np.zeros((5, 24)); target[1, :3] = [.3, .2, .5]; target[2, :3] = [.4, .4, .2]; target[3, :3] = [.2, .3, .5]
    projection = np.eye(24)[[0, 0, 1, 2, 0]]
    result = m.action_support(target, projection, row, np.arange(5.), 5.)
    assert result["middle_A_seconds"] == pytest.approx(.9)
    assert result["middle_B_seconds"] == pytest.approx(.9)
    assert result["middle_other_supported_seconds"] == pytest.approx(1.2)
    assert result["n14_candidate_coverage"]["P_equals_B"]["binary_candidate_support_seconds"] == 0
    assert result["n14_disagreement_B_seconds"] == pytest.approx(.5)
    assert result["n14_disagreement_P_seconds"] == pytest.approx(.8)
    assert result["n14_disagreement_outside_pair_reference_seconds"] == pytest.approx(.7)
    assert result["middle_cell_seconds"] == 3 and not result["all_middle_delete_candidate_available"]
    assert sum(v["cell_seconds"] for v in result["n14_candidate_coverage"].values()) == 3


def test_original_first_index_projection_ties_and_zero_width_cells_preserved():
    projection = np.zeros((4, 24)); target = np.zeros((4, 24)); target[2, 1] = 1
    result = m.action_support(target, projection, {"event_start": 1, "event_end_exclusive": 3, "a_state": 0, "b_state": 1}, np.array([0., 1., 1., 2.]), 3.)
    assert result["all_middle_delete_candidate_available"] and result["n14_candidate_coverage"]["P_equals_A"]["events"] == 2
    assert result["middle_cell_seconds"] == 1


def test_adjacent_original_centres_are_only_conflict_graph_not_joint_edits():
    record, observed, arrays, info, target = fixture(path=(0, 1, 0, 1))
    _, _, graph = m.structure(observed, arrays)
    assert graph == [{"case_ids": ["toy:1", "toy:2"], "center_run_indices": [1, 2],
                     "middle_anchor_overlap_run_indices": [1, 2], "removed_event_indices": [[1, 2], [2, 3]]}]
    original = arrays["a"].copy()
    first, _ = m.isolated_path(arrays["times"], original, observed["abas"][0])
    second, _ = m.isolated_path(arrays["times"], original, observed["abas"][1])
    assert m.edge_set(arrays["times"], first) < m.edge_set(arrays["times"], original)
    assert m.edge_set(arrays["times"], second) < m.edge_set(arrays["times"], original)
    both = original.copy(); both[1] = 0; both[2] = 1
    assert not m.edge_set(arrays["times"], both) <= m.edge_set(arrays["times"], original)
    np.testing.assert_array_equal(arrays["a"], original)


def test_initial_N_prefix_endpoints_and_complete_run_cells_unchanged():
    args = fixture(path=(0, 1, 1, 0), times=(.2, 1., 2., 3.))
    _, observed, arrays, _, _ = args
    edited, removed = m.isolated_path(arrays["times"], arrays["a"], observed["abas"][0])
    intervals = m.core.intervals_from_path(arrays["times"], edited, 4.)
    assert intervals[0] == (0., .2, "N") and intervals[-1][2] == LABELS[0]
    assert edited.tolist() == [0, 0, 0, 0] and len(removed) == 2


def old_trace(before, after, kind):
    prefix = "change" if kind == "labelled" else "boundary"
    post = {m.identity(p, kind): p for p in after[prefix + "_pairs"]}
    core = m.compact_trace(before, after, kind)
    return {"previous_matches": [{**p, "reference_still_matched": m.identity(p, kind) in post,
                 "new_prediction_time": post[m.identity(p, kind)]["prediction_time"] if m.identity(p, kind) in post else None,
                 "same_prediction_retained": m.identity(p, kind) in post and post[m.identity(p, kind)]["prediction_time"] == p["prediction_time"]}
                 for p in before[prefix + "_pairs"]],
            "lost_reference_matches": core["lost"], "new_reference_matches": core["new"]}


@pytest.mark.parametrize("kind", ["labelled", "timing"])
def test_legacy_trace_reassignment_and_new_ID_reconstruct_exactly(kind):
    prefix = "change" if kind == "labelled" else "boundary"
    pair = lambda t,p: {"reference_time": t, "prediction_time": p, "before": LABELS[0] if kind == "labelled" else None, "after": LABELS[1] if kind == "labelled" else None}
    before = {prefix + "_pairs": [pair(1., 1.), pair(2., 2.)]}
    after = {prefix + "_pairs": [pair(1., 1.04), pair(3., 3.)]}
    saved = old_trace(before, after, kind)
    assert m.legacy_trace(saved, before, kind) == m.compact_trace(before, after, kind)
    saved["previous_matches"][0]["reference_time"] += 1e-12
    with pytest.raises(ValueError, match="identities"): m.legacy_trace(saved, before, kind)


def test_legacy_reuse_does_not_rescore_the_saved_action(monkeypatch):
    args = fixture(reference=[(0., 1., LABELS[0]), (1., 2., LABELS[1]), (2., 3., LABELS[0])])
    record, observed, arrays, info, target = args; row = observed["abas"][0]
    edited, _ = m.isolated_path(arrays["times"], arrays["a"], row)
    original = info["old_joint_metrics"]
    metric = m.core.evaluate_intervals(info["reference"], m.core.intervals_from_path(arrays["times"], edited, 3.), 3.)
    old = {**row, "id": record["id"], "selected": row["eligible"],
           "isolated_correct_seconds_delta": metric["correct_seconds"]-original["correct_seconds"],
           "isolated_stable_switches_delta": metric["stable_switches"]-original["stable_switches"],
           "isolated_change_matches_delta": metric["change_matches"]-original["change_matches"],
           "isolated_boundary_matches_delta": metric["boundary_matches"]-original["boundary_matches"],
           "isolated_match_trace": old_trace(original, metric, "labelled"), "isolated_boundary_match_trace": old_trace(original, metric, "timing")}
    record["legacy_actions"] = {"1": {"document": "legacy", "row_index": 0}}
    monkeypatch.setattr(m, "evaluate_isolated", lambda *a: pytest.fail("Do not rescore reused action"))
    result = m.complete_record(record, observed, arrays, info, target, {"legacy": {"aba_effects": [old]}})
    assert result["actions"][0]["consequence_source"] == "reused_verified"
    assert result["actions"][0]["timing_matches_delta"] == -2


def test_exact_baseline_match_times_not_covered_by_numeric_seconds_tolerance():
    _, _, _, info, _ = fixture(reference=[(0., 1., LABELS[0]), (1., 3., LABELS[1])])
    baseline = info["old_joint_metrics"]; changed = copy.deepcopy(baseline)
    changed["change_pairs"][0]["prediction_time"] += 1e-12
    with pytest.raises(ValueError, match="Exact baseline"): m.same_metrics(baseline, changed)


def test_group_leaveout_counts_keep_noABA_and_zero_support_groups():
    records = [complete(fixture(identifier="strong")),
               complete(fixture(identifier="bad", reference=[(0., 1., LABELS[0]), (1., 2., LABELS[1]), (2., 3., LABELS[0])])),
               complete(fixture(identifier="zero", path=(0, 0, 0), reference=[]))]
    summary = m.summarize(records)
    assert len(summary["leave_one_source_group_out_support"]) == 3
    heldout = next(r for r in summary["leave_one_source_group_out_support"] if r["heldout_group"] == "klangio:strong")
    assert heldout["isolated_strong_absent"] and heldout["preservation_failure_support_groups"] == 1
    dataset = next(r for r in summary["rows"] if r["level"] == "dataset")
    assert dataset["records"] == 3 and dataset["no_ABA_records"] == dataset["zero_support_records"] == 1
    assert dataset["isolated_strong"] == dataset["preservation_failure"] == 1
