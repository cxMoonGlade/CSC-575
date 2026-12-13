"""Synthetic checks of the independent interval reconstruction, not real outcomes."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

SOURCE = Path(__file__).resolve().parents[1] / "docs/research/whole_change_2026-12-08/whole_action_targets_audit.py"
spec = importlib.util.spec_from_file_location("whole_action_targets_audit_tested", SOURCE)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def pair(t, predicted, before="C:maj", after="D:maj"):
    return dict(reference_time=t, prediction_time=predicted, before=before, after=after)


def metrics(pairs):
    return {"change_pairs": pairs, "boundary_pairs": [dict(p, before=None, after=None) for p in pairs]}


def test_interval_edit_preserves_prefix_and_removes_exact_two_edges():
    original = audit.original_intervals(np.array([.2, 1., 1.4, 2.]), np.array([0, 2, 2, 0]), 3.)
    assert original == [(0., .2, "N"), (.2, 1., "C:maj"), (1., 2., "D:maj"), (2., 3., "C:maj")]
    edited = audit.edit_interval(original, 1., 2., "C:maj", "D:maj")
    assert edited == [(0., .2, "N"), (.2, 3., "C:maj")]
    assert audit.boundaries(original) - audit.boundaries(edited) == {(1., "C:maj", "D:maj"), (2., "D:maj", "C:maj")}
    with pytest.raises(ValueError, match="Middle"):
        audit.edit_interval(original, 1.4, 2., "C:maj", "D:maj")


def test_mixed_support_preserves_gap_repeated_cells_and_prefix():
    targets = audit.targets_by_overlap(np.array([.5, 1., 1., 2.]), 3.,
                                      [(0., .75, "C:maj"), (.75, 1.5, "D:maj"), (2., 2.5, "C:maj")])
    assert np.array_equal(targets[:, 0], [.25, 0., 0., .5])
    assert np.array_equal(targets[:, 2], [.25, 0., .5, 0.])
    assert targets.sum() == 1.5


def test_duration_gain_cannot_replace_lost_identity_and_other_neutral_is_not_safe_edit():
    empty = dict(lost=[])
    loss = dict(lost=[pair(1., 1.)])
    gain_but_loss = audit.flags(1., -2, empty, loss)
    assert gain_but_loss["target_class"] == "preservation_failure"
    assert gain_but_loss["duration_gain_but_identity_lost"] is True
    assert audit.flags(0., 0, empty, empty)["target_class"] == "remaining_neutral"
    assert audit.flags(-.75e-9, -1, empty, empty)["isolated_strong_criterion"] is True
    assert audit.flags(-1.5e-9, -2, empty, empty)["isolated_strong_criterion"] is False


def test_trace_keeps_equal_count_loss_new_and_reassigned_distinct():
    before = metrics([pair(1., 1.), pair(2., 2.)])
    after = metrics([pair(1., 1.02), pair(3., 3.)])
    traced = audit.trace(before, after, "labelled")
    assert traced["original_count"] == 2 and traced["retained_count"] == 1
    assert traced["lost"] == [pair(2., 2.)] and traced["new"] == [pair(3., 3.)]
    assert traced["reassigned"] == [{"original": pair(1., 1.), "edited": pair(1., 1.02)}]
    # Identity matching is exact; the duration audit epsilon never joins nearby references.
    near = metrics([pair(1.+1e-12, 1.)])
    assert len(audit.trace(metrics([pair(1., 1.)]), near, "labelled")["lost"]) == 1


def test_mixed_n14_target_mass_is_not_whole_action_coverage():
    t = np.zeros((5, 24)); t[1, 0] = .6; t[1, 2] = .4; t[2, 0] = 1.; t[3, 0] = .3; t[3, 4] = .7
    p = np.zeros((5, 24)); p[1, 0] = 1.; p[2, 2] = 1.; p[3, 4] = 1.
    row = dict(event_start=1, event_end_exclusive=4, a_state=0, b_state=2)
    result = audit.support_fields(t, np.arange(5.), 5., p, row)
    assert result["n14_candidate_coverage"]["P_equals_B"]["binary_candidate_support_seconds"] == 0.
    assert result["all_middle_delete_candidate_available"] is False
    assert result["n14_disagreement_B_seconds"] == .4
    assert result["n14_disagreement_P_seconds"] == pytest.approx(1.3)
    assert result["n14_disagreement_outside_pair_reference_seconds"] == .3
    assert result["integrated_A_minus_B_seconds"] == pytest.approx(1.5)
    assert sum(v["cell_seconds"] for v in result["n14_candidate_coverage"].values()) == 3.


def test_original_correct_middle_with_correct_anchors_is_harmful():
    original = [(0., 1., "C:maj"), (1., 1.3, "D:maj"), (1.3, 3., "C:maj")]
    reference = list(original)
    after = audit.edit_interval(original, 1., 1.3, "C:maj", "D:maj")
    before_metrics = audit.evaluate_intervals(reference, original, 3.)
    after_metrics = audit.evaluate_intervals(reference, after, 3.)
    delta = after_metrics["correct_seconds"] - before_metrics["correct_seconds"]
    assert delta == pytest.approx(-.3)
    label = audit.trace(before_metrics, after_metrics, "labelled")
    time = audit.trace(before_metrics, after_metrics, "timing")
    assert len(label["lost"]) == len(time["lost"]) == 2
    assert audit.flags(delta, 0, label, time)["preservation_failure"] is True


def test_legacy_complete_trace_conversion_including_reassignment():
    before, after = metrics([pair(1., 1.), pair(2., 2.)]), metrics([pair(1., 1.02)])
    effect = dict(correct_seconds_delta=.3, stable_switches_delta=-2, labelled_matches_delta=-1,
                  timing_matches_delta=-1, labelled_trace=audit.trace(before, after, "labelled"),
                  timing_trace=audit.trace(before, after, "timing"))
    legacy = dict(isolated_correct_seconds_delta=.3, isolated_stable_switches_delta=-2,
                  isolated_change_matches_delta=-1, isolated_boundary_matches_delta=-1)
    for kind, prefix, field in (("labelled", "change", "isolated_match_trace"), ("timing", "boundary", "isolated_boundary_match_trace")):
        old = before[prefix+"_pairs"]
        legacy[field] = dict(previous_matches=[dict(old[0], reference_still_matched=True, new_prediction_time=1.02, same_prediction_retained=False),
                                               dict(old[1], reference_still_matched=False, new_prediction_time=None, same_prediction_retained=False)],
                             lost_reference_matches=[old[1]], new_reference_matches=[])
    audit.legacy_check(legacy, effect, before)
    legacy["isolated_boundary_match_trace"]["previous_matches"][0]["new_prediction_time"] = 1.03
    with pytest.raises(ValueError, match="reassignment"):
        audit.legacy_check(legacy, effect, before)


def test_summary_includes_zero_ABA_group_and_same_dataset_leaveout():
    empty = dict(lost=[])
    action = dict(audit.flags(1., -2, empty, empty), old_gate=dict(eligible=False), zero_middle_reference_support=False)
    records = [dict(id="a", dataset="k", population="old", source_group="one", actions=[action], zero_reference_support=False, adjacent_center_conflicts=[]),
               dict(id="b", dataset="k", population="new", source_group="two", actions=[], zero_reference_support=True, adjacent_center_conflicts=[]),
               dict(id="c", dataset="i", population="old", source_group="one", actions=[action], zero_reference_support=False, adjacent_center_conflicts=[])]
    result = audit.independent_summary(records)
    held = {r["heldout_group"]: r for r in result["leave_one_source_group_out_support"]}
    assert held["k:one"]["isolated_strong_absent"] is True
    assert held["k:two"]["isolated_strong_support_groups"] == 1
    assert held["i:one"]["remaining_groups"] == 0
    assert next(r for r in result["rows"] if r["level"] == "dataset" and r["name"] == "k")["no_ABA_records"] == 1


def test_invalid_timer_not_silently_filled(tmp_path):
    path = tmp_path / "timer"
    path.write_text("elapsed_seconds=1.23\nmax_rss_kib=56\nexit_status=0\n")
    assert audit.timer(path) == dict(elapsed_seconds=1.23, max_rss_kib=56, exit_status=0)
    path.write_text("elapsed_seconds=1.23\n")
    with pytest.raises(ValueError, match="timer"):
        audit.timer(path)


def test_synthetic_record_reconstruction_checks_two_adjacent_actions(tmp_path):
    """Producer array edits and auditor interval edits agree on a toy, not real data."""
    source = SOURCE.with_name("whole_action_targets.py")
    producer_spec = importlib.util.spec_from_file_location("whole_action_toy_producer", source)
    producer = importlib.util.module_from_spec(producer_spec); producer_spec.loader.exec_module(producer)
    times = np.array([.5, 1.5, 2.5, 3.5])
    states = np.array([0, 2, 0, 2])
    evidence = np.eye(24)[states]
    runs = [dict(run_index=i, lo=i, hi=i+1, state=int(s), projection_mean=evidence[i].tolist()) for i, s in enumerate(states)]
    abas = []
    for i in (1, 2):
        a, b = int(states[i-1]), int(states[i])
        abas.append(dict(run_index=i, left_run_index=i-1, right_run_index=i+1, a_state=a, b_state=b,
                         a=audit.LABELS[a], b=audit.LABELS[b], event_start=i, event_end_exclusive=i+1,
                         start=float(times[i]), end=float(times[i+1]), eligible=False, anchors_agree=True,
                         inner_below_both=False, left_margin=-1., middle_margin=1., right_margin=-1.,
                         operation="ineligible", output_state=b))
    record = dict(id="toy", dataset="synthetic", population="test", source_group="one", duration=4.5,
                  event_count=4, legacy_actions={}, legacy_baseline=None, target=str(tmp_path / "target.npz"))
    observed = dict(id="toy", dataset="synthetic", population="test", source_group="one", duration=4.5, events=[{}]*4, runs=runs, abas=abas)
    arrays = dict(times=times, a=states, E=evidence, P=evidence)
    reference = [(0., 4.5, "C:maj")]
    original = audit.original_intervals(times, states, 4.5)
    refdoc = dict(id="toy", reference=reference, old_joint_metrics=audit.evaluate_intervals(reference, original, 4.5))
    target = audit.targets_by_overlap(times, 4.5, reference)
    np.savez(record["target"], target_seconds=target)
    produced = producer.complete_record(record, observed, arrays, refdoc, target, {})
    refdoc["old_joint_metrics"]["irrelevant_legacy_metadata"] = "retained"
    rebuilt, checked = audit.audit_record(record, observed, arrays, refdoc, produced, {}, audit.Inputs())
    assert checked["actions_recomputed"] == 2
    assert checked["correct_delta_maxabs_difference"] == 0.
    assert rebuilt["adjacent_center_conflicts"] == [dict(case_ids=["toy:1", "toy:2"], center_run_indices=[1, 2],
          middle_anchor_overlap_run_indices=[1, 2], removed_event_indices=[[1, 2], [2, 3]])]
    produced["actions"][0]["labelled_trace"]["lost"].append(pair(.8, .9))
    with pytest.raises(ValueError, match="identity"):
        audit.audit_record(record, observed, arrays, refdoc, produced, {}, audit.Inputs())
