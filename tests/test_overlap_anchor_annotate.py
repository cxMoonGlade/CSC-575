"""Independent synthetic contracts for fixed-run reference attachment."""
from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
import sys
import types

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "docs/research/whole_change_2026-12-08/overlap_anchor_annotate.py"
SPEC = importlib.util.spec_from_file_location("overlap_anchor_annotation_under_test", PATH)
annotation = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(annotation)


def observed_fixture(ident="synthetic", dataset="klangio", group="performance_1", natural=True,
                     times=None, states=None, duration=1.8):
    """An alternating run is both a shared anchor and another ABA's middle."""
    times = [.2, .4, .6, .8, 1., 1.2, 1.4] if times is None else list(times)
    states = [5, 5, 7, 5, 7, 7, 5] if states is None else list(states)
    assert len(times) == len(states)
    cuts = [i for i in range(len(states)) if i == 0 or states[i] != states[i - 1]]
    cuts.append(len(states))
    runs = []
    for k, (lo, hi) in enumerate(zip(cuts, cuts[1:])):
        runs.append(dict(run_index=k, lo=lo, hi=hi, state=states[lo], label=annotation.LABELS[states[lo]],
                         start=times[lo], end=times[hi] if hi < len(times) else duration))
    abas = [dict(run_index=k, eligible=k % 2 == 1) for k in range(1, len(runs) - 1)
            if runs[k - 1]["state"] == runs[k + 1]["state"]]
    anchor_runs = {k for aba in abas for k in (aba["run_index"] - 1, aba["run_index"] + 1)}
    middle_runs = {aba["run_index"] for aba in abas}
    status = ("missing", "same", "flip_original_tied", "flip_original_below_top",
              "same", "flip_original_below_top", "flip_original_tied")
    events = []
    for j, (t, a) in enumerate(zip(times, states)):
        k = next(k for k, r in enumerate(runs) if r["lo"] <= j < r["hi"])
        kind = status[j % len(status)]
        z = None if kind == "missing" else a if kind == "same" else 0
        b = a if j % 2 == 0 else 0
        p_a_top = b == a or j == 3
        end = times[j + 1] if j + 1 < len(times) else duration
        score = None if z is None else dict(score=.1, ordinal_rank=3, rank_interval=[2, 4])
        events.append(dict(event_index=j, time=t, end=end, cell_seconds=end - t, run_index=k,
            a=a, b=b, z=z, is_anchor=k in anchor_runs, is_middle=k in middle_runs,
            core=kind != "missing" and j != 3, geometry_group="core" if kind != "missing" and j != 3 else "no_alternate" if kind == "missing" else "context_padding",
            alternate_available=z is not None, alt_status=kind,
            alternate_a_is_top=None if z is None else kind in ("same", "flip_original_tied"),
            P_relation="same_argmax" if b == a else "different_argmax", P_a_is_top=p_a_top,
            E_winner_margin=.05 * (j + 1), P_winner_margin=.02 * (j + 1),
            P_a_signed_margin=.02 * (j + 1) if b == a else 0. if p_a_top else -.3,
            z_in_E=copy.deepcopy(score), z_in_P=copy.deepcopy(score)))
    return dict(id=ident, dataset=dataset, population="synthetic", source_group=group,
                in_primary_natural_scope=natural, duration=duration, events=events, runs=runs, abas=abas)


def reference_fixture(observed, intervals=None):
    intervals = [(0., .5, "F:maj"), (.5, .9, "G:maj"), (1., 1.8, "F:maj")] if intervals is None else intervals
    return dict(id=observed["id"], reference=intervals, old_joint_metrics={"stable_margin_seconds": .1})


def direct_targets(observed, reference):
    result = np.zeros((len(observed["events"]), 24))
    for j, row in enumerate(observed["events"]):
        for start, end, label in reference["reference"]:
            if label in annotation.LABELS[:24]:
                result[j, annotation.LABELS.index(label)] += max(0., min(row["end"], end) - max(row["time"], start))
    return result


def action_fixture(observed, k=1, delta=.5, stable=-2, labelled_lost=0, timing_lost=0,
                   method="full_state_relabel"):
    left, middle = observed["runs"][k - 1:k + 1]
    identity = dict(reference_time=.7, prediction_time=.8, before="F:maj", after="G:maj")
    return dict(id=observed["id"], method=method, run_index=k, a=left["label"], b=middle["label"],
                c=left["label"], operation="delete", start=middle["start"], end=middle["end"],
                correct_seconds_delta=delta, stable_switches_delta=stable,
                labelled_trace={"lost": [copy.deepcopy(identity) for _ in range(labelled_lost)], "kept_marker": 1},
                timing_trace={"lost": [copy.deepcopy(identity) for _ in range(timing_lost)], "kept_marker": 2},
                metrics={"unaltered_nested_record": [1, 2, 3]})


def annotated_fixture(**kwargs):
    observed = observed_fixture(**kwargs)
    reference = reference_fixture(observed)
    return annotation.annotate_record(observed, direct_targets(observed, reference), reference, [])


def test_stable_support_merges_same_reference_label_before_trimming_once():
    times = [.2, .4, .6, .8]
    ref = [(0., .5, "F:maj"), (.5, 1., "F:maj")]
    result = annotation.cell_targets(times, 1., ref, .1)
    np.testing.assert_allclose(result[:, 5], [.2, .2, .2, .1], rtol=0, atol=1e-15)
    assert result.sum() == pytest.approx(.7)
    assert np.count_nonzero(result[:, np.arange(24) != 5]) == 0


def test_real_gap_and_n_interval_are_not_bridged_by_stable_support():
    times = [0., .4, .6]
    ref = [(0., .4, "F:maj"), (.4, .6, "N"), (.6, 1., "F:maj")]
    np.testing.assert_allclose(annotation.cell_targets(times, 1., ref, .1)[:, 5], [.2, 0., .2], atol=1e-15)
    no_n = [ref[0], ref[2]]
    np.testing.assert_array_equal(annotation.cell_targets(times, 1., ref, .1), annotation.cell_targets(times, 1., no_n, .1))


def test_short_reference_and_zero_width_event_remain_in_inventory():
    ref = [(0., .2, "F:maj"), (.2, .3, "G:maj"), (.5, 1., "F:maj")]
    t = [0., .2, .2, .5]
    full, stable = annotation.cell_targets(t, 1., ref), annotation.cell_targets(t, 1., ref, .1)
    assert full.shape == stable.shape == (4, 24)
    assert full[1].sum() == stable[1].sum() == 0
    assert full[2, 7] == pytest.approx(.1)
    assert stable[:3].sum() == 0
    assert stable[3, 5] == pytest.approx(.3)
    assert annotation.cell_targets([], 1., ref).shape == (0, 24)


@pytest.mark.parametrize("times,duration,margin", [([.3, .2], 1., 0.), ([-.1], 1., 0.),
    ([1.], 1., 0.), ([float("nan")], 1., 0.), ([.2], 0., 0.), ([.2], 1., -.1), ([.2], 1., float("inf"))])
def test_cell_targets_rejects_changed_or_nonfinite_clock(times, duration, margin):
    with pytest.raises(ValueError):
        annotation.cell_targets(times, duration, [(0., 1., "F:maj")], margin)


def test_mixed_reference_and_stable_partition_keep_prefix_and_gaps_separate():
    observed = observed_fixture()
    original = copy.deepcopy(observed)
    ref = reference_fixture(observed)
    targets = direct_targets(observed, ref)
    result = annotation.annotate_record(observed, targets, ref, [])
    assert observed == original
    cells = result["events"]
    np.testing.assert_allclose([r["ref_A_seconds"] for r in cells], [.2, .1, .2, 0, 0, 0, .4], atol=1e-15)
    np.testing.assert_allclose([r["ref_nonA_seconds"] for r in cells], [0, .1, 0, .1, .2, .2, 0], atol=1e-15)
    assert cells[1]["mixed_cell"] and not cells[3]["mixed_cell"]
    assert cells[3]["unsupported_seconds"] == pytest.approx(.1)
    assert cells[1]["stable_support_seconds"] == 0
    assert cells[1]["nonstable_supported_seconds"] == pytest.approx(.2)
    assert cells[1]["unsupported_seconds"] == 0
    assert sum(r["reference_support_seconds"] for r in cells) == pytest.approx(1.5)
    assert sum(r["stable_support_seconds"] for r in cells) == pytest.approx(1.)
    for r in cells:
        assert r["cell_seconds"] == pytest.approx(r["reference_support_seconds"] + r["unsupported_seconds"])
        assert r["reference_support_seconds"] == pytest.approx(r["stable_support_seconds"] + r["nonstable_supported_seconds"])
        assert r["stable_support_seconds"] == pytest.approx(r["stable_A_seconds"] + r["stable_nonA_seconds"])
    assert cells[0]["ref_alternate_seconds"] is None
    assert cells[2]["ref_alternate_seconds"] == 0


def test_zero_width_cell_has_an_observation_without_duration_or_support():
    obs = observed_fixture(times=[.2, .2, .6], states=[5, 5, 5], duration=1.)
    ref = reference_fixture(obs, [(0., 1., "F:maj")])
    annotated = annotation.annotate_record(obs, direct_targets(obs, ref), ref, [])
    assert len(annotated["events"]) == 3
    zero = annotated["events"][0]
    assert zero["zero_support"] and zero["cell_seconds"] == 0
    assert zero["ref_A_seconds"] == zero["unsupported_seconds"] == 0
    assert not zero["mixed_cell"]


@pytest.mark.parametrize("mutation", ["negative", "shape", "different_target", "reference_id", "stable_margin", "event_end"])
def test_attachment_rejects_changed_reference_or_event_partition(mutation):
    obs = observed_fixture()
    ref = reference_fixture(obs)
    targets = direct_targets(obs, ref)
    if mutation == "negative": targets[0, 0] = -.1
    elif mutation == "shape": targets = targets[:-1]
    elif mutation == "different_target": targets[0, 5] += .01
    elif mutation == "reference_id": ref["id"] = "other"
    elif mutation == "stable_margin": ref["old_joint_metrics"]["stable_margin_seconds"] = .2
    elif mutation == "event_end": obs["events"][0]["end"] += .01
    with pytest.raises(ValueError):
        annotation.annotate_record(obs, targets, ref, [])


def test_reference_and_action_axes_are_independent():
    obs = observed_fixture()
    ref = reference_fixture(obs)
    action = action_fixture(obs, delta=.5, stable=-2, timing_lost=1)
    control = action_fixture(obs, method="third_state_veto")
    action_before, control_before = copy.deepcopy(action), copy.deepcopy(control)
    result = annotation.annotate_record(obs, direct_targets(obs, ref), ref, [action, control])
    case = result["actions"][0]
    assert case["original_action"] == action_before and case["other_branch_actions"] == [control_before]
    assert case["flags"]["duration_effect"] == "increase"
    assert case["flags"]["stable_switch_reduction"] is True
    assert case["flags"]["preserved_duration_and_old_identities"] is False
    assert case["flags"]["isolated_strong_criterion"] is False
    assert result["legacy_actions"] == [action_before, control_before]
    assert action == action_before and control == control_before


def test_old_per_record_action_without_id_is_retained_verbatim():
    obs = observed_fixture()
    ref = reference_fixture(obs)
    main = action_fixture(obs)
    control = action_fixture(obs, method="third_state_veto")
    del main["id"]
    del control["id"]
    raw = copy.deepcopy([main, control])
    result = annotation.annotate_record(obs, direct_targets(obs, ref), ref, [main, control])
    case = result["actions"][0]
    assert case["id"] == obs["id"] and case["action_id_binding"] == "record_file"
    assert case["original_action"] == raw[0] and "id" not in case["original_action"]
    assert case["other_branch_actions"] == [raw[1]]
    assert result["legacy_actions"] == raw


def test_explicit_id_on_either_old_branch_must_match_bound_record():
    obs = observed_fixture()
    ref = reference_fixture(obs)
    main = action_fixture(obs)
    result = annotation.annotate_record(obs, direct_targets(obs, ref), ref, [main])
    assert result["actions"][0]["action_id_binding"] == "row_and_record_file"
    control = action_fixture(obs, method="third_state_veto")
    control["id"] = "different_record"
    del main["id"]
    with pytest.raises(ValueError):
        annotation.annotate_record(obs, direct_targets(obs, ref), ref, [main, control])


@pytest.mark.parametrize("delta,stable,label_loss,timing_loss,preserved,strong", [
    (1., -2, 0, 0, True, True), (0., 0, 0, 0, True, False), (-1e-9, -1, 0, 0, True, True),
    (-1.01e-9, -1, 0, 0, False, False), (1., -1, 1, 0, False, False), (1., -1, 0, 1, False, False),
    (1., 1, 0, 0, True, False)])
def test_action_flags_use_all_old_identity_losses_and_numerical_boundary(delta, stable, label_loss, timing_loss, preserved, strong):
    flags = annotation.action_flags(action_fixture(observed_fixture(), delta=delta, stable=stable,
                                                   labelled_lost=label_loss, timing_lost=timing_loss))
    assert flags["preserved_duration_and_old_identities"] is preserved
    assert flags["isolated_strong_criterion"] is strong


@pytest.mark.parametrize("mutation", ["id", "a", "b", "start", "run", "duplicate"])
def test_old_action_cannot_silently_join_another_original_aba(mutation):
    obs = observed_fixture()
    ref = reference_fixture(obs)
    action = action_fixture(obs)
    if mutation == "id": action["id"] = "other"
    elif mutation == "a": action["a"] = "C:maj"
    elif mutation == "b": action["b"] = "C:min"
    elif mutation == "start": action["start"] += .01
    elif mutation == "run": action["run_index"] = 0
    actions = [action, copy.deepcopy(action)] if mutation == "duplicate" else [action]
    with pytest.raises(ValueError):
        annotation.annotate_record(obs, direct_targets(obs, ref), ref, actions)


def test_action_must_match_an_original_eligible_aba():
    obs = observed_fixture()
    ref = reference_fixture(obs)
    action = action_fixture(obs)
    obs["abas"][0]["eligible"] = False
    with pytest.raises(ValueError):
        annotation.annotate_record(obs, direct_targets(obs, ref), ref, [action])


def test_duplicate_aba_identity_and_changed_original_branch_are_rejected():
    obs = observed_fixture()
    ref = reference_fixture(obs)
    action = action_fixture(obs)
    duplicate = copy.deepcopy(obs)
    duplicate["abas"].append(copy.deepcopy(duplicate["abas"][0]))
    with pytest.raises(ValueError):
        annotation.annotate_record(duplicate, direct_targets(obs, ref), ref, [action])
    obs["abas"][0]["operation"] = "relabel"
    with pytest.raises(ValueError):
        annotation.annotate_record(obs, direct_targets(obs, ref), ref, [action])


def test_unique_runs_partition_all_original_events():
    obs = observed_fixture()
    ref = reference_fixture(obs)
    obs["runs"][0]["hi"] = 1  # Event 1 would disappear from every run-level denominator.
    with pytest.raises(ValueError):
        annotation.annotate_record(obs, direct_targets(obs, ref), ref, [])


def test_summary_separates_tied_flip_missing_and_strict_rejection():
    document = annotated_fixture()
    rows = document["events"]
    summary = annotation.relation_summary(rows)
    assert summary["events"] == 7 and summary["runs"] == 5
    assert summary["alternate_events"] == 6
    assert summary["flip_events"] == 4 and summary["strict_flip_events"] == 2
    assert summary["alternate_original_class_still_top_events"] == 4
    assert summary["alternate_cell_seconds"] == pytest.approx(1.4)
    assert summary["flip_fraction_of_available_events"] == pytest.approx(4 / 6)
    assert summary["flip_cell_fraction_of_available_seconds"] == pytest.approx(1. / 1.4)
    assert summary["distributions"]["z_in_E"]["events"] == 6
    assert summary["distributions"]["z_in_E"]["rank_lower_quartiles"] == [2., 2., 2.]
    assert summary["distributions"]["z_in_E"]["rank_upper_quartiles"] == [4., 4., 4.]
    missing = annotation.relation_summary([rows[0]])
    assert missing["flip_fraction_of_available_events"] is None
    assert missing["flip_cell_fraction_of_available_seconds"] is None
    assert missing["alternate_event_coverage"] == 0
    assert missing["distributions"]["z_in_P"]["score_quartiles"] is None
    ties = annotation.categorized_summary(rows)["categories"]
    assert sum(r["events"] for r in ties) == 7 and len(ties) == 8
    assert next(r for r in ties if r["P_relation"] == "different_argmax" and r["alt_status"] == "flip_original_below_top")["P_original_class_still_top_events"] == 1


def test_empty_summary_uses_nulls_and_still_retains_all_eight_categories():
    result = annotation.categorized_summary([])
    assert len(result["categories"]) == 8
    assert all(r["events"] == 0 for r in result["categories"])
    assert result["total"]["distributions"]["E_winner_margin"] is None
    assert result["total"]["alternate_event_coverage"] is None
    assert result["total"]["alternate_cell_coverage"] is None


def test_unique_role_tables_and_repeated_aba_opportunities_have_different_denominators():
    doc = annotated_fixture()
    summary = annotation.summarize([doc])
    inventory = next(r for r in summary["inventory"] if r["view"] == "all")
    assert inventory["native_runs"] == inventory["anchor_runs"] == 5
    assert inventory["native_ABAs"] == 3 and inventory["eligible_ABAs"] == 2
    assert inventory["anchor_events"] == 7
    assert inventory["middle_events"] == inventory["both_role_events"] == 4
    rows = summary["rows"]
    assert sum(r["events"] for r in rows if r["view"] == "all" and r["role"] == "anchor") == 7
    assert sum(r["events"] for r in rows if r["view"] == "all" and r["role"] == "middle") == 4
    occurrences = [r for r in summary["aba_role_rows"] if r["view"] == "all"]
    assert len(occurrences) == 9 and sum(r["events"] for r in occurrences) == 12
    assert sum(r["run_index"] == 2 for r in occurrences) == 3
    for run in doc["runs"]:
        assert run["views"]["core"]["total"]["events"] <= run["views"]["all"]["total"]["events"]
        assert run["views"]["all"]["total"]["events"] == run["hi"] - run["lo"]


def test_legacy_record_is_in_action_inventory_but_not_natural_primary_tables():
    natural = annotated_fixture()
    idmt = annotated_fixture(ident="other", dataset="idmt", group="piece_1")
    legacy = observed_fixture(ident="legacy", dataset="constructed", group="source_pair", natural=False)
    for row in legacy["events"]:
        row.update(core=False, alternate_available=False, alt_status="missing", z=None,
                   alternate_a_is_top=None, z_in_E=None, z_in_P=None, geometry_group="no_alternate")
    reference = reference_fixture(legacy)
    action = action_fixture(legacy)
    legacy = annotation.annotate_record(legacy, direct_targets(legacy, reference), reference, [action])
    result = annotation.summarize([natural, idmt, legacy])
    assert len(result["rows"]) == 64
    assert {r["dataset"] for r in result["rows"]} == {"klangio", "idmt"}
    assert len(result["group_rows"]) == 8  # Two unique source groups × two views × two roles.
    assert len(result["action_rows"]) == 1
    assert result["action_rows"][0]["dataset"] == "constructed"
    assert result["action_rows"][0]["roles"]["left"]["views"]["all"]["total"]["alternate_event_coverage"] == 0
    assert result["supplementary_records"] == [dict(id="legacy", events=7, runs=5, ABAs=3, actions=1)]
    assert all(r["id"] != "legacy" for r in result["aba_role_rows"])


def test_empty_record_keeps_source_group_inventory_without_invented_errors():
    obs = observed_fixture(ident="empty", dataset="idmt", group="empty_piece", times=[], states=[], duration=1.)
    reference = reference_fixture(obs, [(0., 1., "F:maj")])
    result = annotation.annotate_record(obs, np.empty((0, 24)), reference, [])
    assert result["events"] == result["runs"] == result["actions"] == []
    summary = annotation.summarize([result, annotated_fixture()])
    assert len(summary["rows"]) == 64
    groups = [r for r in summary["group_rows"] if r["source_group"] == "empty_piece"]
    assert len(groups) == 4 and all(r["total"]["events"] == 0 for r in groups)
    assert all(r["total"]["flip_fraction_of_available_events"] is None for r in groups)


def test_two_channels_keep_distinct_run_ids_but_one_source_group():
    first = annotated_fixture(ident="line")
    second = annotated_fixture(ident="phone")
    result = annotation.summarize([first, second])
    inventory = next(r for r in result["inventory"] if r["view"] == "all")
    assert inventory["records_in_inventory"] == 2
    assert inventory["source_groups_in_inventory"] == 1
    assert inventory["anchor_runs"] == 10 and inventory["anchor_events"] == 14
    group = next(r for r in result["group_rows"] if r["view"] == "all" and r["role"] == "anchor")
    assert group["total"]["records"] == 2 and group["total"]["source_groups"] == 1
    assert group["total"]["runs"] == 10


def test_incomplete_observation_barrier_blocks_all_annotation_reads(tmp_path, monkeypatch):
    module = types.ModuleType("overlap_anchor_observe")
    def incomplete(_):
        raise ValueError("observations are incomplete")
    def forbidden(*args, **kwargs):
        raise AssertionError("Annotation input accessed before completion")
    module.completed_observations = incomplete
    monkeypatch.setitem(sys.modules, "overlap_anchor_observe", module)
    monkeypatch.setattr(annotation, "ROOT", tmp_path)
    monkeypatch.setattr(annotation, "read", forbidden)
    monkeypatch.setattr(annotation.np, "load", forbidden)
    with pytest.raises(ValueError, match="observations are incomplete"):
        annotation.annotate(tmp_path)
    assert not (tmp_path / "annotations").exists()
    assert not (tmp_path / "annotation_complete.json").exists()


@pytest.mark.parametrize("broken", ["target", "reference", "old_isolated_actions", "changed_target"])
def test_annotation_bindings_fail_before_semantic_reads_or_output_directory(tmp_path, monkeypatch, broken):
    record = dict(id="synthetic", event_count=7, target="target.npz", reference="reference.json",
                  old_isolated_actions="old_actions.json")
    inputs = {}
    for key in ("target", "reference", "old_isolated_actions"):
        path = tmp_path / record[key]
        path.write_bytes(b"opaque bytes, deliberately not a valid NPZ or JSON")
        inputs[record[key]] = annotation.digest(path)
    if broken == "changed_target":
        (tmp_path / record["target"]).write_bytes(b"changed bytes")
    else:
        del inputs[record[broken]]
    (tmp_path / "freeze.json").write_text(json.dumps({"inputs": inputs}))
    module = types.ModuleType("overlap_anchor_observe")
    module.completed_observations = lambda _: ({"records": [record]}, {})
    original_read = annotation.read
    def freeze_only(path):
        assert Path(path) == tmp_path / "freeze.json", "Unexpected semantic annotation read"
        return original_read(path)
    def forbidden_archive(*args, **kwargs):
        raise AssertionError("Target archive semantically accessed before all bindings passed")
    monkeypatch.setitem(sys.modules, "overlap_anchor_observe", module)
    monkeypatch.setattr(annotation, "ROOT", tmp_path)
    monkeypatch.setattr(annotation, "read", freeze_only)
    monkeypatch.setattr(annotation.np, "load", forbidden_archive)
    with pytest.raises(ValueError, match="Unbound or changed annotation input"):
        annotation.annotate(tmp_path)
    assert not (tmp_path / "annotations").exists()
    assert not (tmp_path / "annotation_complete.json").exists()
