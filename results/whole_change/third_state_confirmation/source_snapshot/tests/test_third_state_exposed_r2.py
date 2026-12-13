"""Reuse frozen semantic tests and exercise the narrow reconstruction check."""
import copy
import importlib.util
from pathlib import Path

import pytest


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ROOT = Path(__file__).resolve().parents[1]
original_tests = load_module("third_state_original_semantic_tests", ROOT / "tests/test_third_state_exposed.py")


@pytest.fixture(scope="module")
def study():
    return load_module("third_state_recovery_test", ROOT / "docs/research/whole_change_2026-12-06/third_state_exposed_r2.py")


# The original frozen tests run unchanged against the recovery module.
test_all_912_groups_zero_support_and_per_clip_preservation_remain = original_tests.test_all_912_groups_zero_support_and_per_clip_preservation_remain
test_third_state_actions_share_times_but_differ_in_identity = original_tests.test_third_state_actions_share_times_but_differ_in_identity
test_shared_anchors_and_inherited_observables_are_verified = original_tests.test_shared_anchors_and_inherited_observables_are_verified
test_reference_identity_loss_is_not_offset_by_new_matches = original_tests.test_reference_identity_loss_is_not_offset_by_new_matches
test_zero_events_keep_both_all_n_outputs_and_empty_actions = original_tests.test_zero_events_keep_both_all_n_outputs_and_empty_actions
test_every_prediction_precedes_scoring_on_temporary_synthetic_files = original_tests.test_every_prediction_precedes_scoring_on_temporary_synthetic_files


def evidence_pair(study):
    from chordrec.whole_decode import anchored_excursion_path
    times, neural, projection, _, duration = original_tests.acoustic()
    _, previous = anchored_excursion_path(times, neural, projection, duration)
    _, _, evidence, _ = study.predict_methods(times, neural, projection, duration)
    return previous, evidence["full_state_relabel"]


def test_roundoff_validation_does_not_change_either_input(study):
    previous, evidence = evidence_pair(study)
    evidence["runs"][0]["projection_mean"][0] += 5e-13
    for field in ("left_margin", "middle_margin", "right_margin"):
        evidence["aba_rows"][0][field] += 5e-13
    before = copy.deepcopy((previous, evidence))
    study.check_observables(evidence, previous)
    assert (previous, evidence) == before


@pytest.mark.parametrize("field", ("projection_mean", "left_margin", "middle_margin", "right_margin"))
def test_mean_and_margin_changes_above_absolute_tolerance_fail(study, field):
    previous, evidence = evidence_pair(study)
    if field == "projection_mean":
        evidence["runs"][0][field][0] += 2e-12
    else:
        evidence["aba_rows"][0][field] += 2e-12
    with pytest.raises(AssertionError, match="observable changed"):
        study.check_observables(evidence, previous)


def test_projection_validation_has_zero_relative_tolerance(study):
    previous, evidence = evidence_pair(study)
    previous["runs"][0]["projection_mean"][0] = 1e8
    evidence["runs"][0]["projection_mean"][0] = 1e8 + 1e-6
    with pytest.raises(AssertionError, match="projection_mean"):
        study.check_observables(evidence, previous)


@pytest.mark.parametrize("field", ("top1", "predicate", "eligibility", "time", "epsilon"))
def test_discrete_fields_times_and_method_epsilon_remain_exact(study, field):
    previous, evidence = evidence_pair(study)
    # A tolerable numeric reconstruction difference never excuses another change.
    evidence["runs"][0]["projection_mean"][0] += 1e-15
    if field == "top1":
        evidence["runs"][0]["projection_top1_state"] += 1
    elif field == "predicate":
        evidence["aba_rows"][0]["inner_below_both"] = False
    elif field == "eligibility":
        evidence["eligible_run_indices"] = []
    elif field == "time":
        evidence["event_times"][0] += 1e-15
    else:
        evidence["epsilon"] += 1e-15
    with pytest.raises(AssertionError):
        study.check_observables(evidence, previous)
