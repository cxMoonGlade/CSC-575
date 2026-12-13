"""Pure synthetic checks of the fixed disagreement-choice family."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("disagreement_choice", ROOT / "docs/research/whole_change_2026-12-08/disagreement_choice.py")
d = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(d)


def scores():
    e, p = np.zeros((4, 24)), np.zeros((4, 24))
    e[:, 3] = [4., 3., 2., 1.]
    p[:, 5] = [1., 2., 3., 4.]
    e[3] = p[3]  # Agreement bypasses any sign of the choice score.
    return e, p


def test_candidates_preserve_raw_scales_and_agreement_bypasses_positive_intercept():
    e, p = scores()
    candidates = d.candidate_evidence(e, p)
    np.testing.assert_array_equal(candidates["a"], [3, 3, 3, 5])
    np.testing.assert_array_equal(candidates["b"], [5, 5, 5, 5])
    np.testing.assert_array_equal(candidates["margins"], [[4, 1], [3, 2], [2, 3], [0, 0]])
    for intercept in (-100., 0., 100.):
        selected = d.choose(e, p, [intercept, 0., 0.])
        assert selected["path"][-1] == 5
        assert not selected["selected_projection"][-1]
    assert d.choose(e, p, [0., 0., 0.])["path"].tolist() == [3, 3, 3, 5]
    assert d.choose(e, p, [0., 1., 1.])["path"].tolist() == [3, 3, 5, 5]
    with pytest.raises(ValueError):
        d.choose(e, p, [0., -1., 0.])


def test_mixed_targets_both_wrong_and_agreement_are_not_hardened():
    e, p = scores()
    target = np.zeros((4, 24))
    target[0, [3, 5, 8]] = [.2, .5, .3]
    target[1, 8] = 1.  # Both candidates wrong, but the file/cell remains present.
    target[2, [3, 5]] = [.7, .3]
    target[3, 5] = 1.  # Agreement correct, excluded from the choice objective.
    candidates, weights = d.binary_targets(e, p, target)
    np.testing.assert_array_equal(weights, [[.2, .5], [0., 0.], [.7, .3], [0., 0.]])
    # The inherited full-group denominator is four seconds, not the 1.7
    # candidate-supported seconds left after agreement/both-wrong are removed.
    normalized = d.binary_targets(e, p, target / target.sum())[1]
    assert normalized.sum() == pytest.approx(1.7 / 4.)
    chosen = d.choose(e, p, [1., 0., 0.])
    metrics = d.conditional_metrics(e, p, target, chosen)
    assert metrics["disagreement_full_support_seconds"] == 3.
    assert metrics["disagreement_candidate_support_seconds"] == 1.7
    assert metrics["disagreement_both_wrong_support_seconds"] == pytest.approx(1.3)
    assert metrics["disagreement_correct_seconds"] == .8
    modified = candidates["margins"].copy(); modified[1] = [100., 200.]; modified[3] = [300., 400.]
    original = d.objective([.2, .3, .4], candidates["margins"], weights, (0, 1))
    changed = d.objective([.2, .3, .4], modified, weights, (0, 1))
    assert original[0] == changed[0]
    np.testing.assert_array_equal(original[1], changed[1])


@pytest.mark.parametrize("model", d.LEARNERS)
def test_analytic_gradient_for_fixed_family(model):
    rng = np.random.default_rng(10)
    margins, weights = rng.uniform(size=(8, 2)), rng.uniform(size=(8, 2)) / 4
    active = d.ACTIVE[model]
    parameters = np.r_[-.7, np.full(len(active), .3)]
    value, gradient = d.objective(parameters, margins, weights, active)
    finite_difference = []
    for i in range(len(parameters)):
        delta = np.zeros(len(parameters)); delta[i] = 1e-6
        finite_difference.append((d.objective(parameters + delta, margins, weights, active)[0]
                                 - d.objective(parameters - delta, margins, weights, active)[0]) / 2e-6)
    np.testing.assert_allclose(gradient, finite_difference, atol=2e-9, rtol=0)
    twice = d.objective(parameters, np.repeat(margins, 2, axis=0), np.repeat(weights / 2, 2, axis=0), active)
    assert twice[0] == pytest.approx(value, abs=1e-12)


def test_intercept_only_closed_form_negative_and_constant_margins_absorbed():
    margins = np.tile([1.5, 2.5], (3, 1))
    weights = np.array([[.6, .1], [.3, .2], [.4, .1]])
    optimum = np.log(weights[:, 1].sum()) - np.log(weights[:, 0].sum())
    for model in d.LEARNERS:
        fit = d.fit_model(margins, weights, model)
        assert fit["accepted"] and fit["optimizer_called"]
        assert fit["coefficients"][0] == pytest.approx(optimum, abs=1e-12)
        np.testing.assert_array_equal(fit["coefficients"][1:], [0., 0.])
        assert fit["penalty"] == 0
    assert optimum < 0


def test_common_margins_cannot_reduce_penalty_by_opposite_weight_cancellation():
    x = np.array([0., .2, .5, .8, 1.])
    margins = np.column_stack([x, x])
    weights = np.column_stack([1. - x, x])
    single, both = d.fit_model(margins, weights, "P_margin"), d.fit_model(margins, weights, "both")
    assert single["accepted"] and both["accepted"]
    np.testing.assert_allclose(both["coefficients"], single["coefficients"], atol=d.KKT_TOL, rtol=0)
    assert both["objective"] == pytest.approx(single["objective"], abs=1e-12)
    assert both["coefficients"][1] == 0


def test_zero_class_support_fails_before_solver_without_retry(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Solver must not run without both target classes")
    monkeypatch.setattr(d, "minimize", forbidden)
    margins = np.ones((2, 2))
    for weights, kind in ((np.zeros((2, 2)), "uninformative_candidate_targets"),
                          (np.array([[1., 0.], [1., 0.]]), "one_sided_candidate_targets")):
        fit = d.fit_model(margins, weights, "both")
        assert not fit["accepted"] and not fit["optimizer_called"] and fit["failure_kind"] == kind


def test_free_intercept_kkt_is_not_projected():
    assert d.projected_residual([0.], [3.]) == 3.
    assert d.projected_residual([-100., 0., 0.], [2., 3., -4.]) == 4.
    assert d.projected_residual([-100., 0., 0.], [2., 3., 4.]) == 2.
    # Avoid subtractive cancellation for an intercept much larger than its gradient.
    assert d.projected_residual([1e100], [1.]) == 1.


def test_solver_success_kkt_and_nonfinite_failure_are_independent(monkeypatch):
    margins = np.zeros((2, 2)); weights = np.ones((2, 2))
    def result(theta, success=True):
        return SimpleNamespace(x=np.array(theta), success=success, status=0, message="synthetic", nit=1, nfev=1)
    monkeypatch.setattr(d, "minimize", lambda *a, **k: result([0.], False))
    assert not d.fit_model(margins, weights, "intercept_only")["accepted"]
    monkeypatch.setattr(d, "minimize", lambda *a, **k: result([1.], True))
    assert not d.fit_model(margins, weights, "intercept_only")["accepted"]
    monkeypatch.setattr(d, "minimize", lambda *a, **k: result([float("nan")], True))
    assert not d.fit_model(margins, weights, "intercept_only")["accepted"]


def test_restricted_n13_uses_original_logit_operations_and_class_index_ties():
    e, p = np.zeros((2, 24)), np.zeros((2, 24))
    e[:, 5] = [1., 1.]; p[:, 2] = [1., 2.]
    control = d.restricted_n13(e, p, [1., 1.])
    learner = d.choose(e, p, [0., 1., 1.])
    assert control["path"].tolist() == [2, 2]
    assert learner["path"].tolist() == [5, 2]
    assert control["pair_tie_differs_from_E_priority"].tolist() == [True, False]
    logits = e + p
    np.testing.assert_array_equal(control["full_path"], np.argmax(logits, axis=1))
    np.testing.assert_array_equal(control["score"], logits[np.arange(2), control["b"]] - logits[np.arange(2), control["a"]])


def test_restricted_can_exclude_full_third_label_without_new_coefficients():
    e, p = np.zeros((1, 24)), np.zeros((1, 24))
    e[0, [1, 2, 3]] = [1., 0., .8]
    p[0, [1, 2, 3]] = [0., 1., .8]
    output = d.restricted_n13(e, p, [1., 1.])
    assert output["full_path"].tolist() == [3]
    assert output["path"].tolist() == [1]
    assert output["pair_exact_tie"].tolist() == [True]


def test_empty_cells_retained_and_bypass_targets_have_undefined_ce():
    empty = np.empty((0, 24))
    choice = d.choose(empty, empty, [0., 0., 0.])
    assert choice["path"].shape == (0,)
    metrics = d.conditional_metrics(empty, empty, empty, choice)
    assert metrics["conditional_binary_ce"] is None and metrics["disagreement_cells"] == 0
    e = np.zeros((1, 24)); e[0, 2] = 1
    target = np.zeros_like(e); target[0, 2] = 1
    choice = d.choose(e, e, [100., 0., 0.])
    assert choice["path"].tolist() == [2]
    assert d.conditional_metrics(e, e, target, choice)["conditional_binary_ce"] is None


def test_class_permutation_changes_only_candidate_and_output_labels():
    rng = np.random.default_rng(11)
    e, p = rng.uniform(size=(30, 24)), rng.uniform(size=(30, 24))
    target = rng.uniform(size=(30, 24)) / 30
    permutation = rng.permutation(24)
    inverse = np.argsort(permutation)
    original, weights = d.binary_targets(e, p, target)
    reordered, reordered_weights = d.binary_targets(e[:, permutation], p[:, permutation], target[:, permutation])
    np.testing.assert_array_equal(reordered["a"], inverse[original["a"]])
    np.testing.assert_array_equal(reordered["b"], inverse[original["b"]])
    np.testing.assert_array_equal(reordered["margins"], original["margins"])
    np.testing.assert_array_equal(reordered_weights, weights)
    fit = d.fit_model(original["margins"], weights, "both")
    changed = d.fit_model(reordered["margins"], reordered_weights, "both")
    assert fit["accepted"] and changed["accepted"] and fit["coefficients"] == changed["coefficients"]
    np.testing.assert_array_equal(d.choose(e[:, permutation], p[:, permutation], fit["coefficients"])["path"],
                                  inverse[d.choose(e, p, fit["coefficients"])["path"]])


def test_tie_diagnostics_separate_agreement_from_actual_choice_ties():
    e, p = scores()
    choice = d.choose(e, p, [0., 0., 0.])
    assert np.count_nonzero(choice["score_exact_tie"]) == 4
    assert np.count_nonzero(choice["disagreement_exact_tie"]) == 3
    control = d.restricted_n13(e, p, [0., 0.])
    assert np.count_nonzero(control["score_exact_tie"]) == 4
    assert np.count_nonzero(control["disagreement_exact_tie"]) == 3


def test_shared_class_offsets_do_not_change_candidates_or_relative_evidence():
    e, p = scores()
    target = np.ones_like(e)
    original, weights = d.binary_targets(e, p, target)
    shifted_e = e + np.array([3., -5., 10., -2.])[:, None]
    shifted_p = p + np.array([-2., 7., 4., 8.])[:, None]
    shifted, changed_weights = d.binary_targets(shifted_e, shifted_p, target)
    for key in original:
        np.testing.assert_array_equal(original[key], shifted[key])
    np.testing.assert_array_equal(weights, changed_weights)
    for theta in ([0., 0., 0.], [-1., 2., 3.]):
        np.testing.assert_array_equal(d.choose(e, p, theta)["path"], d.choose(shifted_e, shifted_p, theta)["path"])


def test_affine_margin_degeneracy_is_absorbed_by_intercept_without_penalty_reward():
    x, constant = np.array([.2, .5, .8]), 1.
    margins = np.column_stack([x, constant - x])
    weights = np.array([[.3, .1], [.2, .2], [.1, .3]])
    b, u, v = -.2, .3, .7
    dual = d.objective([b, u, v], margins, weights, (0, 1))
    single = d.objective([b + constant * v, u + v], margins, weights, (0,))
    assert dual[0] == pytest.approx(single[0], abs=1e-14)
    np.testing.assert_allclose(dual[1], [single[1][0], single[1][1], constant * single[1][0] + single[1][1]], atol=1e-14, rtol=0)
    e, p = np.zeros((3, 24)), np.zeros((3, 24))
    e[:, 3], p[:, 5] = x, constant - x
    np.testing.assert_array_equal(d.choose(e, p, [b, u, v])["path"], d.choose(e, p, [b + constant * v, u + v, 0.])["path"])


def prepared_synthetic_study(tmp_path):
    spec = importlib.util.spec_from_file_location("synthetic_n13_tests", ROOT / "tests/test_grouped_identity.py")
    previous_tests = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(previous_tests)
    previous, manifest = previous_tests.synthetic_study(tmp_path)
    for record in manifest["records"]:
        times = d.inherited.read_evidence(record["evidence"], record["duration"])["times"]
        e, p = np.zeros((len(times), 24)), np.zeros((len(times), 24))
        if len(times):
            e[np.arange(3), [0, 0, 16]] = .9
            p[np.arange(3), [2, 2, 16]] = .9
        path = np.argmax(e, axis=1)
        np.savez_compressed(record["evidence"], times=times, neural=e, projection=p, path_joint_model=path)
        record["evidence_sha256"] = d.inherited.digest(record["evidence"])
        reference = d.inherited.read_json(record["reference"])
        reference["old_joint_metrics"] = d.inherited.evaluate_intervals(reference["reference"], d.inherited.path_intervals(times, path, record["duration"]), record["duration"])
        previous_tests.put(Path(record["reference"]), reference)
    previous_tests.put(previous / "manifest.json", manifest)
    frozen = d.inherited.read_json(previous / "freeze.json")
    frozen["inputs"] = {path: d.inherited.digest(path) for path in frozen["inputs"]}
    previous_tests.put(previous / "freeze.json", frozen)
    d.inherited.fit_predict(previous)
    d.inherited.evaluate(previous)
    study = tmp_path / "choice"
    d.prepare(study, previous, production=False)
    return study, d.check(study)[0], previous_tests.put


def test_synthetic_24_fit_eight_output_flow_preserves_all_records_and_stage_barrier(tmp_path):
    study, manifest, _ = prepared_synthetic_study(tmp_path)
    with pytest.raises(FileNotFoundError):
        d.evaluate(study)
    assert not (study / "evaluation").exists()
    result = d.fit_predict(study)
    assert result == {"records": 7, "fits": 24, "prediction_rows": 56}
    _, marker, fits = d.completed_predictions(study)
    assert len(fits) == 24
    assert all("r6" not in f["training_record_ids"] for f in fits.values())
    result = d.evaluate(study)
    assert result["method_rows"] == 56 and result["zero_full_support_records"] == 2
    summary = d.inherited.read_json(study / "evaluation/summaries.json")
    assert summary["primary"] == "both" and not summary["model_selection_performed"]
    for row in summary["rows"]:
        if row["level"] == "dataset":
            assert row["records"] == 6 and row["zero_event_support_groups"] == 2
            assert "group_mean_ce" not in row and "duration_ce" not in row
            if row["method"] in ("raw_E", "raw_P", "n13_full"):
                assert row["pooled_conditional_binary_ce"] is None
            else:
                assert row["defined_conditional_ce_groups"] == 4
    original = next(r for r in summary["rows"] if r["level"] == "dataset" and r["method"] == "raw_E")
    assert original["correct_seconds_delta"] == 0 and original["labelled_identity_lost"] == original["timing_identity_lost"] == 0


def test_full_group_and_conditional_denominators_keep_three_distinct_cases(tmp_path):
    study, _, _ = prepared_synthetic_study(tmp_path)
    d.fit_predict(study); d.evaluate(study)
    rows = d.inherited.read_json(study / "evaluation/per_record.json")
    base = next(r for r in rows if r["id"] == "r0" and r["method"] == "both")
    import copy
    a, b, c = (copy.deepcopy(base) for _ in range(3))
    for name, row in zip(("zero_D", "positive_D_zero_C", "positive_C"), (a, b, c)):
        row.update(id=name, evaluation_group=name)
    a.update(event_support_seconds=0., disagreement_candidate_support_seconds=0., conditional_binary_ce_numerator=0.)
    b.update(event_support_seconds=2., disagreement_candidate_support_seconds=0., conditional_binary_ce_numerator=0.)
    c.update(event_support_seconds=4., disagreement_candidate_support_seconds=2., conditional_binary_ce_numerator=6.)
    result = d.summarize([a, b, c])
    by_group = {r["group"]: r for r in result["group_rows"]}
    assert by_group["zero_D"]["full_support_choice_risk"] is None
    assert by_group["positive_D_zero_C"]["full_support_choice_risk"] == 0
    assert by_group["positive_D_zero_C"]["conditional_binary_ce"] is None
    assert result["group_mean_full_support_choice_risk"] == .75  # mean(0, 6/4)
    assert result["group_mean_conditional_binary_ce"] == result["pooled_conditional_binary_ce"] == 3.
    assert result["duration_full_support_choice_risk"] == 1.
    assert result["defined_full_support_risk_groups"] == 2 and result["defined_conditional_ce_groups"] == 1


def test_own_heldout_targets_cannot_change_own_choice_fit(tmp_path):
    study, manifest, _ = prepared_synthetic_study(tmp_path)
    own = manifest["records"][0]
    groups, train, heldout, _ = d.fold_members(manifest, own["fold"])
    before = d.training_arrays(manifest["records"], groups, train, heldout)
    with np.load(own["target"]) as z:
        changed = z["target_seconds"][:, ::-1].copy()
    np.savez_compressed(own["target"], target_seconds=changed)
    after = d.training_arrays(manifest["records"], groups, train, heldout)
    for a, b in zip(before[:2], after[:2]):
        np.testing.assert_array_equal(a, b)
    assert own["id"] not in before[2]["training_record_ids"]
    assert before[2] == after[2]
    fitted_before = d.fit_model(*before[:2], "both")
    fitted_after = d.fit_model(*after[:2], "both")
    assert fitted_before["coefficients"] == fitted_after["coefficients"]


def test_barrier_rejects_duplicate_row_unbound_file_and_failed_fit(tmp_path, monkeypatch):
    study, _, put = prepared_synthetic_study(tmp_path)
    d.fit_predict(study)
    path = study / "prediction_complete.json"
    marker = d.inherited.read_json(path)
    duplicate = dict(marker); duplicate["records"] = [marker["records"][1], *marker["records"][1:]]
    put(path, duplicate)
    with pytest.raises(ValueError, match="Duplicate"):
        d.completed_predictions(study)
    put(path, marker)
    (study / "predictions/extra.json").write_text("{}")
    with pytest.raises(ValueError, match="Unbound"):
        d.completed_predictions(study)
    failure_path = tmp_path / "failed"
    d.prepare(failure_path, Path(d.check(study)[0]["previous_study"]), production=False)
    original = d.fit_model
    def fail(*args):
        result = original(*args); result["accepted"] = False; return result
    monkeypatch.setattr(d, "fit_model", fail)
    with pytest.raises(RuntimeError):
        d.fit_predict(failure_path)
    assert (failure_path / "fit_failure.json").exists() and not (failure_path / "prediction_complete.json").exists()
