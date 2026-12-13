"""Synthetic checks only: no exposed files are fitted or evaluated here."""
import copy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs/research/whole_change_2026-12-08/grouped_identity.py"
SPEC = importlib.util.spec_from_file_location("grouped_identity", SOURCE)
g = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(g)


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def synthetic_study(tmp_path):
    """Use the real fit/predict/evaluate stages with small, fully synthetic inputs."""
    study = tmp_path / "study"
    study.mkdir()
    records = []
    rng = np.random.default_rng(13)
    for i in range(7):
        constructed = i == 6
        times = np.array([.25, 1., 2.]) if i != 5 else np.array([])
        e = rng.uniform(size=(len(times), 24))
        p = rng.uniform(size=(len(times), 24))
        if i not in (4, 5):
            e *= .1
            e[np.arange(len(times)), [0, 2, 16]] = .9
        # Include mixed cells, a supported prefix, an unsupported file and an empty grid.
        reference = [(0., .75, "C:maj"), (.75, 1.7, "D:maj"), (1.7, 3., "E:min")] if i not in (4, 5) else []
        evidence = tmp_path / "inputs" / f"e{i}.npz"
        evidence.parent.mkdir(exist_ok=True)
        path = np.argmax(e, axis=1)
        np.savez_compressed(evidence, times=times, neural=e, projection=p, path_joint_model=path)
        target, support = g.cell_targets(times, reference, 3.)
        target_path = study / "targets" / f"r{i}.npz"
        target_path.parent.mkdir(exist_ok=True)
        np.savez_compressed(target_path, target_seconds=target)
        old = g.evaluate_intervals(reference, g.path_intervals(times, path, 3.), 3.)
        reference_path = study / "references" / f"r{i}.json"
        put(reference_path, {"id": f"r{i}", "reference": reference, "old_joint_metrics": old})
        records.append({"id": f"r{i}", "dataset": "constructed" if constructed else "klangio",
            "population": "constructed" if constructed else "synthetic_real", "source_group": f"recording_{i}",
            "channel": "phone", "tempo": None, "piece_id": None, "duration": 3.,
            "evidence": str(evidence), "evidence_sha256": g.digest(evidence),
            "target": str(target_path), "reference": str(reference_path), "fingering_group": "finger1" if constructed else None,
            "event_count": len(times), **support})
    groups = g.assign_folds(records, production=False)
    by_id = {r["id"]: r for r in records}
    for group in groups:
        group["event_support_seconds"] = sum(by_id[i]["event_support_seconds"] for i in group["members"])
        group["prefix_support_seconds"] = sum(by_id[i]["prefix_support_seconds"] for i in group["members"])
    manifest = {"records": records, "groups": groups, "methods": list(g.METHODS),
        "counts": {"records": 7, "groups": 6, "folds": 5, "fits": 18}}
    put(study / "manifest.json", manifest)
    inputs = {str(study / "manifest.json"): g.digest(study / "manifest.json")}
    for record in records:
        inputs.update({record[k]: g.digest(record[k]) for k in ("target", "reference", "evidence")})
    put(study / "freeze.json", {"schema": "grouped_identity_freeze_v1", "sources": {}, "inputs": inputs, "versions": {}})
    return study, manifest


def test_production_fold_groups_channels_tempi_and_namespace():
    records = [{"id": f"k{i}_{c}", "dataset": "klangio", "source_group": f"recording_{i}", "channel": c}
               for i in range(81) for c in ("phone", "line")]
    records += [{"id": f"i{i}_{c}_{t}", "dataset": "idmt", "source_group": f"piece_{i}", "channel": c, "tempo": t}
                for i in range(64) for c in ("acoustic_mic", "ibanez") for t in ("slow", "fast")]
    records += [{"id": f"c{i}", "dataset": "constructed"} for i in range(704)]
    groups = g.assign_folds(records)
    assert len(groups) == 145
    assert all(len({r["fold"] for r in records if r.get("fit_group") == group["group"]}) == 1 for group in groups)
    shuffled = copy.deepcopy(records[::-1])
    assert g.assign_folds(shuffled) == groups
    broken = copy.deepcopy(records)
    broken[0]["channel"] = "line"
    with pytest.raises(ValueError, match="both channels"):
        g.assign_folds(broken)
    twins = [{"id": "k", "dataset": "klangio", "source_group": "same"}, {"id": "i", "dataset": "idmt", "source_group": "same"}]
    assert len(g.assign_folds(twins, production=False)) == 2


def test_targets_keep_mixtures_prefix_and_unsupported_cells():
    target, support = g.cell_targets([.5, 1.5, 2.5], [(0., 1., "C:maj"), (1., 2., "D:maj")], 3.)
    assert target[0, 0] == .5 and target[0, 2] == .5
    assert target[1, 2] == .5 and not target[2].any()
    assert support == {"event_support_seconds": 1.5, "prefix_seconds": .5, "prefix_support_seconds": .5,
                       "full_support_seconds": 2., "zero_support_cells": 1, "mixed_cells": 1}
    empty, support = g.cell_targets([], [(0., 1., "C:maj")], 3.)
    assert empty.shape == (0, 24) and support["prefix_support_seconds"] == 1
    with pytest.raises(ValueError):
        g.cell_targets([1., 1.], [], 3.)
    with pytest.raises(ValueError):
        g.cell_targets([0.], [(0., 2., "C:maj"), (1., 3., "D:maj")], 3.)


@pytest.mark.parametrize("method", g.METHODS)
def test_analytic_gradient_and_group_sum_not_mean(method):
    rng = np.random.default_rng(3)
    x = rng.normal(size=(9, 24, 2))
    targets = rng.uniform(size=(9, 24))
    weights = targets / targets.sum() * 3  # Three normalized groups, not one mean.
    active = g.ACTIVE[method]
    beta = np.full(len(active), .3)
    value, gradient = g.objective(beta, x, weights, active)
    numerical = []
    for k in range(len(beta)):
        step = np.zeros(len(beta)); step[k] = 1e-6
        numerical.append((g.objective(beta + step, x, weights, active)[0] - g.objective(beta - step, x, weights, active)[0]) / 2e-6)
    np.testing.assert_allclose(gradient, numerical, rtol=0, atol=2e-8)
    repeated = g.objective(beta, np.repeat(x, 2, axis=0), np.repeat(weights / 2, 2, axis=0), active)
    np.testing.assert_allclose(repeated[0], value, atol=1e-12)
    assert g.objective(np.zeros(len(active)), x, weights, active)[0] == pytest.approx(3 * np.log(24))


def test_duplicate_sources_have_same_total_scale_objective_and_probabilities():
    rng = np.random.default_rng(9)
    e = rng.uniform(size=(12, 24))
    x = np.stack([e, e], axis=2)
    w = np.zeros((12, 24)); w[np.arange(12), e.argmax(axis=1)] = 1 / 4
    single, dual = g.fit_model(x, w, "E_only"), g.fit_model(x, w, "E_plus_P")
    assert single["accepted"] and dual["accepted"]
    assert sum(dual["beta"]) == pytest.approx(sum(single["beta"]), abs=1e-7)
    assert dual["objective"] == pytest.approx(single["objective"], abs=1e-12)
    np.testing.assert_allclose(g.predict(e, e, dual["beta"])[1], g.predict(e, e, single["beta"])[1], rtol=0, atol=1e-7)
    assert g.objective([.3, .7], x, w, [0, 1])[0] == pytest.approx(g.objective([1.], x, w, [0])[0], abs=1e-12)


def test_logit_argmax_ties_tiny_scale_empty_and_n_prefix():
    e = np.zeros((3, 24)); e[:, 5] = [1., 2., 3.]
    path, logp, ties = g.predict(e, e, [1e-200, 0.])
    assert path.tolist() == [5, 5, 5] and ties.tolist() == [1, 1, 1]
    assert np.argmax(np.exp(logp), axis=1).tolist() == [0, 0, 0]  # Why probability argmax is forbidden.
    assert g.path_intervals([.2, 1., 2.], path, 3.) == [(0., .2, "N"), (.2, 3., g.LABELS[5])]
    path, logp, ties = g.predict(e, e, [0., 0.])
    assert path.tolist() == [0, 0, 0] and ties.tolist() == [24, 24, 24]
    assert g.predict(np.empty((0, 24)), np.empty((0, 24)), [1., 1.])[0].shape == (0,)
    assert g.path_intervals([], np.array([], int), 3.) == [(0., 3., "N")]
    with pytest.raises(ValueError):
        g.predict(e, e, [-1., 0.])


def test_zero_support_has_only_total_scale_penalty():
    x = np.zeros((3, 24, 2)); w = np.zeros((3, 24))
    value, gradient = g.objective([.3, .7], x, w, [0, 1])
    assert value == .5
    np.testing.assert_array_equal(gradient, [1., 1.])
    fitted = g.fit_model(x, w, "E_plus_P")
    assert fitted["accepted"]
    np.testing.assert_allclose(fitted["beta"], [0., 0.], atol=1e-12, rtol=0)


def test_solver_success_and_independent_kkt_both_required(monkeypatch):
    x = np.zeros((1, 24, 2)); w = np.zeros((1, 24))
    def fake(beta, success):
        return lambda *a, **k: SimpleNamespace(x=np.array([beta]), success=success, status=0, message="test", nit=1, nfev=1)
    monkeypatch.setattr(g, "minimize", fake(0., False))
    assert not g.fit_model(x, w, "E_only")["accepted"]
    monkeypatch.setattr(g, "minimize", fake(1e-3, True))
    assert not g.fit_model(x, w, "E_only")["accepted"]
    monkeypatch.setattr(g, "minimize", fake(5e-7, True))
    report = g.fit_model(x, w, "E_only")
    assert report["accepted"] and not report["kkt_at_gtol"]
    monkeypatch.setattr(g, "minimize", fake(float("nan"), True))
    report = g.fit_model(x, w, "E_only")
    assert not report["accepted"] and not report["finite_numerical_result"] and report["objective"] is None


def test_own_fold_label_mutation_cannot_enter_training(tmp_path):
    study, manifest = synthetic_study(tmp_path)
    records = manifest["records"]
    groups = {v["group"]: v for v in manifest["groups"]}
    own = records[0]
    heldout = {k for k, v in groups.items() if v["fold"] == own["fold"]}
    train = set(groups) - heldout
    called = []
    def loader(record):
        called.append(record["id"])
        with np.load(record["target"]) as z:
            return z["target_seconds"]
    a = g.training_arrays(records, groups, train, heldout, loader=loader)
    assert own["id"] not in called and "r6" not in called
    original_model = g.fit_model(a[0], a[1], "E_plus_P")
    with np.load(own["target"]) as archive:
        changed = archive["target_seconds"][:, ::-1]
    np.savez_compressed(own["target"], target_seconds=changed)
    b = g.training_arrays(records, groups, train, heldout, loader=loader)
    for x, y in zip(a[:2], b[:2]):
        np.testing.assert_array_equal(x, y)
    new_model = g.fit_model(b[0], b[1], "E_plus_P")
    assert new_model["beta"] == original_model["beta"]
    arrays = g.read_evidence(own["evidence"], own["duration"])
    np.testing.assert_array_equal(g.predict(arrays["neural"], arrays["projection"], new_model["beta"])[0],
                                  g.predict(arrays["neural"], arrays["projection"], original_model["beta"])[0])
    with pytest.raises(ValueError, match="overlap"):
        g.training_arrays(records, groups, train | heldout, heldout)


def test_synthetic_full_flow_and_group_denominators(tmp_path):
    study, manifest = synthetic_study(tmp_path)
    with pytest.raises(FileNotFoundError):
        g.evaluate(study)
    assert not (study / "evaluation").exists()
    result = g.fit_predict(study)
    assert result == {"fits": 18, "prediction_rows": 21, "records": 7}
    _, marker, fits = g.completed_predictions(study)
    assert all("r6" not in f["training_record_ids"] for f in fits.values())
    result = g.evaluate(study)
    assert result["method_rows"] == 28 and result["zero_full_support_records"] == 2
    summaries = g.read_json(study / "evaluation/summaries.json")
    pool = next(r for r in summaries["rows"] if r["level"] == "dataset" and r["method"] == "E_only")
    assert pool["defined_ce_groups"] == 4 and pool["zero_event_support_groups"] == 2
    assert pool["stable_switches_delta"] == 0 and pool["labelled_identity_lost"] == 0 and pool["timing_identity_lost"] == 0
    positive = [r for r in pool["group_rows"] if r["ce"] is not None]
    assert pool["group_mean_ce"] == pytest.approx(np.mean([r["ce"] for r in positive]))
    assert pool["prefix_support_seconds"] == 1.
    assert pool["event_supported_accuracy"] > pool["duration_accuracy"]
    assert next(r for r in summaries["rows"] if r["level"] == "constructed")["records"] == 1


def test_complete_marker_rejects_duplicate_or_misowned_rows(tmp_path):
    study, _ = synthetic_study(tmp_path)
    g.fit_predict(study)
    path = study / "prediction_complete.json"
    original = g.read_json(path)
    altered = copy.deepcopy(original)
    altered["records"][0] = copy.deepcopy(altered["records"][1])
    put(path, altered)
    with pytest.raises(ValueError, match="duplicate"):
        g.completed_predictions(study)
    altered = copy.deepcopy(original)
    altered["records"][0]["archive"] = altered["records"][1]["archive"]
    put(path, altered)
    with pytest.raises(ValueError, match="ownership"):
        g.completed_predictions(study)
    put(path, original)
    g.completed_predictions(study)
    (study / "fits/extra.json").write_text("{}")
    with pytest.raises(ValueError, match="Unexpected"):
        g.completed_predictions(study)


def test_fixed_failure_saved_without_prediction_marker(tmp_path, monkeypatch):
    study, _ = synthetic_study(tmp_path)
    original = g.fit_model
    def failed(*args):
        model = original(*args)
        model["accepted"] = False
        return model
    monkeypatch.setattr(g, "fit_model", failed)
    with pytest.raises(RuntimeError, match="predeclared"):
        g.fit_predict(study)
    assert (study / "fit_failure.json").exists()
    assert not (study / "prediction_complete.json").exists()
    assert not (study / "evaluation").exists()


def test_optimizer_exception_is_preserved_without_retry(tmp_path, monkeypatch):
    study, _ = synthetic_study(tmp_path)
    def failed(*args):
        raise ArithmeticError("synthetic solver exception")
    monkeypatch.setattr(g, "fit_model", failed)
    with pytest.raises(ArithmeticError):
        g.fit_predict(study)
    report = g.read_json(study / "fit_failure.json")
    assert report["exception_type"] == "ArithmeticError" and not (study / "prediction_complete.json").exists()


def test_frozen_input_change_rejected(tmp_path):
    study, manifest = synthetic_study(tmp_path)
    g.check(study)
    Path(manifest["records"][0]["reference"]).write_text("{}")
    with pytest.raises(ValueError, match="Frozen input changed"):
        g.check(study)
