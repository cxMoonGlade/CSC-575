"""CPU-only checks of independent cross-readout reconstruction and identities."""
import copy
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("cross_audit_test", ROOT / "docs/research/whole_change_2026-12-08/cell_identity_cross_readout_audit.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def toy_model():
    return {"mean": np.array([1., 2., 3.]), "U": np.array([[1., 0.], [0., 1.], [0., 0.]]),
            "eigenvalues": np.array([4., 1.]), "theta": np.array([[0., 0., -3.], [1., -1., 0.], [0., 0., 1.]])}


def test_independent_basis_mean_scale_bias_and_discarded_direction():
    model = toy_model()
    values = m.reconstruct(np.array([.2, 1.]), np.array([[3., 2., 100.], [1., 6., -400.]]), model)
    np.testing.assert_array_equal(values["logits"], [[1., -1., -3.], [0., 0., 1.]])
    np.testing.assert_array_equal(values["path"], [0, 2])
    altered = m.reconstruct(values["times"], np.array([[3., 2., -1.e8], [1., 6., 1.e8]]), model)
    for key in m.KEYS: np.testing.assert_array_equal(values[key], altered[key])


def test_input_transfer_does_not_exchange_heads_whiteners():
    model = toy_model(); other = copy.deepcopy(model); other["mean"] = np.zeros(3)
    point = np.array([[1., 2., 3.]])
    cell = np.array([[3., 2., 3.]])
    pp, pc = (m.reconstruct(np.array([0.]), x, model) for x in (point, cell))
    cp, cc = (m.reconstruct(np.array([0.]), x, other) for x in (point, cell))
    assert not np.array_equal(pp["logits"], cp["logits"])
    assert not np.array_equal(pc["logits"], cc["logits"])
    np.testing.assert_array_equal(pc["logits"] - pp["logits"], [[1., -1., 0.]])


def test_exact_ties_empty_events_and_zero_retained_rank():
    model = {"mean": np.zeros(3), "U": np.empty((3, 0)), "eigenvalues": np.empty(0), "theta": np.zeros((1, 24))}
    values = m.reconstruct(np.array([0., .5]), np.ones((2, 3)), model)
    assert values["path"].tolist() == [0, 0] and values["top_tie_count"].tolist() == [24, 24]
    empty = m.reconstruct(np.empty(0), np.empty((0, 3)), model)
    assert empty["logits"].shape == (0, 24) and empty["path"].shape == (0,)


@pytest.mark.parametrize("key", sorted(m.KEYS))
def test_diagonal_exact_not_relaxed_by_reconstruction_tolerance(key):
    values = m.reconstruct(np.array([.2]), np.array([[3., 2., 3.]]), toy_model())
    old = {k: v.copy() for k, v in values.items()}
    old[key].flat[0] += 1 if np.issubdtype(old[key].dtype, np.integer) else 1e-14
    with pytest.raises(ValueError, match="Diagonal exact"):
        m.exact_diagonal(values, old)


def model_fixture():
    records = [{"id": str(i), "dataset": "toy", "source_group": str(i//2), "fit_group": "toy:" + str(i//2), "event_count": 2} for i in range(4)]
    spectrum = np.r_[np.zeros(778), 1., 4.]
    basis = np.zeros((780, 2)); basis[0, 0] = basis[1, 1] = 1.
    theta = np.zeros((3, 24))
    arrays = {"theta": theta, "whitener_mean": np.zeros(780), "whitener_U": basis,
              "whitener_eigenvalues": spectrum[-2:], "whitener_all_eigenvalues": spectrum}
    geometry = {"feature_dim": 780, "rank": 2, "tol": np.finfo(float).eps * 780 * 4., "training_groups": ["toy:1"], "training_rows": 4}
    fit = {"gradient": theta.tolist(), "candidate_theta": theta.tolist(), "training_groups": ["toy:1"], "accepted": True,
           "optimizer_success": True, "options": m.OPTIONS, "initialization": "zeros", "accept_grad_inf": 1e-6, "grad_inf": 0.}
    report = {"heldout_group": "toy:0", "method": "point_FC", "training_groups": ["toy:1"], "training_record_ids": ["2", "3"],
              "heldout_record_ids": ["0", "1"], "training_rows": 4, "heldout_rows": 4, "fit_report": fit, "whitener_metadata": geometry}
    return records, report, arrays


def test_complete_group_exclusion_and_original_numerical_acceptance():
    records, report, arrays = model_fixture()
    m.validate_model(report, arrays, records, "toy:0", "point_FC")
    report["training_record_ids"][0] = "0"
    with pytest.raises(ValueError, match="held-out group"):
        m.validate_model(report, arrays, records, "toy:0", "point_FC")


@pytest.mark.parametrize("mutation", ["success", "gate", "rank", "negative_spectrum"])
def test_original_model_failure_or_null_policy_change_rejected(mutation):
    records, report, arrays = model_fixture()
    if mutation == "success": report["fit_report"]["optimizer_success"] = False
    elif mutation == "gate":
        report["fit_report"]["gradient"][0][0] = 1.000001e-6
        report["fit_report"]["grad_inf"] = 1.000001e-6
    elif mutation == "rank": report["whitener_metadata"]["tol"] *= 2
    else: arrays["whitener_all_eigenvalues"][0] = -1.
    with pytest.raises(ValueError): m.validate_model(report, arrays, records, "toy:0", "point_FC")


def test_reference_identity_loss_not_cancelled_by_equal_match_count():
    a = {"reference_time": 1., "prediction_time": 1., "before": "C:maj", "after": "F:maj"}
    b = {"reference_time": 2., "prediction_time": 2., "before": "F:maj", "after": "G:maj"}
    trace = m.core.reference_identity_trace({"change_pairs": [a]}, {"change_pairs": [b]}, "change")
    assert trace["original_count"] == 1 and trace["retained_count"] == 0
    assert trace["lost"] == [a] and trace["new"] == [b]


@pytest.mark.parametrize("field", ["status", "target_reference_contents_read", "heldout_metrics_evaluated", "diagonals_exact", "new_fits"])
def test_all_output_marker_rejects_partial_or_changed_scope(field):
    prediction = {"status": "complete", "freeze_sha256": "f", "new_fits": 0,
                  "target_reference_contents_read": False, "heldout_metrics_evaluated": False, "diagonals_exact": True}
    evaluation = {"status": "complete", "freeze_sha256": "f", "prediction_complete_sha256": "p", "candidate_promoted": False}
    m.validate_markers(prediction, evaluation, "f", "p")
    prediction[field] = "partial" if field == "status" else 1 if field == "new_fits" else not prediction[field]
    with pytest.raises(ValueError, match="completion barrier"): m.validate_markers(prediction, evaluation, "f", "p")


def test_prior_audit_evidence_requires_explicit_frozen_binding(tmp_path):
    path = tmp_path / "run.json"; path.write_text('{"status":"passed"}')
    frozen = {"inputs": {m.relative(path): m.core.digest(path)}}
    assert m.bound_input(m.core.Inputs(), frozen, path) == path.resolve()
    frozen["inputs"].clear()
    with pytest.raises(ValueError, match="Missing frozen audit input"):
        m.bound_input(m.core.Inputs(), frozen, path)
    frozen["inputs"][m.relative(path)] = "0" * 64
    with pytest.raises(ValueError, match="Hash mismatch"):
        m.bound_input(m.core.Inputs(), frozen, path)


@pytest.mark.parametrize("changed_stage", [None, "prepare", "predict", "evaluate"])
def test_payload_bytes_independently_reconstructed_not_just_copied(tmp_path, changed_stage):
    study = tmp_path / "study"; (study / "source_snapshot").mkdir(parents=True)
    source = study / "source_snapshot/source.py"; source.write_text("abc")
    (study / "manifest.json").write_text("{}")
    prediction = study / "output.npz"; prediction.write_bytes(b"1234")
    evaluation = study / "output.json"; evaluation.write_text("[]")
    context = {"frozen": {"sources": {"source.py": "hash"}, "prepare_artifact_bytes_before_freeze": 5},
               "prediction": {"artifacts": {m.relative(prediction): "hash"}, "costs": {"artifact_bytes": 4}},
               "evaluation": {"artifacts": {m.relative(evaluation): "hash"}, "costs": {"artifact_bytes": 2}}}
    if changed_stage == "prepare": context["frozen"]["prepare_artifact_bytes_before_freeze"] += 1
    elif changed_stage: context[{"predict": "prediction", "evaluate": "evaluation"}[changed_stage]]["costs"]["artifact_bytes"] += 1
    if changed_stage:
        with pytest.raises(ValueError, match="file-payload bytes"): m.artifact_payloads(study, context)
    else: assert m.artifact_payloads(study, context) == {"prepare": 5, "predict": 4, "evaluate": 2}


def synthetic_producer(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("cross_producer_fixture", ROOT / "tests/test_cell_identity_cross_readout.py")
    fixture = importlib.util.module_from_spec(spec); spec.loader.exec_module(fixture)
    f = fixture.toy(tmp_path, monkeypatch)
    fixture.prepare(f)
    fixture.m.predict(f["study"])
    fixture.m.evaluate(f["study"])
    monkeypatch.setattr(m.core, "ROOT", f["root"])
    manifest = fixture.m.read(f["study"] / "manifest.json")
    models = {}
    for group, entries in manifest["models"].items():
        for method, path in entries.items():
            report = fixture.m.read(fixture.m.path_of(path))
            arrays = fixture.m.archive(fixture.m.path_of(report["arrays"]))
            models[group, method] = {"theta": arrays["theta"], **{k: arrays["whitener_" + k] for k in ("mean", "U", "eigenvalues")}}
    context = {"manifest": manifest, "models": models,
        "prediction": fixture.m.read(f["study"] / "prediction_complete.json"),
        "evaluation": fixture.m.read(f["study"] / "evaluation_complete.json")}
    return fixture, f, context


def test_full_synthetic_independent_reconstruction_targets_summaries_and_traces(tmp_path, monkeypatch):
    fixture, f, context = synthetic_producer(tmp_path, monkeypatch)
    m.validate_outputs(f["study"], context["manifest"], context["prediction"], context["evaluation"])
    rows, within, checks, summary = m.audit_outputs(m.core.Inputs(), f["study"], context)
    assert len(rows) == len(checks) == 16 and len(within) == 8
    assert len(summary["primary_contrasts"]) == 4
    assert sum(r["diagonal_exact"] is True for r in checks) == 8
    zero = [r for r in summary["rows_vs_original_E"] if r["level"] == "source_group" and r["name"] == "idmt:d"]
    assert len(zero) == 4 and all(r["group_mean_ce"] is None and r["defined_ce_groups"] == 0 for r in zero)
    assert {r["level"] for r in summary["rows_vs_original_E"]} == {"dataset", "population", "source_group"}
    for row in summary["rows_within_fixed_head"]:
        for group in row["group_rows"]:
            assert (group["point_ce"] is None) == (group["event_support_seconds"] == 0)


def test_group_CE_uses_whole_group_support_not_file_mean_or_zero_groups(tmp_path, monkeypatch):
    _, f, context = synthetic_producer(tmp_path, monkeypatch)
    rows, _, _, _ = m.audit_outputs(m.core.Inputs(), f["study"], context)
    sample = next(r for r in rows if r["method"] == "pp")
    varied = []
    for name, group, support, nll in (("a1", "A", 9., 9.), ("a2", "A", 1., 3.), ("b", "B", 1., 4.), ("z", "Z", 0., 0.)):
        row = copy.deepcopy(sample)
        row.update(id=name, evaluation_group=group, event_support_seconds=support, ce_numerator=nll)
        varied.append(row)
    summary = m.core.aggregate(varied)
    assert summary["group_mean_ce"] == pytest.approx((1.2 + 4.) / 2)
    assert summary["duration_ce"] == pytest.approx(16. / 11)
    assert summary["defined_ce_groups"] == 2 and summary["zero_event_support_groups"] == 1


def test_one_nonbeneficial_fixed_contrast_prevents_all_four_transfer_claim(tmp_path, monkeypatch):
    _, f, context = synthetic_producer(tmp_path, monkeypatch)
    rows, within, _, _ = m.audit_outputs(m.core.Inputs(), f["study"], context)
    for row in rows:
        per_second = {"pp": 2., "pc": 1., "cp": 2., "cc": 1.}[row["method"]]
        if row["dataset"] == "idmt" and row["method"] == "cc": per_second = 2.
        row["ce_numerator"] = row["event_support_seconds"] * per_second
    result = m.summaries(rows, within)
    assert sum(c["strictly_lower"] for c in result["primary_contrasts"]) == 3
    assert result["all_four_probability_transfer_criterion"] is False


@pytest.mark.parametrize("mutation", ["duplicate", "extra_file", "head", "evaluation_count"])
def test_complete_inventory_rejects_duplicate_extra_or_misowned_outputs(tmp_path, monkeypatch, mutation):
    _, f, context = synthetic_producer(tmp_path, monkeypatch)
    if mutation == "duplicate": context["prediction"]["records"][0] = context["prediction"]["records"][1]
    elif mutation == "extra_file": (f["study"] / "predictions/extra.txt").write_text("unbound")
    elif mutation == "head": context["prediction"]["records"][0]["head"] = "cell_FC"
    else: context["evaluation"]["within_head_rows"] -= 1
    with pytest.raises(ValueError): m.validate_outputs(f["study"], context["manifest"], context["prediction"], context["evaluation"])


def test_changed_cross_logit_is_detected_independently(tmp_path, monkeypatch):
    fixture, f, context = synthetic_producer(tmp_path, monkeypatch)
    path = f["study"] / "predictions/r0/pc.npz"
    data = fixture.m.archive(path); data["logits"][0, 0] += .01
    np.savez(path, **data)
    with pytest.raises(ValueError, match="Independent cross logits"):
        m.audit_outputs(m.core.Inputs(), f["study"], context)


def test_failure_run_is_preserved_and_cannot_be_overwritten(tmp_path):
    output = tmp_path / "audit"
    with pytest.raises(FileNotFoundError): m.audit(tmp_path / "absent", output)
    run = json.loads((output / "run.json").read_text())
    assert run["status"] == "failed" and run["new_optimization_calls"] == 0
    with pytest.raises(FileExistsError): m.audit(tmp_path / "absent", output)
