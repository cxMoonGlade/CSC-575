"""CPU-only checks of the two-generation result auditor; no real study reads."""
import importlib.util
import json
from pathlib import Path
import shutil

import pytest

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "docs/research/whole_change_2026-12-08"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


audit = load("cell_identity_fit_audit_r2_test", HERE / "cell_identity_fit_audit_r2.py")
old = load("cell_identity_fit_audit_r2_fixture", ROOT / "tests/test_cell_identity_fit_audit.py")


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True) + "\n")


def reuse_fixture(tmp_path, monkeypatch):
    parent, study = tmp_path / "cell_identity", tmp_path / "cell_identity_r2"
    parent.mkdir(); study.mkdir()
    for name in ("training", "observations"):
        (parent / name).mkdir()
        (parent / name / "fixture.bin").write_bytes(b"frozen toy arrays")
        (study / name).symlink_to(parent / name, target_is_directory=True)
    source = tmp_path / "source.py"; source.write_text("# Toy source\n")
    parent_frozen = {"sources": {str(source): audit.core.digest(source)}}
    dump(parent / "freeze.json", parent_frozen)
    parent_sha = audit.core.digest(parent / "freeze.json")
    for name, value in (("manifest.json", {"records": []}), ("training.json", {"fixture": True}),
                        ("target_complete.json", {"status": "complete", "freeze_sha256": parent_sha})):
        dump(parent / name, value)
        shutil.copy2(parent / name, study / name)
    frozen = {"schema": "cell_identity_numerical_r2_v1", "parent_study": str(parent),
        "parent_freeze_sha256": parent_sha, "sources": dict(parent_frozen["sources"]),
        "numerical_change": {"ftol_before": 1e-12, "ftol_after": 0.}, "partial_fit_warm_start": False,
        "fresh_data_used": False, "candidate": "cell_FC", "reused_directories": ["training", "observations"],
        "manifest_sha256": audit.core.digest(study / "manifest.json")}
    inputs = audit.core.Inputs(); inputs.track(parent / "freeze.json")
    monkeypatch.setattr(audit, "PARENT", parent)
    return parent, study, frozen, parent_frozen, inputs


def test_isolated_numerical_options_do_not_change_R1_module_or_source():
    before = audit.core.digest(audit.BASE_PATH)
    assert audit.core.OPTIONS == {"ftol": 0., "gtol": 1e-8, "maxiter": 1000}
    assert old.audit.OPTIONS == {"ftol": 1e-12, "gtol": 1e-8, "maxiter": 1000}
    assert audit.core is not old.audit
    assert audit.core.MODEL_GRADIENT_GATE == old.audit.MODEL_GRADIENT_GATE == 1e-6
    assert audit.core.digest(audit.BASE_PATH) == before


def test_exact_reuse_accepts_R1_marker_and_preserves_its_generation(tmp_path, monkeypatch):
    parent, study, frozen, old_frozen, inputs = reuse_fixture(tmp_path, monkeypatch)
    original_marker = (parent / "target_complete.json").read_bytes()
    audit.verify_reuse(study, parent, frozen, old_frozen, inputs)
    assert (study / "target_complete.json").read_bytes() == original_marker
    assert json.loads(original_marker)["freeze_sha256"] == frozen["parent_freeze_sha256"]


@pytest.mark.parametrize("mutation", ["redirect", "rewrite_target_generation", "warmstart", "old_source_changed"])
def test_reuse_rejects_identity_marker_or_scope_mutations(tmp_path, monkeypatch, mutation):
    parent, study, frozen, old_frozen, inputs = reuse_fixture(tmp_path, monkeypatch)
    if mutation == "redirect":
        copied = tmp_path / "same_bytes_different_training"
        shutil.copytree(parent / "training", copied)
        (study / "training").unlink(); (study / "training").symlink_to(copied, target_is_directory=True)
    elif mutation == "rewrite_target_generation":
        dump(study / "target_complete.json", {"status": "complete", "freeze_sha256": "pretend-new-freeze"})
    elif mutation == "warmstart":
        frozen["partial_fit_warm_start"] = True
    else:
        frozen["sources"] = {}
    with pytest.raises(ValueError):
        audit.verify_reuse(study, parent, frozen, old_frozen, inputs)


def test_required_input_binding_cannot_be_adopted_at_audit_time(tmp_path):
    path = tmp_path / "unbound.json"; path.write_text("{}")
    with pytest.raises(ValueError, match="Missing required"):
        audit.require_bound(audit.core.Inputs(), {"bindings": {}}, [path])
    frozen = {"bindings": {str(path): audit.core.digest(path)}}
    audit.require_bound(audit.core.Inputs(), frozen, [path])
    path.write_text('{"changed":true}')
    with pytest.raises(ValueError, match="Hash mismatch"):
        audit.require_bound(audit.core.Inputs(), frozen, [path])


def test_saved_toy_fit_uses_new_options_but_same_independent_numerical_gate(tmp_path):
    inputs, manifest, ledger, prediction, report = old.synthetic_saved_fit(tmp_path)
    report["fit_report"]["options"] = dict(audit.core.OPTIONS)
    path = Path(prediction["fits"][0]["report"])
    dump(path, report)
    prediction["fits"][0]["report_sha256"] = audit.core.digest(path)
    _, checked, _, _, _ = audit.core.audit_fits(inputs, tmp_path, manifest, ledger, prediction, "numpy")
    assert checked[0]["independent_gradient_inf"] < 1e-12
    assert checked[0]["zero_support_groups"] == 1
    with pytest.raises(ValueError, match="Fixed solver definition"):
        old.audit.audit_fits(inputs, tmp_path, manifest, ledger, prediction, "numpy")


def cost_fixture(tmp_path):
    parent, study, output = tmp_path / "cell_identity", tmp_path / "cell_identity_r2", tmp_path / "cell_identity_fit_audit_r2"
    parent.mkdir(); study.mkdir(); output.mkdir()
    paths = []
    for prefix, names in ((parent.name, ("prepare", "extract", "observe", "attach_targets", "fit_predict", "observation_audit", "failure_audit")),
                          (study.name, ("prepare", "fit_predict", "evaluate"))):
        for name in names:
            failed = prefix == parent.name and name == "fit_predict"
            path = tmp_path / (prefix + "_" + name + "_time.txt")
            path.write_text(f"elapsed_seconds={10.4 if failed else 1.}\nuser_seconds=.5\nsystem_seconds=.1\nmax_rss_kib=100\nexit_status={int(failed)}\n")
            paths.append(path)
    for filename in ("extraction_complete.json", "observations_complete.json", "target_complete.json"):
        dump(parent / filename, {"costs": {"fixture_nested_seconds": .3}})
    dump(parent / "fit_failure.json", {"elapsed_seconds": 9.6, "phases_seconds": {"fixture": 1.}, "numerical_report": {"fit_seconds": 1.3}})
    # The old synthetic benchmark did not record CPU fields: retain that limitation.
    (tmp_path / "cell_identity_synthetic_benchmark_time.txt").write_text("elapsed_seconds=4.63\nmax_rss_kib=100\nexit_status=0\n")
    # The running audit's incomplete timer must not be mistaken for completed cost.
    (tmp_path / "cell_identity_fit_audit_r2_time.txt").write_text("")
    context = {"frozen": {"prepare_seconds_before_freeze": .2}, "prediction": {"costs": {"fit": .3}}, "evaluation": {"costs": {"eval": .2}}}
    return parent, study, output, context, paths


def test_two_generation_costs_keep_failure_without_fictional_stages(tmp_path):
    parent, study, output, context, _ = cost_fixture(tmp_path)
    result = audit.cost_inventory(audit.core.Inputs(), study, parent, context, [{"fit_seconds_reported": .1}], output)
    assert result["required_two_generation_process_coverage_complete"]
    assert len(result["required_process_reports"]) == 10
    assert result["required_process_reports"]["R1_failed_fit_predict"]["elapsed_seconds"] == 10.4
    assert result["required_process_reports"]["R1_failed_fit_predict"]["exit_status"] == 1
    assert result["reported_required_process_wall_sum_seconds"] == pytest.approx(19.4)
    assert not result["R1_evaluation_or_R2_feature_extraction_imputed"]
    assert len(result["supplementary_process_reports"]) == 1
    assert not result["supplementary_process_reports"][0]["complete_cpu_wall_rss_exit"]
    assert result["sum_is_not_end_to_end_elapsed_time"] and not result["historical_research_cost_complete"]


def test_missing_required_cost_cannot_pass_successful_complete_audit(tmp_path):
    parent, study, output, context, paths = cost_fixture(tmp_path)
    paths[-1].unlink()
    with pytest.raises(ValueError, match="Missing required"):
        audit.cost_inventory(audit.core.Inputs(), study, parent, context, [], output)


def test_failure_attempt_is_saved_and_not_overwritten(tmp_path):
    output = tmp_path / "failure_audit"
    with pytest.raises(FileNotFoundError):
        audit.audit(tmp_path / "not_complete", tmp_path / "upstream", output, backend="numpy")
    result = json.loads((output / "run.json").read_text())
    assert result["status"] == "failed" and result["phase"] == "two_generation_binding"
    with pytest.raises(FileExistsError):
        audit.audit(tmp_path / "not_complete", tmp_path / "upstream", output, backend="numpy")
