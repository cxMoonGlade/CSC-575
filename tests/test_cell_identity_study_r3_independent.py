"""Additional pre-freeze provenance mutations; synthetic fixtures only."""
import importlib.util
from pathlib import Path

import pytest

ROOT=Path(__file__).resolve().parents[1]
SPEC=importlib.util.spec_from_file_location("r3_independent_fixture",ROOT/"tests/test_cell_identity_study_r3.py")
base=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(base)


@pytest.mark.parametrize("section",["sources","bindings"])
def test_previous_generation_bytes_cannot_be_rebound_as_new_r3_inputs(tmp_path,monkeypatch,section):
    fixture=base.fixture(tmp_path,monkeypatch);r3=base.r3
    extra=fixture["prior"]/"previous_only.py"
    extra.write_text("preserved R2-only bytes\n")
    frozen_path=fixture["prior"]/"freeze.json";frozen=r3.read(frozen_path)
    frozen[section][r3.relative(extra)]=r3.digest(extra);base.dump(frozen_path,frozen)
    audit_path=fixture["failure_audit"]/"run.json";audit=r3.read(audit_path)
    audit["study_freeze_sha256"]=r3.digest(frozen_path);base.dump(audit_path,audit)
    extra.write_text("changed after the recorded R2 failure audit\n")
    with pytest.raises(ValueError,match="Bound bytes changed"):
        base.prepare(fixture)
    assert not fixture["study"].exists()


@pytest.mark.parametrize("field",["optimizer_objective","backend_objective_abs_difference","backend_gradient_max_abs_difference"])
def test_even_rebound_nonfinite_synthetic_reports_fail_the_unchanged_finite_gate(tmp_path,monkeypatch,field):
    fixture=base.fixture(tmp_path,monkeypatch);r3=base.r3
    path=fixture["synthetic"]/"fit.json";report=r3.read(path)
    report["report"][field]=float("nan");base.dump(path,report)
    run_path=fixture["synthetic"]/"run.json";run=r3.read(run_path)
    run["fit_report_sha256"]=r3.digest(path);base.dump(run_path,run)
    with pytest.raises(ValueError,match="numerical gate"):
        base.prepare(fixture)
    assert not fixture["study"].exists()


@pytest.mark.parametrize("field,value",[("gradient_condition_passes",False),
    ("optimizer_success_condition_passes",True),("combined_acceptance_passes",True),
    ("heldout_metrics_computed",True),("heldout_prediction_contents_read",True)])
def test_real_failure_audit_semantics_are_required_not_only_a_pass_string(tmp_path,monkeypatch,field,value):
    fixture=base.fixture(tmp_path,monkeypatch);r3=base.r3
    path=fixture["failure_audit"]/"run.json";audit=r3.read(path)
    audit[field]=value;base.dump(path,audit)
    with pytest.raises(ValueError,match="independently audited"):
        base.prepare(fixture)
    assert not fixture["study"].exists()
