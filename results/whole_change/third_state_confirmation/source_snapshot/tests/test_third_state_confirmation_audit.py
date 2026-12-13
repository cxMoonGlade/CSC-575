"""Exercise independent-audit semantics using synthetic values only."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import zlib

import pytest


@pytest.fixture(scope="module")
def audit():
    path = Path(__file__).resolve().parents[1] / "docs/research/whole_change_2026-12-06/third_state_confirmation_audit.py"
    spec = importlib.util.spec_from_file_location("prospective_audit_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_metadata_coverage_keeps_control_and_paired_groups_separate(audit):
    selection = json.loads((audit.ROOT / "docs/datasets/whole_change_confirmation/selection.json").read_text())
    rows = [{**row, "processing_index": i} for i, row in enumerate(selection["records"])]
    audit.coverage(rows)
    wrong = copy.deepcopy(rows)
    next(r for r in wrong if r["cohort"] == "klangio_constant_control")["cohort"] = "klangio_primary"
    with pytest.raises(AssertionError):
        audit.coverage(wrong)
    with pytest.raises(AssertionError):
        audit.coverage(rows[:-1])


def test_process_timing_parses_units_and_rejects_incomplete_or_failed_runs(audit):
    gnu = "User time (seconds): 7.96\nSystem time (seconds): 0.65\nElapsed (wall clock) time (h:mm:ss or m:ss): 1:02:03.4\nMaximum resident set size (kbytes): 331180\nExit status: 0\n"
    result = audit.parse_process_time(gnu)
    assert result["wall_seconds"] == 3723.4 and result["maximum_rss_kb"] == 331180
    result = audit.parse_process_time("wall_seconds=5.26\nuser_seconds=7.96\nsystem_seconds=0.65\nmaximum_rss_kb=331180\nexit_status=0\n")
    assert result["wall_seconds"] == 5.26
    assert audit.parse_process_time(gnu.replace("Exit status: 0", "Exit status: 1"), require_success=False)["exit_status"] == 1
    for text in (gnu.replace("Exit status: 0", "Exit status: 1"), gnu.replace("Exit status: 0", ""),
                 gnu.replace("User time (seconds): 7.96\n", ""),
                 gnu.replace("Maximum resident set size (kbytes): 331180\n", ""),
                 gnu + gnu, gnu + "exit_status=0\n", gnu.replace("7.96", "nan"),
                 gnu.replace("0.65", "-0.65"), gnu.replace("1:02:03.4", "1:62:03.4")):
        with pytest.raises(AssertionError):
            audit.parse_process_time(text)


def test_process_stage_logs_must_have_distinct_resolved_paths_not_distinct_content(audit, tmp_path):
    text = "wall_seconds=5.26\nuser_seconds=7.96\nsystem_seconds=0.65\nmaximum_rss_kb=331180\nexit_status=0\n"
    first, second = tmp_path / "infer.txt", tmp_path / "evaluation.txt"
    first.write_text(text)
    second.write_text(text)
    with pytest.raises(AssertionError, match="multiple execution stages"):
        audit.process_records(audit.Inputs(), {"infer": first, "evaluation": first})
    result = audit.process_records(audit.Inputs(), {"infer": first, "evaluation": second})
    assert len(result) == 2 and result["infer"]["sha256"] == result["evaluation"]["sha256"]


def test_acquisition_cost_link_requires_complete_current_attempt_and_diagnostic_history(audit, tmp_path):
    folder, data, diagnostics = tmp_path / "audit", tmp_path / "data", tmp_path / "diagnostics"
    folder.mkdir()
    data.mkdir()
    records = [{"id": str(i), "audio_sha256": "synthetic"} for i in range(210)]
    receipt_path = data / "acquisition_receipt.json"
    receipt_path.write_text("{}")
    manifest = {"records": records, "selection_sha256": "chosen", "acquisition_receipt_sha256": audit.digest(receipt_path),
                "acquisition_receipt_path": str(receipt_path)}
    receipt = {"selection_freeze_sha256": "frozen"}
    absent = audit.acquisition_cost_link(audit.Inputs(), None, manifest, receipt)
    assert absent["all_attempt_process_wall_seconds"] is None and not absent["attempt_and_diagnostic_process_coverage_complete"]
    attempts, hashes = [], {str(receipt_path): audit.digest(receipt_path)}
    for name, wall, status in (("failed", 2., 1), ("successful", 3., 0)):
        directory = data / "attempts" / name
        directory.mkdir(parents=True)
        path = directory / "process_time.txt"
        path.write_text(f"wall_seconds={wall}\nuser_seconds=1\nsystem_seconds=0.2\nmaximum_rss_kb=100\nexit_status={status}\n")
        value = {"wall_seconds": wall, "user_seconds": 1., "system_seconds": .2, "max_rss_kbytes": 100., "exit_status": float(status)}
        hashes[str(path)] = audit.digest(path)
        attempts.append({"id": name, "status": "failed" if status else "complete", "process_time": value,
                         "process_logs": [{"path": str(path), "sha256": hashes[str(path)], **value}]})
    diagnostic = diagnostics / "third_state_transport_head_fixed"
    diagnostic.mkdir(parents=True)
    (diagnostic / "run.json").write_text("{}")
    shutil.copyfile(data / "attempts/successful/process_time.txt", diagnostic / "process_time.txt")
    hashes[str(diagnostic / "process_time.txt")] = audit.digest(diagnostic / "process_time.txt")
    costs = {"attempts": attempts, "warnings": [], "measured_process_wall_seconds": 5., "all_attempt_process_wall_seconds": 5.,
             "measured_user_seconds": 2., "measured_system_seconds": .4, "max_rss_kbytes_across_attempts": 100.,
             "transport_diagnostics": [{"path": str(diagnostic), "process_time": attempts[1]["process_time"]}]}
    run = {"status": "passed", "audit_mode": "complete", "expected_records": 210, "records": 210,
           "missing_ids": [], "incomplete_pairs": [], "selection_sha256": "chosen",
           "acquisition_receipt_sha256": audit.digest(receipt_path), "selection_freeze_sha256": "frozen",
           "verified_present_ids": [r["id"] for r in records], "costs": costs}
    (folder / "input_hashes.json").write_text(json.dumps(hashes))
    (folder / "records.json").write_text(json.dumps(records))
    def check(document):
        (folder / "run.json").write_text(json.dumps(document))
        return audit.acquisition_cost_link(audit.Inputs(), folder, manifest, receipt, diagnostic_root=diagnostics)
    result = check(run)
    assert result["attempt_and_diagnostic_process_coverage_complete"]
    assert result["costs"]["all_attempt_process_wall_seconds"] == 5.
    assert len(result["costs"]["transport_diagnostics"]) == 1
    for field, value in (("audit_mode", "partial"), ("acquisition_receipt_sha256", "other")):
        wrong = copy.deepcopy(run)
        wrong[field] = value
        with pytest.raises(AssertionError):
            check(wrong)
    wrong = copy.deepcopy(run)
    wrong["costs"]["attempts"] = wrong["costs"]["attempts"][1:]
    with pytest.raises(AssertionError, match="omits or duplicates an acquisition attempt"):
        check(wrong)
    wrong = copy.deepcopy(run)
    wrong["costs"]["transport_diagnostics"] = []
    with pytest.raises(AssertionError, match="omits or duplicates a transport diagnostic"):
        check(wrong)
    unknown = copy.deepcopy(run)
    unknown["status"] = "integrity_passed_cost_incomplete"
    unknown["costs"]["warnings"] = ["Earlier process cost was not measured."]
    unknown["costs"]["all_attempt_process_wall_seconds"] = None
    assert not check(unknown)["attempt_and_diagnostic_process_coverage_complete"]
    (data / "attempts/another_attempt").mkdir()
    with pytest.raises(AssertionError, match="omits or duplicates an acquisition attempt"):
        check(run)


def test_source_bytes_check_actual_git_blob_and_member_crc(audit, tmp_path):
    path = tmp_path / "synthetic.bin"
    data = b"synthetic source bytes"
    path.write_bytes(data)
    git = {"kind": "git_blob", "bytes": len(data), "git_blob": hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()}
    member = {"kind": "zip_member", "size": len(data), "crc32": f"{zlib.crc32(data):08x}"}
    audit.source_bytes(path, git)
    audit.source_bytes(path, member)
    path.write_bytes(data + b"changed")
    for specification in (git, member):
        with pytest.raises(AssertionError):
            audit.source_bytes(path, specification)


def test_frozen_timing_source_requires_recomputation_and_rejects_saved_feature_reads(audit, tmp_path):
    sources = ("docs/research/whole_change_2026-12-06/third_state_timing.py",
               "docs/research/complementary_evidence_2026-12-04/time_methods.py")
    for source in sources:
        target = tmp_path / "source_snapshot" / source
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(audit.ROOT / source, target)
    result = audit.timing_source_check(audit.Inputs(), tmp_path)
    assert "worker.predict" in result["run_method_calls"]
    target = tmp_path / "source_snapshot" / sources[0]
    target.write_text(target.read_text().replace("def run_method(method, audio, config, worker):", "def run_method(method, audio, config, worker):\n    np.load('saved_features.npz')", 1))
    with pytest.raises(AssertionError, match="Saved evidence"):
        audit.timing_source_check(audit.Inputs(), tmp_path)


def test_branch_counts_are_observed_and_zero_branches_remain_explicit(audit):
    rows = [{"cohort": "idmt_ibanez", "eligible": True, "c_is_third": third,
             "scoreable_overlap_seconds": overlap, "excursion_category": "other_excursion"}
            for third, overlap in ((False, 1.), (False, 0.), (True, 0.))]
    result = audit.observed_branches(rows, [])
    ibanez = next(r for r in result["cohorts"] if r["cohort"] == "idmt_ibanez")
    assert (ibanez["eligible_centres"], ibanez["a_class_centres"], ibanez["third_class_centres"]) == (3, 2, 1)
    assert not ibanez["third_identity_action_tested_on_scoreable_material"]
    assert len(result["isolated_branches"]) == 12 and all(r["episodes"] == 0 for r in result["isolated_branches"])


def test_identity_losses_fail_independent_criterion_even_when_net_matches_do_not_fall(audit):
    from chordrec.strum_metrics import evaluate_intervals
    constant = [(0., 3., "C:maj")]
    aba = [(0., 1., "C:maj"), (1., 2., "G:maj"), (2., 3., "C:maj")]
    false = [(0., .5, "C:maj"), (.5, .7, "F:maj"), (.7, 3., "C:maj")]
    rows = []
    for index, (reference, original, edited) in enumerate(((aba, aba, constant), (aba, constant, aba), (constant, false, constant))):
        before, after = evaluate_intervals(reference, original, 3), evaluate_intervals(reference, edited, 3)
        rows.append({"id": str(index), "cohort": "klangio_primary", "group_id": str(index), "channel": "phone",
                     "method": "full_state_relabel", **after, "original": before, **audit.comparison(before, after)})
    value = audit.summarize(rows, "klangio_primary", "cohort", "klangio_primary", "full_state_relabel")
    assert value["stable_switches_delta"] == -2 and value["correct_seconds_delta"] > 0
    assert value["labelled_matches_delta"] == value["timing_matches_delta"] == 0
    assert value["passes_joint_criterion"] and not value["strong_joint_criterion"]
    assert value["files_losing_labelled_identities"] == value["files_losing_timing_identities"] == ["0"]


def test_zero_support_does_not_count_as_a_successful_primary_endpoint(audit):
    from chordrec.strum_metrics import evaluate_intervals
    metric = evaluate_intervals([(0., 3., "N")], [(0., 3., "C:maj")], 3)
    row = {"id": "empty", "group_id": "piece", "method": "full_state_relabel", **metric,
           "original": metric, **audit.comparison(metric, metric)}
    value = audit.summarize([row], "idmt_ibanez", "source_group", "piece", "full_state_relabel")
    assert value["zero_support_files"] == 1 and value["duration_accuracy"] is None
    assert value["strong_joint_criterion"] is None
