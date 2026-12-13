"""Record measured n17 costs, including preserved failed audit attempts."""
import hashlib
import json
from pathlib import Path
import re
import shutil
import time

ROOT = Path(__file__).resolve().parents[3]
STUDY = ROOT / "results/whole_change/overlap_anchor"
DEST = ROOT / "results/whole_change/overlap_anchor_audit_r3"
LEDGER = {}


def load(path, raw=False):
    data = path.read_bytes()
    LEDGER[str(path.relative_to(ROOT))] = hashlib.sha256(data).hexdigest()
    return data.decode() if raw else json.loads(data)


def timer(path):
    text = load(path, True)
    values = {}
    for key in ("elapsed_seconds", "max_rss_kib", "exit_status"):
        matches = re.findall(r"^" + key + r"=(\S+)\s*$", text, re.MULTILINE)
        assert len(matches) == 1
        values[key] = float(matches[0])
    return values


def main():
    started = time.perf_counter()
    load(Path(__file__), True)
    observe = load(STUDY / "observations_complete.json")
    annotate = load(STUDY / "annotation_complete.json")
    freeze = load(STUDY / "freeze.json")
    tests = load(ROOT / "docs/research/whole_change_2026-12-08/overlap_anchor_pre_execution_tests.json")
    passed = load(DEST / "run.json")
    assert passed["status"] == "passed"
    stages = {stage: timer(ROOT / f"results/whole_change/overlap_anchor_{stage}_time.txt")
              for stage in ("prepare", "observe", "annotate")}
    attempts = []
    for suffix, status in (("", "failed"), ("_r2", "failed"), ("_r3", "passed")):
        base = ROOT / ("results/whole_change/overlap_anchor_audit" + suffix)
        result = load(base / "run.json")
        external = timer(base.with_name(base.name + "_time.txt"))
        assert result["status"] == status
        assert external["exit_status"] == (0 if status == "passed" else 1)
        if status == "failed":
            diagnosis = load(base / "failure_diagnosis.json")
            snapshot = base / "audit_source.py"
            load(snapshot, True)
            assert LEDGER[str(snapshot.relative_to(ROOT))] == diagnosis["source_sha256"]
        else:
            source = ROOT / "docs/research/whole_change_2026-12-08/overlap_anchor_audit.py"
            load(source, True)
            assert LEDGER[str(source.relative_to(ROOT))] == result["audit_source_sha256"]
            shutil.copyfile(source, base / "audit_source.py")
        attempts.append(dict(directory=str(base.relative_to(ROOT)), status=status,
                             internal_wall_seconds=result["audit_wall_seconds"], external=external))
    observation_parts = {k: sum(r[k] for r in observe["costs"]) for k in
                         ("load_seconds", "observation_and_consistency_seconds", "write_seconds")}
    observation_parts.update({k: observe[k] for k in
                              ("pre_validation_seconds_nested", "post_validation_seconds_nested", "output_hash_seconds_nested")})
    assert sum(observation_parts.values()) <= observe["internal_seconds_before_marker_write"]
    annotation_parts = {k: annotate[k] for k in ("pre_validation_seconds_nested", "post_validation_seconds_nested")}
    annotation_parts["record_seconds_including_io"] = sum(r["seconds_including_io"] for r in annotate["costs"])
    assert sum(annotation_parts.values()) <= annotate["wall_seconds"]
    stage_seconds = sum(r["elapsed_seconds"] for r in stages.values())
    audit_seconds = sum(r["external"]["elapsed_seconds"] for r in attempts)
    result = dict(status="recorded", input_sha256=LEDGER, stage_external=stages,
        stage_internal_seconds=dict(prepare=freeze["prepare_internal_seconds_before_freeze_write"],
                                    observe=observe["internal_seconds_before_marker_write"], annotate=annotate["wall_seconds"]),
        nested_observation_seconds=observation_parts, nested_annotation_seconds=annotation_parts,
        unitemized_internal_seconds=dict(observe=observe["internal_seconds_before_marker_write"] - sum(observation_parts.values()),
                                        annotate=annotate["wall_seconds"] - sum(annotation_parts.values())),
        audit_attempts=attempts, experiment_stage_seconds=stage_seconds,
        all_measured_audit_attempt_seconds=audit_seconds, measured_experiment_and_audits_seconds=stage_seconds + audit_seconds,
        pre_execution_test_wrapper_seconds_separate=tests["wall_seconds"], storage=passed["storage"],
        scope="GNU wall times are added once. Nested phases are explanatory only. Failed audit attempts are included; no experiment stage failed. Developer validation is separate. Audit repair/read-only diagnostic previews were not timed; this is not total research cost. User/system CPU times were not recorded.",
        supplement_internal_seconds_before_write=time.perf_counter() - started)
    with (DEST / "costs_supplement.json").open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(json.dumps({k: result[k] for k in ("status", "experiment_stage_seconds", "all_measured_audit_attempt_seconds", "measured_experiment_and_audits_seconds")}))


if __name__ == "__main__":
    main()
