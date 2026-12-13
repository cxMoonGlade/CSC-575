"""Record the failed timing invocation separately from the completed benchmark."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
from third_state_confirmation_audit import parse_process_time


def audit(study, core_audit, output):
    if output.exists():
        raise FileExistsError(output)
    hashes = {}

    def read(path, expected=None):
        path = Path(path).resolve()
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if expected is not None and expected != digest:
            raise AssertionError(f"Hash differs: {path}")
        hashes[str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)] = digest
        return raw

    read(__file__)
    read(HERE / "third_state_confirmation_audit.py")
    frozen = json.loads(read(study / "execution_freeze.json"))
    failure = json.loads(read(study / "timing_invocation_failure.json"))
    for name, expected in failure["sha256"].items():
        read(ROOT / name, expected)
    assert failure["status"] == "failed_before_output_creation"
    assert failure["completed_timed_calls"] == 0 and failure["output_timing_directory_existed"] is False
    assert failure["method_or_frozen_source_changed"] is False
    timing_source = HERE / "third_state_timing.py"
    source_name = str(timing_source.relative_to(ROOT))
    source = read(timing_source, frozen["sources"][source_name]).decode()
    function = next(node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef) and node.name == "benchmark")
    calls = [node for node in ast.walk(function) if isinstance(node, ast.Call)]
    relative_line = min(node.lineno for node in calls if isinstance(node.func, ast.Attribute) and node.func.attr == "relative_to")
    mkdir_line = min(node.lineno for node in calls if isinstance(node.func, ast.Attribute) and node.func.attr == "mkdir")
    worker_line = min(node.lineno for node in calls if isinstance(node.func, ast.Attribute) and node.func.attr == "ModelWorker")
    assert relative_line < mkdir_line < worker_line
    console = read(study / "timing_console.log").decode()
    assert f"line {relative_line}, in benchmark" in console and "ValueError:" in console and "relative_to" in console
    failed_path = study / "timing_process_time.txt"
    success_path = study / "timing_absolute_process_time.txt"
    assert failed_path.resolve() != success_path.resolve()
    failed = parse_process_time(read(failed_path).decode(), require_success=False)
    successful = parse_process_time(read(success_path).decode())
    assert failed["exit_status"] == 1 and failed["wall_seconds"] == failure["process_wall_seconds"]
    timing = json.loads(read(study / "timing/run.json"))
    assert timing["calls"] == 420 and timing["all_predictions_exact"] and timing["source_and_input_hashes_unchanged"]
    checked = json.loads(read(core_audit / "run.json"))
    assert checked["timing_audited"] and checked["core_stage_process_coverage_complete"] and checked["records"] == 210
    result = {"schema": "third_state_timing_invocation_cost_audit_v1", "status": "passed",
              "failed_invocation": {"completed_timed_calls": 0, "process": failed,
                                    "evidence": "Saved traceback stops at frozen path conversion before output.mkdir and ModelWorker creation; prior validation and expected-interval reading still consumed work.",
                                    "source_lines": {"failure": relative_line, "output_creation": mkdir_line, "worker_creation": worker_line}},
              "successful_invocation": {"completed_timed_calls": timing["calls"], "process": successful},
              "sum_of_recorded_timing_invocation_process_walls_seconds": failed["wall_seconds"] + successful["wall_seconds"],
              "full_independent_audit": str(core_audit.relative_to(ROOT)), "input_sha256": hashes,
              "scope": "Supplementary invocation costs only. The 0.78-second failure is not a method prediction call or per-call method cost. Successful command wall already includes startup, warmup, comparison and writing; per-call timers are nested and are not added again. These two command walls are not the complete historical research cost."}
    with output.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--core-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.study.resolve(), args.core_audit.resolve(), args.output.resolve())))
