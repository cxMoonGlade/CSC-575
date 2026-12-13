"""Audit prospective results with explicit range recovery and local acceptance costs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
import third_state_confirmation_audit as original
from third_state_acquisition_audit import Inputs
from third_state_acquisition_audit_r2 import combine_costs, validate_acceptance_link, verify_recovery_link


def audit(study, include_timing, process_paths, acquisition_audit):
    result = original.audit(study, include_timing, process_paths, acquisition_audit)
    inputs = Inputs()
    for name, expected in result["inputs"].items():
        inputs.read(name, expected)
    for path in (__file__, HERE / "third_state_acquisition_audit_r2.py", HERE / "third_state_range_recovery_audit.py"):
        inputs.read(path)
    acquisition = inputs.json(acquisition_audit / "run.json")
    if acquisition.get("schema") != "third_state_acquisition_audit_r2_v1":
        raise AssertionError("The confirmation cost audit requires the range-recovery acquisition audit")
    saved = acquisition["costs"]["independent_range_recovery_audit"]
    folder = inputs.path(saved["path"])
    inputs.read(folder / "run.json", saved["run_sha256"])
    inputs.read(folder / "input_hashes.json", saved["input_hashes_sha256"])
    recovery = verify_recovery_link(inputs, folder, acquisition["selection_sha256"], acquisition["selection_freeze_sha256"])
    expected_costs = combine_costs(acquisition["costs"], recovery)
    original.equal(acquisition["costs"], expected_costs)
    receipt = inputs.json(result["source_provenance"]["acquisition_receipt_path"])
    saved = acquisition["costs"]["local_acceptance_run"]
    acceptance = inputs.json(saved["path"], saved["sha256"])
    validate_acceptance_link(acceptance, receipt, folder, inputs)
    result["inputs"] = inputs.hashes
    result["costs"]["range_recovery_and_local_acceptance_cost_chain_verified"] = True
    result["audit"]["range_recovery_and_local_acceptance_cost_chain_verified"] = True
    result["audit"]["verified_files"] = len(inputs.hashes)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=ROOT / "results/whole_change/third_state_confirmation")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--acquisition-audit", type=Path, required=True)
    parser.add_argument("--evaluation-only", action="store_true")
    parser.add_argument("--process-time", action="append", default=[], metavar="STAGE=PATH")
    args = parser.parse_args()
    study, output = args.study.resolve(), args.output.resolve()
    required = [study / "evaluation/run.json"] + ([] if args.evaluation_only else [study / "timing/run.json"])
    if any(not path.is_file() for path in required) or output.exists():
        parser.error("Require completed result markers and a new audit output directory")
    process_paths = {}
    for value in args.process_time:
        stage, separator, path = value.partition("=")
        if not separator or stage not in ("infer", "evaluation", "timing") or stage in process_paths:
            parser.error("Supply each --process-time STAGE=PATH once")
        process_paths[stage] = Path(path).resolve()
    result = audit(study, not args.evaluation_only, process_paths, args.acquisition_audit.resolve())
    summary = result.pop("audit")
    output.mkdir(parents=True)
    for name, value in result.items():
        with (output / f"{name}.json").open("x") as stream:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write("\n")
    hashes = {str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path): original.digest(path) for path in sorted(output.iterdir())}
    with (output / "artifacts.json").open("x") as stream:
        json.dump(hashes, stream, indent=2)
    summary["artifact_manifest_sha256"] = original.digest(output / "artifacts.json")
    with (output / "run.json").open("x") as stream:
        json.dump(summary, stream, indent=2)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
