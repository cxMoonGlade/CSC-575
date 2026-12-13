"""Accept all selected local files after an independently audited range recovery."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
DATA = ROOT / "docs/datasets/whole_change_confirmation"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def relative(path):
    return str(Path(path).resolve().relative_to(ROOT))


def publication_metadata(receipt, binding, verified_inputs, process_time_path):
    """Add acquisition provenance before the receipt's first atomic publication."""
    if any(name in receipt["input_sha256"] and receipt["input_sha256"][name] != value
           for name, value in verified_inputs.items()):
        raise ValueError("Recovery provenance cannot replace an original frozen input")
    document = dict(receipt)
    document["input_sha256"] = {**receipt["input_sha256"], **verified_inputs}
    document["transport_recovery"] = binding
    document["process_time_path"] = relative(process_time_path)
    document["process_time_scope"] = (
        "This process verifies existing local files with network access denied. "
        "The separate range-recovery process and earlier failed acquisition attempts "
        "retain their own process times and payload counts."
    )
    return document


def accept(recovery_freeze, range_audit, process_time_path):
    started = time.perf_counter()
    import third_state_acquire as original

    recovery_freeze = Path(recovery_freeze).resolve()
    range_audit = Path(range_audit).resolve()
    process_time_path = Path(process_time_path).resolve()
    if process_time_path != DATA / "local_acceptance_process_time.txt":
        raise ValueError("Use the distinct local_acceptance_process_time.txt output")
    if process_time_path.exists() and process_time_path.stat().st_size:
        raise FileExistsError("The local-acceptance process timer must be new")
    frozen = json.loads(recovery_freeze.read_text())
    if frozen["sources"].get(relative(__file__)) != digest(__file__):
        raise ValueError("The recovery freeze must include this exact acceptance program")
    audit = json.loads((range_audit / "run.json").read_text())
    if (audit.get("status") != "passed" or audit.get("eligible_to_local_accept") is not True
            or audit.get("selected_idmt_records") != 128):
        raise ValueError("A complete independent range audit is required")
    inputs = json.loads((range_audit / "input_hashes.json").read_text())
    if inputs.get(relative(recovery_freeze)) != digest(recovery_freeze):
        raise ValueError("The independent audit does not bind this recovery freeze")
    for name, expected in inputs.items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"A recovery input changed after its audit: {name}")
    selection, _ = original.check_selection_freeze(DATA / "selection.json", DATA / "selection_freeze.json")
    if any(not (ROOT / row["audio"]).is_file() for row in selection["records"]):
        raise ValueError("All 210 selected audio files must exist before local acceptance")
    bindings = [recovery_freeze, range_audit / "run.json", range_audit / "input_hashes.json", Path(__file__)]
    inputs.update({relative(path): digest(path) for path in bindings})
    binding = {
        "recovery_freeze": relative(recovery_freeze), "recovery_freeze_sha256": digest(recovery_freeze),
        "range_audit": relative(range_audit), "range_audit_run_sha256": digest(range_audit / "run.json"),
        "range_audit_inputs_sha256": digest(range_audit / "input_hashes.json"),
        "local_acceptance_program": relative(__file__), "local_acceptance_program_sha256": digest(__file__),
        "local_acceptance_run": relative(DATA / "local_acceptance_run.json"),
        "network_policy": "deny every request; verify all selected local source bytes",
        "cost_scope": "Receipt costs cover local acceptance only; range retrieval and failed attempts are separate.",
    }

    class NoNetworkTransfer(original.Transfer):
        def get(self, *args, **kwargs):
            raise RuntimeError("Local acceptance cannot make a network request")

    transfer_class, atomic = original.Transfer, original.atomic_new
    receipt_path = DATA / "acquisition_receipt.json"

    def publish(path, raw, data_root=DATA, root=ROOT):
        if Path(path).resolve() == receipt_path:
            document = publication_metadata(json.loads(raw), binding, inputs, process_time_path)
            raw = original.json_bytes(document)
        return atomic(path, raw, data_root, root)

    try:
        original.Transfer, original.atomic_new = NoNetworkTransfer, publish
        original.acquire(DATA / "selection.json", DATA / "selection_freeze.json", workers=1)
    finally:
        original.Transfer, original.atomic_new = transfer_class, atomic
    receipt = json.loads(receipt_path.read_text())
    if receipt["network_requests"] or receipt["costs"]["payload_bytes"] or receipt["costs"]["requests"]:
        raise AssertionError("Local acceptance recorded network traffic")
    if len(receipt["records"]) != 210 or not all(row["acquisition"]["reused"] for row in receipt["records"]):
        raise AssertionError("Local acceptance did not reuse all 210 selected files")
    run = {
        "status": "complete", "records": 210, "reused_records": 210, "network_denied": True,
        "network_requests": 0, "payload_bytes": 0,
        "selection_sha256": receipt["selection_sha256"],
        "selection_freeze_sha256": receipt["selection_freeze_sha256"],
        "receipt": relative(receipt_path), "receipt_sha256": digest(receipt_path),
        "attempt_log": receipt["attempt_log"], "attempt_log_sha256": receipt["attempt_log_sha256"],
        "transport_recovery": binding, "process_time_path": relative(process_time_path),
        "command_internal_seconds_before_run_write": time.perf_counter() - started,
        "cost_scope": "Internal wall excludes Python startup and this final record write; the external timer covers the complete local-acceptance process.",
    }
    original.atomic_new(DATA / "local_acceptance_run.json", original.json_bytes(run))
    print(json.dumps({"status": receipt["status"], "records": len(receipt["records"]),
                      "process_time_path": receipt["process_time_path"], "network_requests": 0}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recovery-freeze", type=Path, required=True)
    parser.add_argument("--range-audit", type=Path, required=True)
    parser.add_argument("--process-time", type=Path, default=DATA / "local_acceptance_process_time.txt")
    args = parser.parse_args()
    accept(args.recovery_freeze, args.range_audit, args.process_time)
