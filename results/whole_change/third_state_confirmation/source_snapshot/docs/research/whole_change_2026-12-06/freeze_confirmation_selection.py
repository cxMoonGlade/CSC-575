"""Seal the reviewed source list and fixed method before acquiring new audio."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
DATA = ROOT / "docs/datasets/whole_change_confirmation"
SELECTION = DATA / "selection.json"
FREEZE = DATA / "selection_freeze.json"
PROTOCOL = HERE / "third_state_confirmation_protocol.md"
DEVELOPMENT = ROOT / "results/whole_change/third_state_exposed_r2"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def relative(path):
    return str(Path(path).resolve().relative_to(ROOT))


def freeze():
    started = time.perf_counter()
    from third_state_acquire import check_selection_freeze, verify_hashes
    from third_state_confirmation_selection import build
    from third_state_exposed_r2 import check as check_development
    if FREEZE.exists():
        raise FileExistsError(FREEZE)
    if any((ROOT / row["audio"]).exists() for row in json.loads(SELECTION.read_text())["records"]):
        raise ValueError("The selection must be sealed before acquiring its selected audio")
    check_development(DEVELOPMENT)
    selection = json.loads(SELECTION.read_text())
    if selection != build():
        raise ValueError("Selection differs from its metadata-only reconstruction")
    inputs = dict(selection["input_sha256"])
    for path in (DEVELOPMENT / "execution_freeze.json", DEVELOPMENT / "evaluation/run.json",
                 ROOT / "results/whole_change/third_state_independent_audit_r2/run.json",
                 ROOT / "results/strumming_comparison/baseline_selection.json",
                 ROOT / "results/strumming_comparison/external/development/run.json",
                 ROOT / "results/complementary_evidence/freeze.json"):
        inputs[relative(path)] = digest(path)
    sources = [Path(__file__), PROTOCOL, HERE / "third_state_confirmation_selection.py",
               HERE / "third_state_acquire.py", HERE / "third_state_protocol.md",
               ROOT / "tests/test_third_state_confirmation_selection.py",
               ROOT / "tests/test_third_state_acquire.py", ROOT / "tests/test_whole_relabel.py",
               ROOT / "tests/test_whole_decode.py", *sorted((ROOT / "chordrec").glob("*.py"))]
    source_hashes = {relative(path): digest(path) for path in sources}
    old = json.loads((ROOT / "results/complementary_evidence/freeze.json").read_text())
    external = {str(Path(old["external_root"]) / name): value for name, value in old["external_sources"].items()}
    external[old["checkpoint"]] = old["checkpoint_sha256"]
    for values in (inputs, source_hashes, external):
        verify_hashes(values)
    snapshot = DATA / "selection_source_snapshot"
    for path in sources:
        target = snapshot / relative(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        raw = path.read_bytes()
        if target.exists():
            if target.read_bytes() != raw:
                raise FileExistsError(f"Existing source snapshot differs: {target}")
        else:
            with target.open("xb") as stream:
                stream.write(raw)
    document = {
        "schema": "third_state_selection_freeze_v1", "created_utc": datetime.now(timezone.utc).isoformat(),
        "selection_path": relative(SELECTION), "selection_sha256": digest(SELECTION),
        "protocol_path": relative(PROTOCOL), "protocol_sha256": digest(PROTOCOL),
        "sources": source_hashes, "input_sha256": inputs, "external_input_sha256": external,
        "source_snapshot": relative(snapshot), "records": len(selection["records"]),
        "development_execution_freeze_sha256": digest(DEVELOPMENT / "execution_freeze.json"),
        "method": "full_state_relabel", "fixed_control": "third_state_veto",
        "scope": "Pre-acquisition source/method freeze. No new selected audio exists. Actual audio hashes and the evaluation/timing programs will receive a separate execution freeze before inference.",
        "metadata_freeze_wall_before_write_seconds": time.perf_counter() - started,
    }
    with FREEZE.open("x") as stream:
        json.dump(document, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    check_selection_freeze(SELECTION, FREEZE)
    print(json.dumps({"records": document["records"], "freeze": relative(FREEZE),
                      "sha256": digest(FREEZE), "new_audio_acquired": False}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "check"))
    args = parser.parse_args()
    if args.stage == "freeze":
        freeze()
    else:
        from third_state_acquire import check_selection_freeze
        selection, _ = check_selection_freeze(SELECTION, FREEZE)
        print(f"Frozen selection matches: {len(selection['records'])} records")
