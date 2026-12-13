"""Run the frozen confirmation once, using fresh output directories."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from chordrec.complement_study import MANIFEST, check_freeze
from chordrec.run import save_json
from chordrec.strum_study import file_hash


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=ROOT / "results/complementary_evidence")
    args = parser.parse_args()
    study = args.study.resolve()
    frozen = check_freeze(study)
    if any((study / name).exists() for name in ("confirmation", "external/confirmation", "confirmation_commands.json")):
        parser.error("Confirmation outputs already exist; use a new study directory")
    document = json.loads(MANIFEST.read_text())
    audio = [str(ROOT / row[f"{channel}_audio"]) for row in document["records"] for channel in ("phone", "line")]
    environment = os.environ.copy()
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS", "NUMBA_NUM_THREADS"):
        environment[key] = "1"
    commands = [
        [str(ROOT.parent / ".venv-strumming/bin/python"), "-m", "chordrec.strum_external",
         "--source", frozen["external_root"], "--checkpoint", frozen["checkpoint"],
         "--audio", *audio, "--output", str(study / "external/confirmation"), "--device", "cuda", "--threads", "1"],
        [str(ROOT / ".venv/bin/python"), "-m", "chordrec.complement_study", "confirmation", "--output", str(study)],
        [str(ROOT / ".venv/bin/python"), "-m", "chordrec.complement_analysis", "--study", str(study), "--splits", "confirmation"],
    ]
    records = []
    freeze_hash = file_hash(study / "freeze.json")
    for index, command in enumerate(commands):
        check_freeze(study)
        started = datetime.now(timezone.utc).isoformat()
        log = study / f"confirmation_stage_{index}.log"
        with log.open("x") as handle:
            result = subprocess.run(command, cwd=ROOT, env=environment, stdout=handle, stderr=subprocess.STDOUT)
        records.append({"command": command, "started_utc": started,
                        "finished_utc": datetime.now(timezone.utc).isoformat(),
                        "exit_code": result.returncode, "log": str(log), "log_sha256": file_hash(log)})
        save_json(study / "confirmation_commands.json", {"freeze_sha256": freeze_hash, "stages": records})
        if result.returncode:
            raise RuntimeError(f"Confirmation stage {index} failed; see {log}")
        print(f"Completed confirmation stage {index}", flush=True)
    check_freeze(study)
    if file_hash(study / "freeze.json") != freeze_hash:
        raise ValueError("Freeze file changed during confirmation")


if __name__ == "__main__":
    main()
