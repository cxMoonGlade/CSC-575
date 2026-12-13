"""Storage supplement to the completed independent overlap-context audit."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[3]
STUDY = ROOT / "results/whole_change/overlap_context"
OUT = ROOT / "results/whole_change/overlap_context_audit/storage.json"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    started, inputs, seen, stages = time.perf_counter(), {}, set(), {}
    for stage, filename in (("replay", "replay_artifacts.json"),
                            ("observations", "observations_complete.json"),
                            ("annotations", "annotation_complete.json")):
        path = STUDY / filename
        inputs[str(path.relative_to(ROOT))] = digest(path)
        content = json.loads(path.read_text())
        ledger = content if stage == "replay" else content["artifacts"]
        classes = defaultdict(lambda: {"files": 0, "bytes": 0})
        total = 0
        for name in ledger:
            if name in seen:
                raise ValueError("Storage artifact counted in more than one stage")
            seen.add(name)
            file = ROOT / name
            nbytes = file.stat().st_size
            total += nbytes
            kind = ("captured_segments" if file.name == "segment_outputs.npz" else
                    "replayed_adapter_outputs" if file.parent.name == "adapter" else
                    "observed_arrays" if stage == "observations" and file.suffix == ".npz" else
                    "observed_rows_and_cutpoints" if stage == "observations" else
                    "annotated_rows_and_summaries" if stage == "annotations" else "replay_provenance")
            classes[kind]["files"] += 1
            classes[kind]["bytes"] += nbytes
        stages[stage] = {"files": len(ledger), "bytes": total, "classes": dict(classes)}
    result = {"status": "passed", "stages": stages, "files": len(seen),
              "bytes": sum(row["bytes"] for row in stages.values()), "inputs": inputs,
              "source_sha256": digest(Path(__file__)), "wall_seconds": time.perf_counter() - started,
              "scope": "Apparent saved artifact bytes from the three already hash-verified stage ledgers; no old inputs, source snapshots, stage completion files, logs or audit files included. Sizes do not measure filesystem allocation or total historical research storage."}
    with OUT.open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
