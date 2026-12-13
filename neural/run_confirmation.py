"""Run the frozen confirmation selection with one model instance."""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import json
import sys

project = Path(__file__).resolve().parents[1]
source = project.parent / "external/strumming-model"
sys.path.insert(0, str(project))
from chordrec.strum_external import file_hash, load_model, predict_audio, warmup

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
if args.output.exists():
    parser.error("Use a new output directory")
manifest = project / "docs/datasets/klangio_gst/manifest.json"
freeze_path = project / "results/strumming_comparison/confirmation_freeze.json"
freeze = json.loads(freeze_path.read_text())
checkpoint = source / "checkpoints/wc/step=19000-f1=0.8225.ckpt"


def verify_sources():
    for path, digest in freeze["sources"].items():
        if file_hash(project / path) != digest:
            raise ValueError(f"Frozen source changed: {path}")


verify_sources()
if file_hash(checkpoint) != freeze["checkpoint_sha256"] or freeze["external_onset_threshold"] != 0.3:
    raise ValueError("Checkpoint or onset threshold differs from the frozen comparison")
started = datetime.now(timezone.utc).isoformat()
if datetime.fromisoformat(started) <= datetime.fromisoformat(freeze["frozen_at_utc"]):
    raise ValueError("The run must follow the recorded freeze date")
args.output.mkdir(parents=True)
(args.output / "started.json").write_text(json.dumps({
    "started_at_utc": started, "freeze_sha256": file_hash(freeze_path),
    "source_checks_passed": True, "checkpoint_sha256": file_hash(checkpoint)
}, indent=2) + "\n")
records = [r for r in json.loads(manifest.read_text())["records"] if r["split"] == "confirmation"]
model, context = load_model(source, checkpoint)
context["warmup_seconds"] = warmup(model, context)
context["manifest_sha256"] = file_hash(manifest)
context["freeze_sha256"] = file_hash(freeze_path)
results = []
for record in records:
    for channel in ("phone", "line"):
        audio = project / record[channel + "_audio"]
        result = predict_audio(model, context, audio, args.output / audio.stem,
                               threshold=freeze["external_onset_threshold"])
        results.append(result)
        print(json.dumps({"audio": audio.name, "events": result["events"]}), flush=True)
verify_sources()
(args.output / "run.json").write_text(json.dumps(dict(
    context, split="confirmation", recordings=[r["recording"] for r in records],
    audio_count=len(results), audio_to_intervals_seconds=sum(r["audio_to_intervals_seconds"] for r in results),
    started_at_utc=started, completed_at_utc=datetime.now(timezone.utc).isoformat()),
    indent=2) + "\n")
