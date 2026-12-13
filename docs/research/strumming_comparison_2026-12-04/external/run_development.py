"""Run the saved development selection with one model instance."""
from pathlib import Path
import argparse
import json
import sys

source = Path(__file__).resolve().parent
project = source.parents[1] / "Proj"
sys.path.insert(0, str(project))
from chordrec.strum_external import file_hash, load_model, predict_audio, warmup

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
if args.output.exists():
    parser.error("Use a new output directory")
manifest = project / "docs/datasets/klangio_gst/manifest.json"
records = [r for r in json.loads(manifest.read_text())["records"] if r["split"] == "development"]
model, context = load_model(source, source / "checkpoints/wc/step=19000-f1=0.8225.ckpt")
context["warmup_seconds"] = warmup(model, context)
context["manifest_sha256"] = file_hash(manifest)
results = []
for record in records:
    for channel in ("phone", "line"):
        audio = project / record[channel + "_audio"]
        result = predict_audio(model, context, audio, args.output / audio.stem)
        results.append(result)
        print(json.dumps({"audio": audio.name, "events": result["events"]}), flush=True)
(args.output / "run.json").write_text(json.dumps(dict(
    context, split="development", recordings=[r["recording"] for r in records],
    audio_count=len(results), audio_to_intervals_seconds=sum(r["audio_to_intervals_seconds"] for r in results)),
    indent=2) + "\n")
