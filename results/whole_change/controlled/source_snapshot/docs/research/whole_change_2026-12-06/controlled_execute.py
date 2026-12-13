"""Freeze the controlled-study implementation and run audio-only inference."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
OUTPUT = ROOT / "results/whole_change/controlled"
PROTOCOL_SHA256 = "78de5d2f94430b0625e0c6538d63583d806940d4c909e40e182acb89469a1f2f"
sys.path.insert(0, str(ROOT))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def check_protocol():
    from controlled_design import build, encoded
    path = HERE / "controlled_protocol.json"
    if digest(path) != PROTOCOL_SHA256 or path.read_bytes() != encoded(build()):
        raise ValueError("Controlled design differs from its pre-execution freeze")
    return json.loads(path.read_text())


def freeze():
    check_protocol()
    names = ["controlled_design.py", "controlled_protocol.md", "controlled_protocol.json",
             "controlled_render.py", "controlled_evaluate.py", "controlled_execute.py",
             "episode_diagnostic.py", "aba_contradiction.py"]
    files = [HERE / name for name in names]
    files += [ROOT / "tests" / name for name in
              ("test_controlled_render.py", "test_controlled_evaluate.py")]
    if (OUTPUT / "audio").exists() or (OUTPUT / "external").exists():
        raise FileExistsError("Execution artifacts already exist; cannot claim a pre-execution freeze")
    hashes = {str(path.relative_to(ROOT)): digest(path) for path in files}
    save(OUTPUT / "execution_freeze.json", {
        "date": "2026-12-06", "protocol_sha256": PROTOCOL_SHA256,
        "sources": hashes, "scope": "Fixed mechanism diagnostic on exposed source recordings",
        "prediction_inputs": "Audio only; scheduled attacks and construction labels used for evaluation only",
        "python": sys.version, "platform": platform.platform(),
    })
    for path in files:
        target = OUTPUT / "source_snapshot" / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    print(f"Frozen {len(hashes)} implementation files and protocol inputs", flush=True)


def check():
    protocol = check_protocol()
    frozen = json.loads((OUTPUT / "execution_freeze.json").read_text())
    for path, expected in frozen["sources"].items():
        if digest(ROOT / path) != expected:
            raise ValueError(f"Execution source changed: {path}")
    return protocol


def infer():
    protocol = check()
    validation_start = time.perf_counter()
    render_path = OUTPUT / "render_manifest.json"
    rendered = json.loads(render_path.read_text())
    if rendered["protocol_sha256"] != PROTOCOL_SHA256:
        raise ValueError("Rendered audio uses a different protocol")
    from controlled_render import verify_written
    verification = verify_written(protocol, rendered["clips"])
    validation_seconds = time.perf_counter() - validation_start
    # Strip construction labels and schedules before calling the model adapter.
    audio = [ROOT / row["planned_audio"] for row in protocol["clips"]]
    external = OUTPUT / "external"
    if external.exists():
        raise FileExistsError(external)
    inherited = protocol["inherited_method_freeze"]
    from chordrec.strum_external import load_model, warmup, predict_audio
    wall_start = time.perf_counter()
    model, context = load_model(inherited["external_root"], inherited["checkpoint"], "cuda", 1)
    context["warmup_seconds"] = warmup(model, context)
    for index, path in enumerate(audio):
        metadata = predict_audio(model, context, path, external / path.stem, threshold=0.3)
        if (index + 1) % 32 == 0 or index + 1 == len(audio):
            print(json.dumps({"completed": index + 1, "total": len(audio),
                              "wall_seconds": time.perf_counter() - wall_start}), flush=True)
    save(external / "run.json", {**context, "audio": [str(path) for path in audio],
                                "wall_seconds_including_output_io": time.perf_counter() - wall_start,
                                "pre_inference_validation_seconds": validation_seconds,
                                "validated_audio_count": verification["clips_checked"],
                                "render_manifest_sha256": digest(render_path),
                                "execution_freeze_sha256": digest(OUTPUT / "execution_freeze.json"),
                                "protocol_sha256": PROTOCOL_SHA256})
    check()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "check", "infer"))
    stage = parser.parse_args().stage
    if stage == "freeze":
        freeze()
    elif stage == "check":
        check()
        print("Controlled design, implementation and inherited method hashes match")
    else:
        infer()


if __name__ == "__main__":
    main()
