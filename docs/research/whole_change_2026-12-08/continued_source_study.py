"""Freeze and measure a fixed intervention on a continuing recorded source."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import platform
import random
import shutil
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
OUTPUT = ROOT / "results/whole_change/continued_source"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

from chordrec.complement_decode import path_intervals, projection_cells
from chordrec.evaluate import _match_boundaries, prediction_intervals
from chordrec.model import LABELS, chord_templates, decode
from chordrec.run import read_intervals, save_intervals
from chordrec.strum_metrics import evaluate_intervals

METHODS = ("joint_model", "raw_P", "projection_viterbi")
CONDITIONS = ("retain", "at_remove", "early_remove")
SEED = 20261208


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def rel(path):
    return str(Path(path).resolve().relative_to(ROOT))


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def ledger(paths):
    return {rel(path): digest(path) for path in sorted(paths)}


def environment():
    from importlib.metadata import version
    return {"python": sys.version, "executable": sys.executable,
            "platform": platform.platform(),
            "packages": {name: version(name) for name in
                         ("numpy", "scipy", "soundfile", "librosa", "soxr", "mir_eval", "threadpoolctl")}}


def source_intent_reference(clip):
    old, new = clip["components"]["old"], clip["components"]["new"]
    end = new["natural_end_sample"] / 44100
    return [[0., .5, "N"], [.5, 2., old["label"]], [2., end, new["label"]], [end, 4.5, "N"]]


def prepare():
    from continued_source_render import build_manifest
    started = time.perf_counter()
    manifest = build_manifest()
    order = sorted(row["id"] for row in manifest["clips"])
    random.Random(SEED).shuffle(order)
    manifest["processing_order"] = order
    manifest["processing_seed"] = SEED
    manifest["methods"] = list(METHODS)
    manifest["source_intent_references"] = {row["id"]: source_intent_reference(row) for row in manifest["clips"]}
    manifest["projection_config"] = read(ROOT / "results/strumming_comparison/baseline_selection.json")["config"]
    manifest["scope"] = "Mechanism diagnostic using exposed source recordings; no learned method or fresh confirmation."
    save(OUTPUT / "design.json", manifest)
    save(OUTPUT / "prepare_run.json", {"wall_seconds": time.perf_counter() - started,
                                      "environment": environment(), "clips": len(order),
                                      "design_sha256": digest(OUTPUT / "design.json"),
                                      "audio_rendered": False, "model_outputs_read": False})


def freeze():
    design = read(OUTPUT / "design.json")
    if any((OUTPUT / name).exists() for name in ("audio", "external", "predictions", "evaluation")):
        raise FileExistsError("Cannot freeze after rendering or inference")
    paths = list((ROOT / "chordrec").glob("*.py"))
    paths += [HERE / name for name in ("continued_source_render.py", "continued_source_study.py",
                                      "continued_source_protocol.md")]
    paths += [ROOT / "tests" / name for name in
              ("test_continued_source_render.py", "test_continued_source_study.py")]
    paths += [OUTPUT / "design.json", OUTPUT / "prepare_run.json", OUTPUT / "startup_attempt.json",
              OUTPUT / "prepare_time.txt", OUTPUT / "prepare_wrong_environment_time.txt",
              ROOT / "results/strumming_comparison/baseline_selection.json"]
    paths += [ROOT / "docs/research/whole_change_2026-12-06/controlled_protocol.json"]
    for source in design["source_records"]:
        paths += [ROOT / source["audio"], ROOT / source["annotation"]]
    inherited = read(ROOT / "docs/research/whole_change_2026-12-06/controlled_protocol.json")["inherited_method_freeze"]
    for name in ("strum_external", "projection", "harmonic", "audio", "model", "complement_decode",
                 "strum_metrics", "evaluate", "run", "strum_study", "regions"):
        relative = f"chordrec/{name}.py"
        if digest(ROOT / relative) != inherited["sources"][relative]:
            raise ValueError(f"Inherited recognizer or metric implementation differs: {relative}")
    external = {str(Path(inherited["external_root"]) / p): expected
                for p, expected in inherited["external_sources"].items()}
    external[inherited["checkpoint"]] = inherited["checkpoint_sha256"]
    for path, expected in external.items():
        if digest(path) != expected:
            raise ValueError(f"Inherited external implementation differs: {path}")
    frozen = {"date": "2026-12-08", "inputs": ledger(set(paths)), "external_inputs": external,
              "environment": environment(), "checkpoint": inherited["checkpoint"],
              "external_root": inherited["external_root"],
              "audio_rendered": False, "predictions_evaluated": False}
    save(OUTPUT / "freeze.json", frozen)
    for path in paths:
        if path.suffix in (".py", ".md"):
            target = OUTPUT / "source_snapshot" / path.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
    print(json.dumps({"frozen_inputs": len(frozen["inputs"]), "clips": len(design["clips"])}), flush=True)


def check():
    frozen = read(OUTPUT / "freeze.json")
    for name, expected in frozen["inputs"].items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"Frozen input differs: {name}")
    for name, expected in frozen["external_inputs"].items():
        if digest(name) != expected:
            raise ValueError(f"Frozen external input differs: {name}")
    return read(OUTPUT / "design.json"), frozen


def ordered_clips(design):
    clips = {row["id"]: row for row in design["clips"]}
    if len(clips) != len(design["clips"]) or set(clips) != set(design["processing_order"]):
        raise ValueError("Processing order has missing or duplicate clips")
    if len(design["processing_order"]) != len(clips):
        raise ValueError("Repeated processing ID")
    return [clips[key] for key in design["processing_order"]]


def render():
    from continued_source_render import load_sources, render_clip, verify_clip, write_float_wav, verify_condition_group
    import soundfile as sf
    design, _ = check()
    started = time.perf_counter()
    folder = OUTPUT / "audio"
    folder.mkdir()
    load_start = time.perf_counter()
    sources = load_sources(design)
    load_seconds = time.perf_counter() - load_start
    rows, pair_rows, by_pair = [], [], defaultdict(list)
    for clip in ordered_clips(design):
        start = time.perf_counter()
        values = render_clip(clip, sources)
        rendering_seconds = time.perf_counter() - start
        path = folder / (clip["id"] + ".wav")
        start = time.perf_counter()
        write_float_wav(path, values)
        write_seconds = time.perf_counter() - start
        start = time.perf_counter()
        disk, sr = sf.read(path, dtype="float32")
        if sr != 44100 or not np.array_equal(disk, values):
            raise ValueError("WAV round trip changed samples")
        verified = verify_clip(clip, disk, sources)
        verification_seconds = time.perf_counter() - start
        rows.append({"id": clip["id"], "audio": rel(path), "audio_sha256": digest(path),
                     "rendering_seconds": rendering_seconds, "write_seconds": write_seconds,
                     "verification_seconds": verification_seconds, "verification": verified})
        by_pair[clip["pair_id"]].append(clip)
    for pair_id, clips in sorted(by_pair.items()):
        arrays = {clip["id"]: sf.read(folder / (clip["id"] + ".wav"), dtype="float32")[0] for clip in clips}
        pair_rows.append({"pair_id": pair_id, **verify_condition_group(clips, arrays, sources)})
    save(OUTPUT / "render_run.json", {"rows": rows, "paired_checks": pair_rows,
                                      "source_load_seconds": load_seconds,
                                      "wall_seconds": time.perf_counter() - started,
                                      "environment": environment(), "freeze_sha256": digest(OUTPUT / "freeze.json")})
    print(json.dumps({"rendered": len(rows), "paired_checks": len(pair_rows)}), flush=True)


def checked_audio(design):
    run = read(OUTPUT / "render_run.json")
    rows = {row["id"]: row for row in run["rows"]}
    if set(rows) != {clip["id"] for clip in design["clips"]}:
        raise ValueError("Rendered coverage differs")
    result = []
    for clip in ordered_clips(design):
        path = ROOT / rows[clip["id"]]["audio"]
        if digest(path) != rows[clip["id"]]["audio_sha256"]:
            raise ValueError(f"Rendered waveform changed: {path}")
        result.append(path)
    return result


def infer():
    from chordrec.strum_external import load_model, warmup, predict_audio
    design, frozen = check()
    paths = checked_audio(design)
    folder = OUTPUT / "external"
    folder.mkdir()
    started = time.perf_counter()
    model, context = load_model(frozen["external_root"], frozen["checkpoint"], "cuda", 1)
    context["warmup_seconds"] = warmup(model, context)
    costs = []
    for i, path in enumerate(paths):
        metadata = predict_audio(model, context, path, folder / path.stem, threshold=.3)
        costs.append({"id": path.stem, **{key: metadata[key] for key in
                      ("audio_loading_resampling_seconds", "enframe_seconds",
                       "network_including_spectrogram_seconds", "postprocessing_seconds",
                       "audio_to_intervals_seconds", "events")}})
        if (i + 1) % 64 == 0 or i + 1 == len(paths):
            print(json.dumps({"inferred": i + 1, "total": len(paths),
                              "wall_seconds": time.perf_counter() - started}), flush=True)
    save(folder / "run.json", {"context": context, "rows": costs,
                               "wall_seconds_including_output_io": time.perf_counter() - started,
                               "environment": environment(), "freeze_sha256": digest(OUTPUT / "freeze.json"),
                               "inputs": ledger([OUTPUT / "render_run.json", *paths]),
                               "outputs": ledger(p for p in folder.rglob("*") if p.is_file())})


def verify_ledger(values):
    for name, expected in values.items():
        if digest(ROOT / name) != expected:
            raise ValueError(f"Artifact changed: {name}")


def completed_run(run, stage, clip_ids):
    """Require every frozen clip and artifact before any reference is scored."""
    if stage not in ("external", "predictions"):
        raise ValueError("Unknown completion stage")
    ids = list(clip_ids)
    rows = [row["id"] for row in run["rows"]]
    if len(set(ids)) != len(ids) or len(rows) != len(ids) or set(rows) != set(ids):
        raise ValueError("Completion rows do not cover every clip exactly once")
    names = (("raw_outputs.npz", "frames.npz", "events.npz", "events.csv", "prediction.csv", "metadata.json")
             if stage == "external" else ("evidence.npz", *(name + ".csv" for name in METHODS)))
    expected = {rel(OUTPUT / stage / key / name) for key in ids for name in names}
    if set(run["outputs"]) != expected:
        raise ValueError("Completion artifact ledger is incomplete or unexpected")
    if run["freeze_sha256"] != digest(OUTPUT / "freeze.json"):
        raise ValueError("Completion is bound to a different freeze")
    required = {rel(OUTPUT / "render_run.json")}
    if stage == "predictions":
        required.add(rel(OUTPUT / "external/run.json"))
    else:
        required.update(rel(OUTPUT / "audio" / (key + ".wav")) for key in ids)
    if set(run["inputs"]) != required:
        raise ValueError("Completion input ledger differs from its stage")
    verify_ledger(run["inputs"])
    verify_ledger(run["outputs"])


def observe():
    """Compute only audio-derived features and complete prediction paths."""
    from chordrec.projection import extract_projected_features
    from threadpoolctl import threadpool_limits
    design, _ = check()
    paths = checked_audio(design)
    neural_run = read(OUTPUT / "external/run.json")
    completed_run(neural_run, "external", design["processing_order"])
    folder = OUTPUT / "predictions"
    folder.mkdir()
    started = time.perf_counter()
    costs = []
    for i, audio in enumerate(paths):
        record = folder / audio.stem
        record.mkdir()
        with np.load(OUTPUT / "external" / audio.stem / "events.npz", allow_pickle=False) as archive:
            times, neural = archive["times"], archive["chord_scores"]
        begin = time.perf_counter()
        with threadpool_limits(limits=1):
            features = extract_projected_features(audio, design["projection_config"])
        extraction_seconds = time.perf_counter() - begin
        features["chroma"] = features["harmonic"]
        begin = time.perf_counter()
        projected = projection_cells(features, times)
        cell_seconds = time.perf_counter() - begin
        decoder_seconds, prediction_paths = {}, {}
        order = METHODS[i % 3:] + METHODS[:i % 3]
        for method in order:
            begin = time.perf_counter()
            if method == "projection_viterbi":
                path = decode(features["chroma"], features["rms"],
                              {**design["projection_config"], "switch_penalty": 8.0})
                prediction = prediction_intervals(features["times"], path, features["duration"], LABELS)
            else:
                path = np.argmax(neural if method == "joint_model" else projected, axis=1)
                prediction = path_intervals(times, path, features["duration"])
            decoder_seconds[method] = time.perf_counter() - begin
            prediction_paths[method] = path
            if method == "joint_model":
                official = read_intervals(OUTPUT / "external" / audio.stem / "prediction.csv")
                if (len(official) != len(prediction) or
                        any(a[2] != b[2] or max(abs(a[0] - b[0]), abs(a[1] - b[1])) > 1e-9
                            for a, b in zip(official, prediction))):
                    raise ValueError("Reconstructed joint output differs from the released adapter")
            save_intervals(record / (method + ".csv"), prediction)
        np.savez_compressed(record / "evidence.npz", times=times, neural=neural, projection=projected,
                            projection_times=features["times"], chroma=features["chroma"], rms=features["rms"],
                            tuning=features["tuning"], duration=features["duration"],
                            **{"path_" + method: path for method, path in prediction_paths.items()})
        costs.append({"id": audio.stem, "feature_extraction_including_io_resampling_seconds": extraction_seconds,
                      "cell_aggregation_seconds": cell_seconds, "decoder_seconds": decoder_seconds,
                      "tuning": features["tuning"], "events": len(times)})
        if (i + 1) % 64 == 0 or i + 1 == len(paths):
            print(json.dumps({"observed": i + 1, "total": len(paths),
                              "wall_seconds": time.perf_counter() - started}), flush=True)
    save(folder / "run.json", {"rows": costs, "wall_seconds": time.perf_counter() - started,
                               "environment": environment(), "freeze_sha256": digest(OUTPUT / "freeze.json"),
                               "inputs": ledger([OUTPUT / "external/run.json", OUTPUT / "render_run.json"]),
                               "outputs": ledger(p for p in folder.rglob("*") if p.is_file()),
                               "reference_metrics_computed": False})


def correctness(neural_label, projection_label, target):
    if neural_label is None or projection_label is None:
        return "missing_event"
    return {(True, True): "both_correct", (True, False): "E_only_correct",
            (False, True): "P_only_correct", (False, False): "both_wrong"}[
                (neural_label == target, projection_label == target)]


def attribution(label, old, new):
    if label is None:
        return "missing"
    if label == new:
        return "old_and_new" if new == old else "new"
    return "old" if label == old else "other"


def common_projection(times, chroma, support, halfwindow=4096 / 22050):
    times, chroma = np.asarray(times), np.asarray(chroma)
    if (times.ndim != 1 or chroma.shape != (12, len(times)) or len(support) != 2
            or support[1] <= support[0] or not np.isfinite(support).all()
            or not np.isfinite(times).all() or not np.isfinite(chroma).all()
            or np.any(chroma < 0) or np.any(np.diff(times) <= 0)
            or not np.isfinite(halfwindow) or halfwindow <= 0):
        raise ValueError("Malformed common diagnostic support")
    keep = (times - halfwindow >= support[0] - 1e-12) & (times + halfwindow <= support[1] + 1e-12)
    if not keep.any():
        return np.flatnonzero(keep), None
    return np.flatnonzero(keep), chord_templates() @ chroma[:, keep].mean(axis=1)


def matched_event(times, targets=(.5, 2.0), tolerance=.1):
    times = np.asarray(times)
    matches = _match_boundaries(list(targets), times.tolist(), tolerance)
    result = []
    for target, detected in matches:
        indices = np.flatnonzero(times == detected)
        if len(indices) != 1:
            raise ValueError("Detected events must have unique times")
        result.append({"target": target, "detected": detected,
                       "index": int(indices[0]), "error_seconds": detected - target})
    return result


def summarize(rows, diagnostics):
    groups = defaultdict(list)
    for row in rows:
        for scope, fields in (("overall", ()), ("relation", ("relation",)),
                              ("instrument", ("instrument",)), ("fingering", ("fingering",)),
                              ("relation_instrument", ("relation", "instrument")),
                              ("relation_fingering", ("relation", "fingering"))):
            key = (scope, row["condition"], row["method"], tuple((field, row[field]) for field in fields))
            groups[key].append(row)
    summaries = []
    for (scope, condition, method, fields), group in sorted(groups.items()):
        sums = {key: sum(item[key] for item in group) for key in
                ("scoreable_seconds", "correct_seconds", "stable_switches", "change_matches",
                 "change_reference_count", "boundary_matches", "post_scoreable_seconds", "post_correct_seconds", "post_stable_switches")}
        summaries.append({"scope": scope, "condition": condition, "method": method, **dict(fields),
                          "clips": len(group), **sums,
                          "duration_accuracy": sums["correct_seconds"] / sums["scoreable_seconds"],
                          "post_duration_accuracy": sums["post_correct_seconds"] / sums["post_scoreable_seconds"]})
    diag_groups = defaultdict(list)
    for row in diagnostics:
        for relation in ("all", row["relation"]):
            diag_groups[relation, row["condition"]].append(row)
    diag_summary = []
    for (relation, condition), group in sorted(diag_groups.items()):
        diag_summary.append({"relation": relation, "condition": condition, "clips": len(group),
                             "native_correctness": dict(Counter(r["native_correctness"] for r in group)),
                             "oracle_correctness": dict(Counter(r["oracle_correctness"] for r in group)),
                             "matched_attacks": sum(len(r["attack_matches"]) for r in group),
                             "detected_events": sum(r["detected_events"] for r in group),
                             "unmatched_detected_events": sum(r["detected_events"] - len(r["attack_matches"]) for r in group),
                             "zero_common_projection_frames": sum(r["oracle_P"] is None for r in group)})
    return {"rows": summaries, "diagnostics": diag_summary,
            "aggregation": "Descriptive paired constructs and source families; no independent-clip inference."}


def paired_diagnostics(diagnostics):
    groups = defaultdict(dict)
    for row in diagnostics:
        if row["condition"] in groups[row["pair_id"]]:
            raise ValueError("Duplicate diagnostic condition")
        groups[row["pair_id"]][row["condition"]] = row
    result = []
    for pair_id, conditions in sorted(groups.items()):
        if set(conditions) != set(CONDITIONS):
            raise ValueError("Incomplete diagnostic condition triple")
        for left, right in (("retain", "at_remove"), ("at_remove", "early_remove")):
            a, b = conditions[left], conditions[right]
            result.append({"pair_id": pair_id, "relation": a["relation"], "instrument": a["instrument"],
                           "fingering": a["fingering"], "left": left, "right": right,
                           "native_transition": [a["native_correctness"], b["native_correctness"]],
                           "oracle_transition": [a["oracle_correctness"], b["oracle_correctness"]],
                           "native_E": [a["native_E"], b["native_E"]], "native_P": [a["native_P"], b["native_P"]],
                           "oracle_E": [a["oracle_E"], b["oracle_E"]], "oracle_P": [a["oracle_P"], b["oracle_P"]],
                           "new_event_time": [a["new_event_time"], b["new_event_time"]],
                           "tuning": [a["tuning"], b["tuning"]],
                           "oracle_E_max_abs_difference": float(np.max(np.abs(np.asarray(a["oracle_E_scores"]) - b["oracle_E_scores"]))),
                           "oracle_P_max_abs_difference": None if a["oracle_P_scores"] is None or b["oracle_P_scores"] is None else
                           float(np.max(np.abs(np.asarray(a["oracle_P_scores"]) - b["oracle_P_scores"])))})
    return result


def paired_metrics(rows):
    groups = defaultdict(dict)
    for row in rows:
        if row["condition"] in groups[row["pair_id"], row["method"]]:
            raise ValueError("Duplicate metric condition")
        groups[row["pair_id"], row["method"]][row["condition"]] = row
    result = []
    for (pair_id, method), conditions in sorted(groups.items()):
        if set(conditions) != set(CONDITIONS):
            raise ValueError("Incomplete metric condition triple")
        for left, right in (("retain", "at_remove"), ("at_remove", "early_remove")):
            a, b = conditions[left], conditions[right]
            item = {"pair_id": pair_id, "method": method, "relation": a["relation"],
                    "instrument": a["instrument"], "fingering": a["fingering"],
                    "left": left, "right": right, "delta_direction": "right minus left"}
            for key in ("correct_seconds", "duration_accuracy", "stable_switches", "change_matches",
                        "boundary_matches", "post_correct_seconds", "post_duration_accuracy", "post_stable_switches"):
                item["delta_" + key] = b[key] - a[key]
            for prefix in ("change", "boundary"):
                def identities(row):
                    return {(p["reference_time"], p["before"], p["after"]) for p in row[prefix + "_pairs"]}
                aa, bb = identities(a), identities(b)
                item[prefix + "_old_lost"] = [list(x) for x in sorted(aa - bb)]
                item[prefix + "_new_gained"] = [list(x) for x in sorted(bb - aa)]
            result.append(item)
    return result


def evaluate():
    design, _ = check()
    run = read(OUTPUT / "predictions/run.json")
    completed_run(run, "predictions", design["processing_order"])
    neural_run = read(OUTPUT / "external/run.json")
    completed_run(neural_run, "external", design["processing_order"])
    folder = OUTPUT / "evaluation"
    folder.mkdir()
    started = time.perf_counter()
    rows, diagnostics = [], []
    sources = {source["source_id"]: source for source in design["source_records"]}
    for clip in ordered_clips(design):
        record = OUTPUT / "predictions" / clip["id"]
        with np.load(record / "evidence.npz", allow_pickle=False) as data:
            saved = {key: data[key] for key in data.files}
        with np.load(OUTPUT / "external" / clip["id"] / "frames.npz", allow_pickle=False) as data:
            frame_times, frame_scores = data["times"], data["chord_scores"]
        old, new = sources[clip["old_source"]], sources[clip["new_source"]]
        identity = {key: clip[key] for key in ("id", "pair_id", "condition", "relation", "old_source", "new_source")}
        identity.update(instrument=old["instrument"], fingering=old["fingering"])
        reference = design["source_intent_references"][clip["id"]]
        for method in METHODS:
            prediction = read_intervals(record / (method + ".csv"))
            metrics = evaluate_intervals(reference, prediction, 4.5, tolerance=.1, stable_margin=.1)
            post = evaluate_intervals([[2., clip["components"]["new"]["natural_end_sample"] / 44100, new["label"]]], prediction, 4.5)
            rows.append({**identity, "method": method, **metrics,
                         "post_scoreable_seconds": post["scoreable_seconds"],
                         "post_correct_seconds": post["correct_seconds"],
                         "post_stable_switches": post["stable_switches"],
                         "post_duration_accuracy": post["duration_accuracy"]})
        matches = matched_event(saved["times"])
        match = next((row for row in matches if row["target"] == 2.0), None)
        index = match["index"] if match is not None else None
        native_e = LABELS[int(saved["path_joint_model"][index])] if index is not None else None
        native_p = LABELS[int(saved["path_raw_P"][index])] if index is not None else None
        selected, pscore = common_projection(saved["projection_times"], saved["chroma"], clip["oracle_common_interval_seconds"])
        fixed = int(np.argmin(np.abs(frame_times - 2.0)))
        if abs(frame_times[fixed] - 2.0) > 1e-12:
            raise ValueError("The fixed neural diagnostic frame must be at 2 seconds")
        escore = frame_scores[fixed]
        oracle_e = LABELS[int(np.argmax(escore))]
        oracle_p = LABELS[int(np.argmax(pscore))] if pscore is not None else None
        diagnostic = {**identity, "old_label": old["label"], "new_label": new["label"],
                      "detected_events": len(saved["times"]), "attack_matches": matches,
                      "new_event_time": match["detected"] if match else None,
                      "native_E": native_e, "native_P": native_p,
                      "native_correctness": correctness(native_e, native_p, new["label"]),
                      "oracle_E": oracle_e, "oracle_P": oracle_p,
                      "oracle_correctness": correctness(oracle_e, oracle_p, new["label"]) if pscore is not None else "missing_common_projection_support",
                      "oracle_E_scores": escore.tolist(), "oracle_P_scores": pscore.tolist() if pscore is not None else None,
                      "oracle_P_frame_indices": selected.tolist(), "oracle_support_seconds": clip["oracle_common_interval_seconds"],
                      "tuning": float(saved["tuning"])}
        for name in ("native_E", "native_P", "oracle_E", "oracle_P"):
            diagnostic[name + "_attribution"] = attribution(diagnostic[name], old["label"], new["label"])
        diagnostics.append(diagnostic)
    save(folder / "per_clip.json", rows)
    save(folder / "diagnostics.json", diagnostics)
    save(folder / "paired_diagnostics.json", paired_diagnostics(diagnostics))
    save(folder / "paired_metrics.json", paired_metrics(rows))
    save(folder / "summaries.json", summarize(rows, diagnostics))
    save(folder / "run.json", {"clips": len(diagnostics), "metric_rows": len(rows),
                               "wall_seconds": time.perf_counter() - started, "environment": environment(),
                               "inputs": ledger([OUTPUT / "predictions/run.json", OUTPUT / "external/run.json", OUTPUT / "freeze.json"]),
                               "outputs": ledger(p for p in folder.rglob("*") if p.is_file()),
                               "model_selected": False, "candidate_fitted": False,
                               "oracle_scores_are_diagnostics_only": True})
    print(json.dumps({"clips_evaluated": len(diagnostics), "metric_rows": len(rows)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "freeze", "check", "render", "infer", "observe", "evaluate"))
    stage = parser.parse_args().stage
    globals()[stage]()


if __name__ == "__main__":
    main()
