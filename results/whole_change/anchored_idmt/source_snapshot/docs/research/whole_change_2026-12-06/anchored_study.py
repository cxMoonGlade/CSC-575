"""Freeze and evaluate the fixed excursion decoder on all 128 exposed IDMT files."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import platform
import shutil
import sys
import time
import wave

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
OUTPUT = ROOT / "results/whole_change/anchored_idmt"
INVENTORY = HERE / "idmt_continuous_inventory.json"
PROTOCOL = HERE / "anchored_excursion_protocol.md"
BASELINE = ROOT / "results/strumming_comparison/baseline_selection.json"
EXPECTED = ROOT / "results/strumming_comparison/external/development/run.json"
INHERITED = ROOT / "results/complementary_evidence/freeze.json"
METHODS = ("joint_model", "projection_viterbi8", "relative", "anchored_excursion")
EXTERNAL_FILES = ("raw_outputs.npz", "frames.npz", "events.npz", "events.csv", "prediction.csv", "metadata.json")
CONTEXT_KEYS = ("source_sha256", "checkpoint_sha256", "adapter_sha256", "chord_labels",
                "sample_rate", "fps", "segment_seconds")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def relative(path):
    return str(Path(path).resolve().relative_to(ROOT))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def validate_pairs(records, pieces=64):
    """Keep both tempi of every piece, including files with no scoring support."""
    groups = defaultdict(list)
    ids = []
    for row in records:
        if row["id"] != f"idmt_{row['tempo']}_{row['piece_id']}":
            raise ValueError("ID does not identify its piece and tempo")
        groups[row["piece_id"]].append(row["tempo"])
        ids.append(row["id"])
    if (len(groups) != pieces or len(ids) != 2 * pieces or len(set(ids)) != len(ids)
            or any(sorted(tempi) != ["fast", "slow"] for tempi in groups.values())):
        raise ValueError("Incomplete or repeated piece/tempo pairs")
    return groups


def build_manifest():
    from chordrec.idmt import load_chords
    from chordrec.strum_metrics import _chord_reference, _events
    inventory = json.loads(INVENTORY.read_text())
    for path, expected in inventory["input_sha256"].items():
        if digest(ROOT / path) != expected:
            raise ValueError(f"Inventory input changed: {path}")
    rows = []
    # Keep inventory order: all slow files, then all fast files. No score filtering.
    for index, row in enumerate(inventory["records"]):
        audio, annotation = ROOT / row["audio"], ROOT / row["annotation"]
        with wave.open(str(audio)) as stream:
            samples, sr = stream.getnframes(), stream.getframerate()
            if (sr, stream.getnchannels(), stream.getsampwidth()) != (44100, 1, 2):
                raise ValueError("IDMT source audio format changed")
        duration = samples / sr
        reference, symbols = load_chords(annotation)
        supported = _chord_reference(reference, duration)
        scoreable = sum(b - a for a, b, _ in supported)
        if (duration != row["audio_seconds"] or abs(scoreable - row["scoreable_chord_seconds"]) > 1e-9
                or len(_events(supported)) != row["scoreable_change_count"]):
            raise ValueError("Original loader no longer agrees with the inventory")
        rows.append({key: row[key] for key in ("piece_id", "tempo", "audio", "annotation",
                     "audio_sha256", "annotation_sha256")} | {
            "id": f"idmt_{row['tempo']}_{row['piece_id']}", "processing_index": index,
            "genre": row["piece_id"].rsplit("_", 1)[0], "sample_rate": sr, "samples": samples,
            "duration_seconds": duration, "reference_intervals": reference,
            "converted_symbols": symbols, "scoreable_seconds": scoreable,
            "zero_chord_support": scoreable == 0, "reference_changes": len(_events(supported))})
    validate_pairs(rows)
    if sum(r["zero_chord_support"] for r in rows) != 13:
        raise ValueError("Expected all 13 zero-support recordings")
    return {"scope": "Development evidence on 128 exposed recordings of 64 pieces; no fresh confirmation",
            "reference_policy": inventory["policy"], "reference_scope": inventory["reference_scope"],
            "inventory_sha256": digest(INVENTORY), "protocol_sha256": digest(PROTOCOL),
            "methods": METHODS, "config": json.loads(BASELINE.read_text())["config"],
            "threshold": 0.3, "cpu_threads": 1, "device": "cuda",
            "tolerance_seconds": 0.1, "stable_margin_seconds": 0.1, "records": rows}


def freeze(output=OUTPUT):
    if output.exists():
        raise FileExistsError("Use a new directory for a pre-execution freeze")
    manifest = build_manifest()
    inherited = json.loads(INHERITED.read_text())
    files = sorted((ROOT / "chordrec").glob("*.py"))
    files += [Path(__file__), PROTOCOL, INVENTORY, BASELINE, EXPECTED, INHERITED,
              HERE / "controlled_evaluate.py", HERE / "episode_diagnostic.py",
              ROOT / "tests/test_anchored_study.py", ROOT / "tests/test_whole_decode.py",
              ROOT / "tests/test_controlled_evaluate.py"]
    if not (ROOT / "chordrec/whole_decode.py").is_file():
        raise FileNotFoundError("Integrate and review whole_decode.py before freezing")
    hashes = {relative(path): digest(path) for path in files}
    inputs = {r[key]: r[key + "_sha256"] for r in manifest["records"] for key in ("audio", "annotation")}
    for name, expected in inherited["external_sources"].items():
        if digest(Path(inherited["external_root"]) / name) != expected:
            raise ValueError(f"External source changed: {name}")
    if digest(inherited["checkpoint"]) != inherited["checkpoint_sha256"]:
        raise ValueError("Released checkpoint changed")
    save(output / "manifest.json", manifest)
    save(output / "execution_freeze.json", {
        "sources": hashes, "inputs": inputs, "manifest_sha256": digest(output / "manifest.json"),
        "external_root": inherited["external_root"], "external_sources": inherited["external_sources"],
        "checkpoint": inherited["checkpoint"], "checkpoint_sha256": inherited["checkpoint_sha256"],
        "python": sys.version, "platform": platform.platform(),
        "prediction_inputs": "Audio-derived features and neural events only; references are evaluation inputs"})
    for path in files:
        target = output / "source_snapshot" / relative(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    check(output)
    print("Frozen all 128 recordings, references and implementation sources", flush=True)


def check(output=OUTPUT):
    frozen = json.loads((output / "execution_freeze.json").read_text())
    if digest(output / "manifest.json") != frozen["manifest_sha256"]:
        raise ValueError("Manifest changed")
    for group in ("sources", "inputs"):
        for path, expected in frozen[group].items():
            if digest(ROOT / path) != expected:
                raise ValueError(f"Frozen {group} changed: {path}")
    for path, expected in frozen["external_sources"].items():
        if digest(Path(frozen["external_root"]) / path) != expected:
            raise ValueError(f"External source changed: {path}")
    if digest(frozen["checkpoint"]) != frozen["checkpoint_sha256"]:
        raise ValueError("Checkpoint changed")
    manifest = json.loads((output / "manifest.json").read_text())
    validate_pairs(manifest["records"])
    return manifest, frozen


def infer(output=OUTPUT):
    command_start = time.perf_counter()
    expected_python = ROOT.parent / ".venv-strumming/bin/python"
    if Path(sys.prefix).resolve() != expected_python.parent.parent.resolve():
        raise RuntimeError(f"Run infer with {expected_python}")
    validation_start = time.perf_counter()
    manifest, frozen = check(output)
    validation_seconds = time.perf_counter() - validation_start
    # Only audio paths and opaque output IDs reach the model adapter.
    audio_inputs = [(r["id"], ROOT / r["audio"]) for r in manifest["records"]]
    external = output / "external"
    if external.exists():
        raise FileExistsError(external)
    from chordrec.strum_external import load_model, warmup, predict_audio
    wall_start = time.perf_counter()
    model, context = load_model(frozen["external_root"], frozen["checkpoint"], "cuda", 1)
    context["warmup_seconds"] = warmup(model, context)
    for index, (identifier, audio) in enumerate(audio_inputs):
        predict_audio(model, context, audio, external / identifier, threshold=0.3)
        print(f"[{index + 1}/{len(audio_inputs)}] {identifier}", flush=True)
    inference_wall = time.perf_counter() - wall_start
    hashes = {relative(p): digest(p) for p in sorted(external.rglob("*")) if p.is_file()}
    post_start = time.perf_counter()
    check(output)
    post_seconds = time.perf_counter() - post_start
    save(external / "artifacts.json", hashes)
    save(external / "run.json", {**context, "records": [i for i, _ in audio_inputs],
        "manifest_sha256": digest(output / "manifest.json"),
        "execution_freeze_sha256": digest(output / "execution_freeze.json"),
        "artifact_manifest_sha256": digest(external / "artifacts.json"),
        "pre_inference_validation_seconds": validation_seconds,
        "post_inference_validation_seconds": post_seconds,
        "wall_seconds_including_output_io": inference_wall,
        "command_internal_wall_before_run_write_seconds": time.perf_counter() - command_start,
        "cost_scope": "Inference wall starts immediately before load_model and ends after every prediction file is written. It includes model load, warmup and output I/O, but excludes validation and artifact hashing. Command internal wall includes those stages and adapter import, but excludes Python/module startup and this final run.json write."})


def predict_methods(features, times, scores, config):
    """Decode acoustic arrays without access to IDs, references or beat times."""
    from controlled_evaluate import predict_methods as baseline_predict, METHODS as BASE_METHODS
    from chordrec.complement_decode import path_intervals
    from chordrec.whole_decode import anchored_excursion_path
    predictions, paths, projection, costs = baseline_predict(features, times, scores, config, BASE_METHODS)
    predictions["projection_viterbi8"] = predictions.pop("projection_viterbi")
    paths["projection_viterbi8"] = paths.pop("projection_viterbi")
    costs["decoder_seconds"]["projection_viterbi8"] = costs["decoder_seconds"].pop("projection_viterbi")
    started = time.perf_counter()
    path, evidence = anchored_excursion_path(times, scores, projection, float(features["duration"]))
    paths["anchored_excursion"] = path
    predictions["anchored_excursion"] = path_intervals(times, path, float(features["duration"]))
    costs["decoder_seconds"]["anchored_excursion"] = time.perf_counter() - started
    return predictions, paths, projection, evidence, costs


def edge_check(original, edited, selected):
    from chordrec.strum_metrics import _events
    before, after = set(_events(original)), set(_events(edited))
    if not after <= before or len(before - after) != 2 * len(selected):
        raise AssertionError("Candidate violates exact transition deletion")
    return {"new_edges_subset_old": True, "original_edges": len(before), "edited_edges": len(after),
            "removed_edges": sorted(before - after), "selected_centres": len(selected),
            "removed_equals_twice_selected": True}


def match_trace(original, edited):
    """Trace reference identity separately from reassignment of its predicted edge."""
    def key(pair):
        return pair["reference_time"], pair["before"], pair["after"]
    old = {key(p): p for p in original["change_pairs"]}
    new = {key(p): p for p in edited["change_pairs"]}
    return {"previous_matches": [{**pair, "reference_still_matched": identity in new,
                "new_prediction_time": new[identity]["prediction_time"] if identity in new else None,
                "same_prediction_retained": identity in new and new[identity]["prediction_time"] == pair["prediction_time"]}
                for identity, pair in old.items()],
            "lost_reference_matches": [old[k] for k in sorted(old.keys() - new.keys())],
            "new_reference_matches": [new[k] for k in sorted(new.keys() - old.keys())]}


def effects(reference, predictions, paths, times, evidence, duration):
    """Attach reference outcomes only after prediction and observable construction."""
    import numpy as np
    from chordrec.complement_decode import path_intervals
    from chordrec.strum_metrics import _chord_reference, evaluate_intervals
    from episode_diagnostic import classify
    metrics = {method: evaluate_intervals(reference, predictions[method], duration,
                                          tolerance=0.1, stable_margin=0.1) for method in METHODS}
    old, new = metrics["joint_model"], metrics["anchored_excursion"]
    checks = edge_check(predictions["joint_model"], predictions["anchored_excursion"], evidence["selected_run_indices"])
    if new["stable_switches"] > old["stable_switches"] or new["change_matches"] > old["change_matches"]:
        raise AssertionError("Subset output violates a monotone count")
    annotated = []
    for row in evidence["aba_rows"]:
        edited = np.asarray(paths["joint_model"]).copy()
        edited[row["event_start"]:row["event_end_exclusive"]] = row["a_state"]
        isolated = evaluate_intervals(reference, path_intervals(times, edited, duration), duration,
                                      tolerance=0.1, stable_margin=0.1)
        category = classify({**row, "before": row["a"], "after": row["b"], "is_aba": True},
                            old, _chord_reference(reference, duration))
        delta = isolated["correct_seconds"] - old["correct_seconds"]
        annotated.append({**row, **category, "isolated_correct_seconds_delta": delta,
            "isolated_effect": "improves" if delta > 1e-9 else "harms" if delta < -1e-9 else "neutral",
            "isolated_stable_switches_delta": isolated["stable_switches"] - old["stable_switches"],
            "isolated_change_matches_delta": isolated["change_matches"] - old["change_matches"],
            "isolated_match_trace": match_trace(old, isolated)})
    selected_sum = sum(r["isolated_correct_seconds_delta"] for r in annotated if r["selected"])
    combined_delta = new["correct_seconds"] - old["correct_seconds"]
    if abs(selected_sum - combined_delta) > 1e-8:
        raise AssertionError("Disjoint selected edits have non-additive duration effects")
    checks.update(combined_correct_seconds_delta=combined_delta,
                  sum_selected_isolated_correct_seconds_delta=selected_sum,
                  combined_stable_switches_delta=new["stable_switches"] - old["stable_switches"],
                  combined_change_matches_delta=new["change_matches"] - old["change_matches"],
                  match_trace=match_trace(old, new),
                  method_match_traces={method: match_trace(old, metrics[method])
                                       for method in METHODS if method != "joint_model"})
    return metrics, annotated, checks


def aggregate_results(rows, records):
    from chordrec.complement_analysis import primary_criterion
    from chordrec.strum_study import pooled_metrics
    validate_pairs(records)
    expected = {(r["id"], method) for r in records for method in METHODS}
    if len(rows) != len(expected) or {(r["id"], r["method"]) for r in rows} != expected:
        raise ValueError("Missing or repeated method/recording rows")
    groups = defaultdict(list)
    for row in rows:
        for scope, value in (("overall", "all"), ("tempo", row["tempo"]),
                             ("genre", row["genre"]), ("piece", row["piece_id"])):
            groups[(scope, value, row["method"])].append(row)
    summary = [{"scope": scope, "group": value, "method": method,
                "piece_groups": len({r["piece_id"] for r in group}),
                "zero_support_files": sum(r["scoreable_seconds"] == 0 for r in group),
                **pooled_metrics(group)} for (scope, value, method), group in sorted(groups.items())]
    lookup = {(r["scope"], r["group"], r["method"]): r for r in summary}
    contrasts = []
    for row in summary:
        if row["method"] == "joint_model":
            continue
        base = lookup[row["scope"], row["group"], "joint_model"]
        criterion = primary_criterion(base, row)
        if not row["scoreable_seconds"]:
            criterion = {key: None if isinstance(value, bool) else value for key, value in criterion.items()}
        contrasts.append({"scope": row["scope"], "group": row["group"], "method": row["method"],
            "piece_groups": row["piece_groups"], "audio_files": row["audio_files"],
            "delta_correct_seconds": row["correct_seconds"] - base["correct_seconds"],
            "delta_duration_accuracy": (row["duration_accuracy"] - base["duration_accuracy"]
                                         if row["duration_accuracy"] is not None else None),
            "delta_stable_switches": row["stable_switches"] - base["stable_switches"],
            "delta_change_matches": row["change_matches"] - base["change_matches"],
            **criterion})
    return summary, contrasts


def evaluate(output=OUTPUT):
    command_start = time.perf_counter()
    import numpy as np
    import soundfile as sf
    from threadpoolctl import threadpool_limits
    from controlled_evaluate import cached_projection, validate_external
    from chordrec.run import save_csv, save_intervals
    manifest, _ = check(output)
    destination, external = output / "evaluation", output / "external"
    if destination.exists():
        raise FileExistsError(destination)
    expected = json.loads(EXPECTED.read_text())
    neural_run = json.loads((external / "run.json").read_text())
    if neural_run["device"] != "cuda" or neural_run["cpu_threads"] != 1:
        raise ValueError("External device or CPU thread count differs")
    for key in CONTEXT_KEYS:
        if neural_run[key] != expected[key]:
            raise ValueError(f"External provenance differs: {key}")
    if (neural_run["manifest_sha256"] != digest(output / "manifest.json")
            or neural_run["execution_freeze_sha256"] != digest(output / "execution_freeze.json")
            or neural_run["records"] != [r["id"] for r in manifest["records"]]
            or neural_run["artifact_manifest_sha256"] != digest(external / "artifacts.json")):
        raise ValueError("External inference used different inputs")
    inputs = {relative(p): digest(p) for p in (output / "manifest.json", output / "execution_freeze.json",
                                               external / "run.json", external / "artifacts.json")}
    external_hashes = json.loads((external / "artifacts.json").read_text())
    expected_artifacts = {relative(external / record["id"] / name)
                          for record in manifest["records"] for name in EXTERNAL_FILES}
    if set(external_hashes) != expected_artifacts:
        raise ValueError("External artifact coverage differs from all 128 recordings")
    inputs.update(external_hashes)
    for path, expected_hash in inputs.items():
        if digest(ROOT / path) != expected_hash:
            raise ValueError(f"External artifact changed: {path}")
    destination.mkdir(parents=True)
    rows, annotated, checks, costs = [], [], [], []
    with threadpool_limits(limits=1):
        for record in manifest["records"]:
            started = time.perf_counter()
            identifier, audio = record["id"], ROOT / record["audio"]
            info = sf.info(audio)
            if (info.frames, info.samplerate, info.channels, info.subtype) != (record["samples"], 44100, 1, "PCM_16"):
                raise ValueError("Source audio header differs")
            load_start = time.perf_counter()
            events, frames, metadata, adapter_prediction = validate_external(
                external / identifier, record, record["audio_sha256"], expected)
            if metadata["device"] != "cuda" or metadata["cpu_threads"] != 1:
                raise ValueError("Per-record device or CPU thread count differs")
            read_seconds = time.perf_counter() - load_start
            features, feature_costs, feature_hashes = cached_projection(audio, output / "features", manifest["config"])
            inputs.update(feature_hashes)
            if float(features["duration"]) != record["duration_seconds"]:
                raise ValueError("Feature duration differs")
            predictions, paths, projection, evidence, decoder_costs = predict_methods(
                features, events["times"], events["chord_scores"], manifest["config"])
            if predictions["joint_model"] != adapter_prediction:
                raise AssertionError("Joint prediction differs from the released adapter")
            folder = destination / "predictions" / identifier
            write_start = time.perf_counter()
            save(folder / "observables_before_reference.json", evidence)
            np.savez_compressed(folder / "evidence.npz", times=events["times"], neural=events["chord_scores"],
                                projection=projection, **{f"path_{key}": value for key, value in paths.items()})
            for method in METHODS:
                save_intervals(folder / f"{method}.csv", predictions[method])
            write_seconds = time.perf_counter() - write_start
            # Prediction is complete. Reference labels enter only the evaluator below.
            score_start = time.perf_counter()
            metrics, episodes, check_row = effects(record["reference_intervals"], predictions, paths,
                events["times"], evidence, record["duration_seconds"])
            identity = {k: record[k] for k in ("id", "piece_id", "tempo", "genre")}
            rows.extend({**identity, "method": method, **metric} for method, metric in metrics.items())
            annotated.extend({**identity, **episode} for episode in episodes)
            checks.append({**identity, **check_row, "neural_events": len(events["times"]),
                           "aba_candidates": len(evidence["aba_rows"]),
                           "scoreable_seconds": metrics["joint_model"]["scoreable_seconds"]})
            score_seconds = time.perf_counter() - score_start
            write_start = time.perf_counter()
            save_intervals(folder / "reference.csv", record["reference_intervals"])
            write_seconds += time.perf_counter() - write_start
            costs.append({**identity, "processing_index": record["processing_index"],
                "external_output_read_validation_seconds": read_seconds,
                "neural_stages": {k: metadata[k] for k in ("audio_loading_resampling_seconds", "enframe_seconds",
                    "network_including_spectrogram_seconds", "postprocessing_seconds", "audio_to_intervals_seconds")},
                **feature_costs, **decoder_costs, "scoring_seconds": score_seconds,
                "output_write_seconds": write_seconds, "per_record_evaluation_wall_seconds": time.perf_counter() - started})
            print(f"[{len(checks)}/128] {identifier}", flush=True)
    summary, contrasts = aggregate_results(rows, manifest["records"])
    for name, data in {"per_record": rows, "aba_effects": annotated, "checks": checks,
                       "costs": costs, "summary": summary, "paired_contrasts": contrasts}.items():
        save(destination / f"{name}.json", data)
        save_csv(destination / f"{name}.csv", [{k: v for k, v in row.items() if not isinstance(v, (list, dict))} for row in data])
    save(destination / "inputs.json", inputs)
    check(output)
    for path, expected_hash in inputs.items():
        if digest(ROOT / path) != expected_hash:
            raise ValueError(f"Evaluation input changed: {path}")
    artifacts = {relative(p): digest(p) for p in sorted(destination.rglob("*")) if p.is_file()}
    save(destination / "artifacts.json", artifacts)
    save(destination / "run.json", {
        "records": len(checks), "method_rows": len(rows), "piece_groups": 64,
        "zero_support_records": sum(r["scoreable_seconds"] == 0 for r in checks),
        "aba_candidates": len(annotated), "selected_centres": sum(r["selected"] for r in annotated),
        "execution_freeze_sha256": digest(output / "execution_freeze.json"),
        "manifest_sha256": digest(output / "manifest.json"),
        "artifact_manifest_sha256": digest(destination / "artifacts.json"),
        "evaluation_command_internal_wall_before_run_write_seconds": time.perf_counter() - command_start,
        "neural_run": neural_run,
        "projection_warmup_performed": False,
        "cost_scope": "Evaluation wall includes function-local imports, validation, shared feature extraction/cache I/O, all four decoders, scoring and output hashing/writing before run.json. It excludes process startup, top-level module imports and this final run.json write. Feature totals contain their component stages; neural wall contains model loading, warmup and per-file stages. Do not add nested timers. Cached shared decoder costs are not separate audio-to-output method timings.",
        "independence": "Descriptive development evidence: all 128 files remain grouped within 64 pieces; two tempi are dependent versions. No confidence intervals treating files, frames or candidates as independent.",
        "reference_scope": manifest["reference_scope"], "python": sys.version, "platform": platform.platform(),
        "versions": {name: __import__(name).__version__ for name in ("numpy", "scipy", "librosa", "soundfile", "mir_eval")}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "check", "infer", "evaluate"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    {"freeze": freeze, "check": check, "infer": infer, "evaluate": evaluate}[args.stage](args.output)


if __name__ == "__main__":
    main()
