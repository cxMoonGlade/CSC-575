"""Freeze, infer and evaluate one bounded prospective third-state comparison."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
from importlib import metadata as package_metadata
import json
from pathlib import Path
import platform
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
DATA = ROOT / "docs/datasets/whole_change_confirmation"
OUTPUT = ROOT / "results/whole_change/third_state_confirmation"
PROTOCOL = HERE / "third_state_confirmation_protocol.md"
BASELINE = ROOT / "results/strumming_comparison/baseline_selection.json"
EXPECTED = ROOT / "results/strumming_comparison/external/development/run.json"
INHERITED = ROOT / "results/complementary_evidence/freeze.json"
BASELINES = ("joint_model", "projection_viterbi8", "relative", "anchored_excursion")
NEW_METHODS = ("full_state_relabel", "third_state_veto")
METHODS = BASELINES + NEW_METHODS
COHORT_COUNTS = {"klangio_primary": 80, "klangio_constant_control": 2, "idmt_ibanez": 128}
PRIMARY_COHORTS = ("klangio_primary", "idmt_ibanez")
EXTERNAL_FILES = ("raw_outputs.npz", "frames.npz", "events.npz", "events.csv", "prediction.csv", "metadata.json")
CONTEXT_KEYS = ("source_sha256", "checkpoint_sha256", "adapter_sha256", "chord_labels",
                "sample_rate", "fps", "segment_seconds", "device", "cpu_threads")
IDENTITY_KEYS = ("id", "recording", "channel", "cohort", "dataset", "piece_id", "tempo", "group_id", "genre")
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


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def verify_hashes(hashes, base=ROOT):
    for name, expected in hashes.items():
        if digest(Path(base) / name) != expected:
            raise ValueError(f"Frozen file changed: {name}")


def package_versions():
    return {name: package_metadata.version(name) for name in ("numpy", "scipy", "librosa", "soundfile", "mir_eval", "threadpoolctl")}


def validate_records(records):
    """Retain both primary cohorts and the separate paired negative control."""
    if len(records) != 210 or Counter(r["cohort"] for r in records) != Counter(COHORT_COUNTS):
        raise ValueError("Expected 80 primary Klangio, 2 control and 128 Ibanez files")
    if len({r["id"] for r in records}) != 210 or len({r["audio"] for r in records}) != 210:
        raise ValueError("Repeated record or audio path")
    groups = defaultdict(list)
    for record in records:
        for key in ("id", "recording", "channel", "cohort", "dataset", "group_id", "audio", "annotation"):
            if not isinstance(record[key], str) or not record[key]:
                raise ValueError(f"Missing record identity: {key}")
        groups[record["cohort"], record["group_id"]].append(record)
    expected_groups = {"klangio_primary": 40, "klangio_constant_control": 1, "idmt_ibanez": 64}
    for cohort, count in expected_groups.items():
        selected = [rows for (name, _), rows in groups.items() if name == cohort]
        if len(selected) != count:
            raise ValueError("Incomplete source groups")
        for rows in selected:
            if len(rows) != 2:
                raise ValueError("A paired source group is incomplete")
            if cohort == "idmt_ibanez":
                if (sorted(r["tempo"] for r in rows) != ["fast", "slow"]
                        or len({r["piece_id"] for r in rows}) != 1
                        or any(r["dataset"] != "idmt" or r["channel"] != "ibanez" or r["piece_id"] != r["group_id"] for r in rows)):
                    raise ValueError("Incomplete or inconsistent IDMT tempo pair")
            elif (sorted(r["channel"] for r in rows) != ["line", "phone"]
                    or len({r["recording"] for r in rows}) != 1
                    or any(r["dataset"] != "klangio" or r["recording"] != r["group_id"] for r in rows)):
                raise ValueError("Incomplete or inconsistent Klangio channel pair")
    if {r["group_id"] for r in records if r["cohort"] == "klangio_primary"} & {r["group_id"] for r in records if r["cohort"] == "klangio_constant_control"}:
        raise ValueError("Negative control overlaps the primary cohort")


def assert_context(actual, expected):
    for key in CONTEXT_KEYS:
        # JSON and live adapter context differ only in tuple/list container type.
        if json.dumps(actual[key], sort_keys=True) != json.dumps(expected[key], sort_keys=True):
            raise ValueError(f"External context changed: {key}")


def manifest_from_receipt(receipt, config, external_context):
    """Copy verified source metadata; keep reference intervals out of inference records."""
    if receipt["schema"] != "third_state_acquisition_receipt_v1" or receipt["status"] != "complete":
        raise ValueError("A complete acquisition receipt is required")
    records = []
    for index, source in enumerate(receipt["records"]):
        row = {key: value for key, value in source.items() if key != "reference_intervals"}
        header = row["header"]
        if (row["sample_rate"] != header["sample_rate"] or row["duration_seconds"] != header["duration_seconds"]
                or header["frames"] <= 0 or row["sample_rate"] <= 0 or header["channels"] <= 0
                or row["duration_seconds"] != header["frames"] / header["sample_rate"]
                or len(row["audio_sha256"]) != 64):
            raise ValueError("Receipt audio header is incomplete or inconsistent")
        row.update(processing_index=index, samples=header["frames"],
                   genre=(row.get("genre") or row["piece_id"].rsplit("_", 1)[0]) if row["dataset"] == "idmt" else None)
        records.append(row)
    validate_records(records)
    return {"scope": "Bounded prospective comparison; historical development failures remain separate",
            "records": records, "methods": METHODS, "research_method": NEW_METHODS[0],
            "explanatory_control": NEW_METHODS[1], "primary_cohorts": PRIMARY_COHORTS,
            "negative_control_cohort": "klangio_constant_control", "config": config,
            "external_context": external_context, "threshold": 0.3, "device": "cuda", "cpu_threads": 1,
            "tolerance_seconds": 0.1, "stable_margin_seconds": 0.1, "correct_duration_tolerance": 1e-9,
            "reference_policy": "Unchanged source loaders; unsupported labels and unannotated spans retain their existing exclusion policy",
            "prediction_inputs": "Audio-derived features, event times and scores only",
            "independence": "40 paired-channel primary performances; one paired-channel negative control; 64 pieces with dependent tempi. Cohorts are never pooled for a primary endpoint."}


def source_files(selection_freeze):
    files = set((ROOT / "chordrec").glob("*.py"))
    files.update(ROOT / name for name in selection_freeze["sources"])
    files.update([Path(__file__), PROTOCOL, BASELINE, EXPECTED, INHERITED,
                  HERE / "third_state_acquire.py", HERE / "third_state_confirmation_selection.py",
                  HERE / "anchored_study.py", HERE / "controlled_evaluate.py", HERE / "episode_diagnostic.py",
                  HERE / "third_state_exposed_r2.py", HERE / "third_state_timing.py",
                  ROOT / "docs/research/complementary_evidence_2026-12-04/time_methods.py"])
    files.update((ROOT / "tests").glob("test_*third_state*.py"))
    files.update(ROOT / "tests" / name for name in ("test_whole_decode.py", "test_whole_relabel.py", "test_anchored_study.py", "test_controlled_evaluate.py"))
    return sorted(files)


def freeze(output=OUTPUT, receipt_path=DATA / "acquisition_receipt.json"):
    """Explicit execution freeze; this function never acquires or predicts audio."""
    from third_state_acquire import validate_receipt
    if output.exists():
        raise FileExistsError("Use a new directory for an explicitly authorized execution freeze")
    receipt = validate_receipt(DATA / "selection.json", DATA / "selection_freeze.json", receipt_path)
    selection_freeze = json.loads((DATA / "selection_freeze.json").read_text())
    inherited = json.loads(INHERITED.read_text())
    verify_hashes(inherited["external_sources"], inherited["external_root"])
    if digest(inherited["checkpoint"]) != inherited["checkpoint_sha256"]:
        raise ValueError("Released checkpoint changed")
    expected = json.loads(EXPECTED.read_text())
    context = {key: expected[key] for key in CONTEXT_KEYS}
    if (context["device"] != "cuda" or context["cpu_threads"] != 1
            or context["source_sha256"] != inherited["external_sources"]
            or context["checkpoint_sha256"] != inherited["checkpoint_sha256"]
            or context["adapter_sha256"] != digest(ROOT / "chordrec/strum_external.py")):
        raise ValueError("Inherited external configuration changed")
    manifest = manifest_from_receipt(receipt, json.loads(BASELINE.read_text())["config"], context)
    manifest.update(selection_path=relative(DATA / "selection.json"), selection_sha256=digest(DATA / "selection.json"),
                    selection_freeze_path=relative(DATA / "selection_freeze.json"), selection_freeze_sha256=digest(DATA / "selection_freeze.json"),
                    acquisition_receipt_path=relative(receipt_path), acquisition_receipt_sha256=digest(receipt_path),
                    acquisition_process_time_path=receipt["process_time_path"],
                    acquisition_costs=receipt["costs"], archive_validation=receipt["archive_validation"],
                    protocol_sha256=digest(PROTOCOL))
    files = source_files(selection_freeze)
    sources = {relative(path): digest(path) for path in files}
    inputs = {relative(path): digest(path) for path in (DATA / "selection.json", DATA / "selection_freeze.json", receipt_path)}
    inputs.update(selection_freeze["input_sha256"])
    inputs.update(receipt["input_sha256"])
    inputs.update(receipt["outputs"])
    inputs[receipt["attempt_log"]] = receipt["attempt_log_sha256"]
    inputs[receipt["process_time_path"]] = digest(ROOT / receipt["process_time_path"])
    for row in manifest["records"]:
        inputs[row["audio"]] = row["audio_sha256"]
        inputs[row["annotation"]] = row["annotation_sha256"]
    verify_hashes(inputs)
    save(output / "manifest.json", manifest)
    save(output / "execution_freeze.json", {"sources": sources, "inputs": inputs,
        "manifest_sha256": digest(output / "manifest.json"), "protocol_sha256": digest(PROTOCOL),
        "external_root": inherited["external_root"], "external_sources": inherited["external_sources"],
        "checkpoint": inherited["checkpoint"], "checkpoint_sha256": inherited["checkpoint_sha256"],
        "python": sys.version, "platform": platform.platform(), "evaluation_package_versions": package_versions(),
        "prediction_inputs": "References and source identities are excluded from the decoder arguments"})
    for path in files:
        target = output / "source_snapshot" / relative(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    for name in inherited["external_sources"]:
        target = output / "external_source_snapshot" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(Path(inherited["external_root"]) / name, target)
    check(output)
    print("Frozen all 210 audio instances and six fixed methods; no inference was run", flush=True)


def check(output=OUTPUT):
    """Read-only verification, also required before and after complete timing."""
    output = Path(output).resolve()
    frozen = json.loads((output / "execution_freeze.json").read_text())
    if digest(output / "manifest.json") != frozen["manifest_sha256"] or digest(PROTOCOL) != frozen["protocol_sha256"]:
        raise ValueError("Execution manifest or protocol changed")
    verify_hashes(frozen["sources"])
    verify_hashes(frozen["sources"], output / "source_snapshot")
    verify_hashes(frozen["inputs"])
    verify_hashes(frozen["external_sources"], frozen["external_root"])
    verify_hashes(frozen["external_sources"], output / "external_source_snapshot")
    if digest(frozen["checkpoint"]) != frozen["checkpoint_sha256"]:
        raise ValueError("Released checkpoint changed")
    manifest = json.loads((output / "manifest.json").read_text())
    validate_records(manifest["records"])
    for row in manifest["records"]:
        if any(frozen["inputs"].get(row[key]) != row[f"{key}_sha256"] for key in ("audio", "annotation")):
            raise ValueError("Execution freeze omits a selected audio or annotation hash")
    required = (Path(__file__), HERE / "third_state_timing.py",
                ROOT / "docs/research/complementary_evidence_2026-12-04/time_methods.py", BASELINE, EXPECTED)
    if not {relative(path) for path in required} <= frozen["sources"].keys():
        raise ValueError("Execution freeze omits an actual prediction/timing configuration source")
    if (manifest["threshold"] != .3 or manifest["device"] != "cuda" or manifest["cpu_threads"] != 1
            or manifest["methods"] != list(METHODS) or manifest["primary_cohorts"] != list(PRIMARY_COHORTS)
            or manifest["config"] != json.loads(BASELINE.read_text())["config"]):
        raise ValueError("Frozen methods or configuration changed")
    expected = json.loads(EXPECTED.read_text())
    assert_context(manifest["external_context"], expected)
    return manifest, frozen


def infer(output=OUTPUT):
    started = time.perf_counter()
    expected_python = ROOT.parent / ".venv-strumming/bin/python"
    if Path(sys.prefix).resolve() != expected_python.parent.parent.resolve():
        raise RuntimeError(f"Run infer with {expected_python}")
    tick = time.perf_counter()
    manifest, frozen = check(output)
    validation_seconds = time.perf_counter() - tick
    audio_inputs = [(r["id"], ROOT / r["audio"]) for r in manifest["records"]]
    external = output / "external"
    if external.exists():
        raise FileExistsError(external)
    from chordrec.strum_external import load_model, warmup, predict_audio
    wall = time.perf_counter()
    model, context = load_model(frozen["external_root"], frozen["checkpoint"], manifest["device"], manifest["cpu_threads"])
    assert_context(context, manifest["external_context"])
    context["warmup_seconds"] = warmup(model, context)
    for index, (identifier, audio) in enumerate(audio_inputs):
        predict_audio(model, context, audio, external / identifier, threshold=manifest["threshold"])
        print(f"[{index + 1}/210] {identifier}", flush=True)
    inference_seconds = time.perf_counter() - wall
    artifacts = {relative(path): digest(path) for path in sorted(external.rglob("*")) if path.is_file()}
    tick = time.perf_counter()
    check(output)
    post_seconds = time.perf_counter() - tick
    save(external / "artifacts.json", artifacts)
    save(external / "run.json", {**context, "records": [identifier for identifier, _ in audio_inputs],
        "execution_freeze_sha256": digest(output / "execution_freeze.json"), "manifest_sha256": digest(output / "manifest.json"),
        "artifact_manifest_sha256": digest(external / "artifacts.json"),
        "pre_inference_validation_seconds": validation_seconds, "post_inference_validation_seconds": post_seconds,
        "wall_seconds_including_output_io": inference_seconds,
        "command_internal_wall_before_run_write_seconds": time.perf_counter() - started,
        "cost_scope": "Inference wall includes loading, warmup and all raw/per-frame/event/interval output writes. Command wall also includes validation, imports and hashing; Python startup and final run.json writing are excluded."})


def predict_methods(features, times, scores, config):
    """Six fixed decoders receive acoustic arrays and configuration only."""
    from anchored_study import predict_methods as baseline_predict, edge_check
    from third_state_exposed_r2 import predict_methods as new_predict, check_observables, structural_checks
    predictions, paths, projection, original, costs = baseline_predict(features, times, scores, config)
    extra_predictions, extra_paths, evidence, decoder_costs = new_predict(times, scores, projection, float(features["duration"]))
    predictions.update(extra_predictions)
    paths.update(extra_paths)
    costs["decoder_seconds"].update(decoder_costs)
    validation_start = time.perf_counter()
    for value in evidence.values():
        check_observables(value, original)
    checks = structural_checks(times, paths["joint_model"], extra_paths, evidence, float(features["duration"]))
    checks["anchored_excursion"] = edge_check(predictions["joint_model"], predictions["anchored_excursion"], original["selected_run_indices"])
    costs["structural_validation_seconds"] = time.perf_counter() - validation_start
    return predictions, paths, projection, {"anchored_excursion": original, **evidence}, costs, checks


def prediction_then_scoring(records, predict_one, score_one, predictions_complete):
    """A failed prediction pass cannot enter any reference-scoring callback."""
    costs = [predict_one(record) for record in records]
    predictions_complete(costs)
    for record, cost in zip(records, costs):
        score_one(record, cost)
    return costs


def load_reference(record):
    if record["dataset"] == "klangio":
        from chordrec.strum_data import read_strums, reference_intervals
        return reference_intervals(read_strums(ROOT / record["annotation"]), duration=record["duration_seconds"], max_gap=2.0)
    if record["dataset"] == "idmt":
        from chordrec.idmt import load_chords
        return load_chords(ROOT / record["annotation"])[0]
    raise ValueError("Unknown frozen annotation loader")


def score_record(record, reference, predictions, paths, times, evidence):
    """Attach outcomes to completed outputs; never revise an acoustic decision."""
    from chordrec.strum_metrics import _chord_reference, evaluate_intervals
    from third_state_exposed_r2 import compare_metrics, isolated_actions
    from episode_diagnostic import classify
    duration = record["duration_seconds"]
    metrics = {method: evaluate_intervals(reference, predictions[method], duration, tolerance=.1, stable_margin=.1) for method in METHODS}
    original = metrics["joint_model"]
    identity = {key: record[key] for key in IDENTITY_KEYS}
    rows = [{**identity, "method": method, **metric, "original": original, **compare_metrics(original, metric)} for method, metric in metrics.items()]
    for key in original:
        if key.startswith("boundary_") or key.startswith("stable_"):
            if metrics[NEW_METHODS[0]][key] != metrics[NEW_METHODS[1]][key]:
                raise AssertionError("Fixed actions differ in timing-only outcomes")
    for method in NEW_METHODS:
        if metrics[method]["stable_switches"] > original["stable_switches"] or metrics[method]["boundary_matches"] > original["boundary_matches"]:
            raise AssertionError("A time subset increased a timing-only count")
    isolated = isolated_actions(times, paths["joint_model"], evidence, reference, duration, original)
    for method in NEW_METHODS:
        if abs(sum(r["correct_seconds_delta"] for r in isolated if r["method"] == method)
               - (metrics[method]["correct_seconds"] - original["correct_seconds"])) > 1e-8:
            raise AssertionError("Disjoint isolated duration effects do not add to the combined result")
    supported = _chord_reference(reference, duration)
    diagnostics = []
    for row, veto in zip(evidence[NEW_METHODS[0]]["aba_rows"], evidence[NEW_METHODS[1]]["aba_rows"]):
        overlap = [{"start": max(a, row["start"]), "end": min(b, row["end"]), "label": label}
                   for a, b, label in supported if min(b, row["end"]) > max(a, row["start"])]
        diagnostics.append({**row, **classify({**row, "before": row["a"], "after": row["b"], "is_aba": True}, original, supported),
            "c": row["middle_projection_top1_label"], "c_is_third": row["middle_projection_top1_state"] not in (row["a_state"], row["b_state"]),
            "reference_overlap": overlap, "scoreable_overlap_seconds": sum(r["end"] - r["start"] for r in overlap),
            "full_state_operation": row["operation"], "veto_operation": veto["operation"]})
    contrast = {**identity, **compare_metrics(metrics["third_state_veto"], metrics["full_state_relabel"])}
    return rows, [{**identity, **row} for row in isolated], [{**identity, **row} for row in diagnostics], contrast, metrics


def aggregate_results(rows, records):
    from chordrec.complement_analysis import aggregate, primary_criterion
    validate_records(records)
    expected = {(r["id"], method) for r in records for method in METHODS}
    if len(rows) != len(expected) or {(r["id"], r["method"]) for r in rows} != expected:
        raise ValueError("Missing or repeated method rows")
    identities = {row["id"]: row for row in records}
    if any(any(row[key] != identities[row["id"]][key] for key in IDENTITY_KEYS) for row in rows):
        raise ValueError("A result changed its source or cohort identity")
    groups = defaultdict(list)
    for row in rows:
        keys = [("cohort", row["cohort"]), ("source_group", row["group_id"])]
        if row["cohort"] == "idmt_ibanez":
            keys += [("tempo", row["tempo"]), ("genre", row["genre"])]
        else:
            keys.append(("channel", row["channel"]))
        for scope, group in keys:
            groups[row["cohort"], scope, group, row["method"]].append(row)
    summary = []
    for (cohort, scope, group, method), members in sorted(groups.items()):
        totals, baseline = aggregate(members), aggregate([r["original"] for r in members])
        labelled_lost = sum(len(r["labelled_trace"]["lost"]) for r in members)
        timing_lost = sum(len(r["timing_trace"]["lost"]) for r in members)
        criterion = primary_criterion(baseline, totals)
        strong = criterion["passes_joint_criterion"] and not labelled_lost and not timing_lost
        if not totals["scoreable_seconds"]:
            criterion = {key: None if isinstance(value, bool) else value for key, value in criterion.items()}
            strong = None
        summary.append({"cohort": cohort, "scope": scope, "group": group, "method": method,
            "primary_cohort": cohort in PRIMARY_COHORTS, "source_groups": len({r["group_id"] for r in members}),
            "zero_support_files": sum(r["scoreable_seconds"] == 0 for r in members), **totals, "original": baseline,
            "correct_seconds_delta": totals["correct_seconds"] - baseline["correct_seconds"],
            "stable_switches_delta": totals["stable_switches"] - baseline["stable_switches"],
            "labelled_matches_delta": totals["change_matches"] - baseline["change_matches"],
            "timing_matches_delta": totals["boundary_matches"] - baseline["boundary_matches"],
            "lost_labelled_identities": labelled_lost, "lost_timing_identities": timing_lost,
            "new_labelled_identities": sum(len(r["labelled_trace"]["new"]) for r in members),
            "new_timing_identities": sum(len(r["timing_trace"]["new"]) for r in members),
            "reassigned_labelled_identities": sum(len(r["labelled_trace"]["reassigned"]) for r in members),
            "reassigned_timing_identities": sum(len(r["timing_trace"]["reassigned"]) for r in members),
            "every_file_duration_preserved": all(r["duration_preserved"] for r in members),
            "every_file_labelled_identities_preserved": labelled_lost == 0,
            "every_file_timing_identities_preserved": timing_lost == 0,
            **criterion, "strong_joint_criterion": strong})
    primary = {cohort: next(row for row in summary if row["scope"] == "cohort" and row["cohort"] == cohort and row["method"] == "full_state_relabel") for cohort in PRIMARY_COHORTS}
    return summary, primary


def mechanism_results(diagnostics, isolated, records):
    """Retain zero branches and distinguish exposure from demonstrated benefit."""
    cohort_rows, branch_rows = [], []
    for cohort in COHORT_COUNTS:
        all_aba = [r for r in diagnostics if r["cohort"] == cohort]
        eligible = [r for r in all_aba if r["eligible"]]
        third = [r for r in eligible if r["c_is_third"]]
        cohort_rows.append({"cohort": cohort, "audio_files": sum(r["cohort"] == cohort for r in records),
            "all_original_aba": len(all_aba), "eligible_centres": len(eligible),
            "a_class_centres": len(eligible) - len(third), "third_class_centres": len(third),
            "reference_defined_false_aba": sum(r["excursion_category"] == "false_excursion" for r in all_aba),
            "has_eligible_edit_on_scoreable_material": any(r["scoreable_overlap_seconds"] > 0 for r in eligible),
            "third_identity_action_tested_on_scoreable_material": any(r["scoreable_overlap_seconds"] > 0 for r in third),
            "interpretation": "No eligible edit, no relevant reference-defined false excursion, or no scoreable third-class branch leaves the corresponding mechanism untested; counts alone are not reliability evidence."})
        for method in NEW_METHODS:
            for is_third in (False, True):
                selected = [r for r in isolated if r["cohort"] == cohort and r["method"] == method and r["c_is_third"] == is_third]
                branch_rows.append({"cohort": cohort, "method": method, "c_is_third": is_third,
                    "episodes": len(selected), "source_groups": len({r["group_id"] for r in selected}),
                    "scoreable_overlap_seconds": sum(r["scoreable_overlap_seconds"] for r in selected),
                    "improves": sum(r["correct_seconds_delta"] > 1e-9 for r in selected),
                    "harms": sum(r["correct_seconds_delta"] < -1e-9 for r in selected),
                    "neutral": sum(abs(r["correct_seconds_delta"]) <= 1e-9 for r in selected),
                    "isolated_correct_seconds_delta_sum": sum(r["correct_seconds_delta"] for r in selected),
                    "isolated_lost_labelled_identities": sum(len(r["labelled_trace"]["lost"]) for r in selected),
                    "isolated_new_labelled_identities": sum(len(r["labelled_trace"]["new"]) for r in selected),
                    "isolated_lost_timing_identities": sum(len(r["timing_trace"]["lost"]) for r in selected),
                    "isolated_new_timing_identities": sum(len(r["timing_trace"]["new"]) for r in selected)})
    return {"cohorts": cohort_rows, "isolated_branches": branch_rows}


def evaluate(output=OUTPUT):
    started = time.perf_counter()
    import numpy as np
    import soundfile as sf
    from threadpoolctl import threadpool_limits
    from controlled_evaluate import cached_projection, validate_external
    from chordrec.run import read_intervals, save_csv, save_intervals
    manifest, frozen = check(output)
    destination, external = output / "evaluation", output / "external"
    if destination.exists():
        raise FileExistsError(destination)
    neural_run = json.loads((external / "run.json").read_text())
    assert_context(neural_run, manifest["external_context"])
    if (neural_run["execution_freeze_sha256"] != digest(output / "execution_freeze.json")
            or neural_run["manifest_sha256"] != digest(output / "manifest.json")
            or neural_run["artifact_manifest_sha256"] != digest(external / "artifacts.json")
            or neural_run["records"] != [r["id"] for r in manifest["records"]]):
        raise ValueError("External inference provenance differs")
    inputs = {relative(path): digest(path) for path in (output / "manifest.json", output / "execution_freeze.json", external / "run.json", external / "artifacts.json")}
    external_hashes = json.loads((external / "artifacts.json").read_text())
    if set(external_hashes) != {relative(external / row["id"] / name) for row in manifest["records"] for name in EXTERNAL_FILES}:
        raise ValueError("Raw external output coverage is incomplete")
    verify_hashes(external_hashes)
    inputs.update(external_hashes)
    destination.mkdir(parents=True)
    rows, isolated, diagnostics, contrasts, structures = [], [], [], [], []
    phase = {}

    def predict_one(record):
        tick = time.perf_counter()
        identity = {key: record[key] for key in IDENTITY_KEYS}
        audio = ROOT / record["audio"]
        info, header = sf.info(audio), record["header"]
        if (info.frames, info.samplerate, info.channels, info.format, info.subtype) != (header["frames"], header["sample_rate"], header["channels"], header["format"], header["subtype"]):
            raise ValueError("Frozen audio header differs")
        load_start = time.perf_counter()
        events, frames, metadata, adapter_prediction = validate_external(external / record["id"], record, record["audio_sha256"], manifest["external_context"])
        assert_context(metadata, manifest["external_context"])
        read_seconds = time.perf_counter() - load_start
        features, feature_costs, hashes = cached_projection(audio, output / "features", manifest["config"])
        inputs.update(hashes)
        if float(features["duration"]) != record["duration_seconds"]:
            raise ValueError("Projection duration changed")
        predictions, paths, projection, evidence, decode_costs, structure = predict_methods(features, events["times"], events["chord_scores"], manifest["config"])
        if predictions["joint_model"] != adapter_prediction:
            raise AssertionError("Joint baseline differs from the released adapter")
        write_start = time.perf_counter()
        folder = destination / "predictions" / record["id"]
        save(folder / "observables_before_reference.json", evidence)
        save(folder / "structural_checks.json", structure)
        np.savez_compressed(folder / "evidence.npz", times=events["times"], neural=events["chord_scores"], projection=projection,
                            **{f"path_{method}": path for method, path in paths.items()})
        for method, prediction in predictions.items():
            save_intervals(folder / f"{method}.csv", prediction)
        structures.append({**identity, "neural_events": len(events["times"]), **structure})
        return {**identity, "processing_index": record["processing_index"],
                "external_output_read_validation_seconds": read_seconds,
                "neural_stages": {key: metadata[key] for key in ("audio_loading_resampling_seconds", "enframe_seconds", "network_including_spectrogram_seconds", "postprocessing_seconds", "audio_to_intervals_seconds")},
                **feature_costs, **decode_costs, "prediction_write_seconds": time.perf_counter() - write_start,
                "prediction_pass_wall_seconds": time.perf_counter() - tick}

    def predictions_complete(costs):
        phase["prediction_pass_seconds_including_prevalidation"] = time.perf_counter() - started
        save(destination / "prediction_pass_complete.json", {"records": len(costs), "methods": METHODS,
             "elapsed_seconds_including_prevalidation": phase["prediction_pass_seconds_including_prevalidation"],
             "scope": "All 210 six-method outputs and observable/structural records precede any reference scoring."})
        receipt = json.loads((ROOT / manifest["acquisition_receipt_path"]).read_text())
        phase["received_references"] = {r["id"]: [tuple(x) for x in r["reference_intervals"]] for r in receipt["records"]}

    def score_one(record, cost):
        tick = time.perf_counter()
        folder = destination / "predictions" / record["id"]
        reference = load_reference(record)
        if reference != phase["received_references"][record["id"]]:
            raise ValueError("Unchanged reference loader differs from the acquisition receipt")
        predictions = {method: read_intervals(folder / f"{method}.csv") for method in METHODS}
        evidence = json.loads((folder / "observables_before_reference.json").read_text())
        with np.load(folder / "evidence.npz", allow_pickle=False) as arrays:
            times = arrays["times"].copy()
            paths = {method: arrays[f"path_{method}"].copy() for method in METHODS}
        local_rows, local_isolated, local_diagnostics, contrast, metrics = score_record(record, reference, predictions, paths, times, evidence)
        rows.extend(local_rows)
        isolated.extend(local_isolated)
        diagnostics.extend(local_diagnostics)
        contrasts.append(contrast)
        cost["scoring_seconds"] = time.perf_counter() - tick
        tick = time.perf_counter()
        save_intervals(folder / "reference.csv", reference)
        save(folder / "metrics.json", metrics)
        save(folder / "isolated_actions.json", local_isolated)
        save(folder / "aba_diagnostics.json", local_diagnostics)
        cost["scoring_output_write_seconds"] = time.perf_counter() - tick

    with threadpool_limits(limits=1):
        costs = prediction_then_scoring(manifest["records"], predict_one, score_one, predictions_complete)
    summary, primary = aggregate_results(rows, manifest["records"])
    documents = {"per_record": rows, "isolated_actions": isolated, "aba_diagnostics": diagnostics,
                 "identity_action_contrast": contrasts, "structural_checks": structures, "summary": summary, "costs": costs}
    for name, document in documents.items():
        save(destination / f"{name}.json", document)
        if document:
            save_csv(destination / f"{name}.csv", [{key: value for key, value in row.items() if not isinstance(value, (list, dict))} for row in document])
    save(destination / "primary_cohort_outcomes.json", {"cohorts": primary,
         "interpretation": "Separate prospective endpoints; the negative control is not pooled. Historical failures remain and no automatic goal-completion or method-selection decision follows."})
    save(destination / "mechanism_summary.json", mechanism_results(diagnostics, isolated, manifest["records"]))
    save(destination / "inputs.json", inputs)
    check(output)
    verify_hashes(inputs)
    artifacts = {relative(path): digest(path) for path in sorted(destination.rglob("*")) if path.is_file()}
    save(destination / "artifacts.json", artifacts)
    save(destination / "run.json", {"records": len(costs), "method_rows": len(rows),
        "cohort_records": dict(Counter(r["cohort"] for r in manifest["records"])),
        "eligible_centres": sum(r["eligible"] for r in diagnostics), "all_original_aba": len(diagnostics),
        "isolated_action_rows": len(isolated), "zero_support_records": sum(r["method"] == "joint_model" and r["scoreable_seconds"] == 0 for r in rows),
        "zero_neural_event_records": sum(r["neural_events"] == 0 for r in structures),
        "decoder_seconds": {method: sum(row["decoder_seconds"][method] for row in costs) for method in METHODS},
        "execution_freeze_sha256": digest(output / "execution_freeze.json"), "manifest_sha256": digest(output / "manifest.json"),
        "artifact_manifest_sha256": digest(destination / "artifacts.json"), "neural_run": neural_run,
        "acquisition_costs": manifest["acquisition_costs"], "acquisition_process_time_path": manifest["acquisition_process_time_path"],
        "prediction_pass_seconds_including_prevalidation": phase["prediction_pass_seconds_including_prevalidation"],
        "evaluation_command_internal_wall_before_run_write_seconds": time.perf_counter() - started,
        "projection_warmup_performed": False,
        "cost_scope": "Shared-feature six-method experiment. Timers include feature extraction, caches, decoders, validation, scoring and I/O; nested components are not additional wall time. Separate third_state_timing.py recomputes complete joint/relabel pipelines. Startup and final run.json writing are outside this command timer.",
        "interpretation": "All cohorts, methods, zero-support cases and empty candidate sets are retained; no control is selected or fresh set revised from these scores.",
        "python": sys.version, "platform": platform.platform(), "evaluation_package_versions": package_versions()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "check", "infer", "evaluate"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--receipt", type=Path, default=DATA / "acquisition_receipt.json")
    args = parser.parse_args()
    output = args.output.resolve()
    if args.stage == "freeze":
        freeze(output, args.receipt.resolve())
    else:
        {"check": check, "infer": infer, "evaluate": evaluate}[args.stage](output)


if __name__ == "__main__":
    main()
