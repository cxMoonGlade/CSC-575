"""Independently verify controlled artifacts and recompute interval counts."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import struct
import wave

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/whole_change/controlled"
EVAL = OUT / "evaluation"
PROTOCOL = Path(__file__).with_name("controlled_protocol.json")
METHODS = ("joint_model", "projection_viterbi", "relative")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def close(actual, expected):
    assert actual is None and expected is None or abs(actual - expected) < 1e-8, (actual, expected)


def intervals(path):
    with Path(path).open() as stream:
        return [(float(r["start"]), float(r["end"]), r["label"]) for r in csv.DictReader(stream)]


def recompute(clip, prediction):
    """Integrate matching labels directly; each ordered true edge occurs once."""
    ref = [(a, b, label) for a, b, label in clip["reference_intervals"] if label != "N"]
    assert prediction[0][0] == 0 and prediction[-1][1] == clip["duration_seconds"]
    assert all(a < b for a, b, _ in prediction)
    assert all(abs(a[1] - b[0]) < 1e-9 for a, b in zip(prediction, prediction[1:]))
    correct = sum(max(0, min(b, d) - max(a, c)) for a, b, label in ref
                  for c, d, predicted in prediction if label == predicted)
    seconds = sum(b - a for a, b, _ in ref)
    edges = [(left[1], left[2], right[2]) for left, right in zip(prediction, prediction[1:])
             if left[2] != right[2]]
    start, end = clip["chord_span_seconds"]
    edges = [e for e in edges if start + 1e-9 < e[0] < end - 1e-9]
    stable = sum(any(a + .1 + 1e-9 < time < b - .1 - 1e-9 for a, b, _ in ref)
                 for time, _, _ in edges)
    true = clip["true_changes"]
    assert len({(a, b) for _, a, b in true}) == len(true)
    hits = sum(any(a == c and b == d and abs(time - t) <= .1 + 1e-12
                   for t, c, d in edges) for time, a, b in true)
    return {"scoreable_seconds": seconds, "correct_seconds": correct,
            "duration_accuracy": correct / seconds, "stable_switches": stable,
            "change_matches": hits, "change_reference_count": len(true),
            "change_predicted_count": len(edges), "change_unmatched_predictions": len(edges) - hits,
            "both_true_edges_retained": hits == 2 if clip["pattern"] == "ABA" else None}


def unmatched_types(clip, prediction):
    result = Counter(initial_N_to_chord=0, other_N_change=0, chord_to_chord=0)
    for left, right in zip(prediction, prediction[1:]):
        time, a, b = left[1], left[2], right[2]
        if a == b or not clip["chord_span_seconds"][0] + 1e-9 < time < clip["chord_span_seconds"][1] - 1e-9:
            continue
        if any(a == ra and b == rb and abs(time - rt) <= .1 + 1e-12 for rt, ra, rb in clip["true_changes"]):
            continue
        kind = ("initial_N_to_chord" if prediction[0][2] == "N" and time == prediction[0][1] else
                "other_N_change" if a == "N" or b == "N" else "chord_to_chord")
        result[kind] += 1
    return result


def main():
    if not (EVAL / "artifacts.json").exists() or not (EVAL / "run.json").exists():
        raise RuntimeError("Evaluation has not completed")
    protocol, rendered = read(PROTOCOL), read(OUT / "render_manifest.json")
    frozen, neural, run = read(OUT / "execution_freeze.json"), read(OUT / "external/run.json"), read(EVAL / "run.json")
    expected_hashes = {}

    def add(path, value):
        path = Path(path)
        path = path if path.is_absolute() else ROOT / path
        if path in expected_hashes:
            assert expected_hashes[path] == value
        expected_hashes[path] = value

    for mapping in (protocol["input_sha256"], frozen["sources"], rendered["artifact_hashes"],
                    read(EVAL / "inputs.json"), read(EVAL / "artifacts.json")):
        for path, value in mapping.items():
            add(path, value)
    inherited = protocol["inherited_method_freeze"]
    for path, value in inherited["sources"].items():
        add(path, value)
    for path, value in inherited["external_sources"].items():
        add(Path(inherited["external_root"]) / path, value)
    add(inherited["checkpoint"], inherited["checkpoint_sha256"])
    for path, value in frozen["sources"].items():
        add(OUT / "source_snapshot" / path, value)
    add(PROTOCOL, frozen["protocol_sha256"])
    add(PROTOCOL, rendered["protocol_sha256"])
    add(PROTOCOL, neural["protocol_sha256"])
    add(PROTOCOL, run["protocol_sha256"])
    add(OUT / "render_manifest.json", neural["render_manifest_sha256"])
    add(OUT / "render_manifest.json", run["render_manifest_sha256"])
    add(OUT / "execution_freeze.json", neural["execution_freeze_sha256"])
    add(OUT / "execution_freeze.json", run["execution_freeze_sha256"])
    add(rendered["verification"]["path"], rendered["verification"]["sha256"])
    original = {}
    for source in protocol["source_records"]:
        add(source["audio"], source["audio_sha256"])
        add(source["annotation"], source["annotation_sha256"])
        with wave.open(str(ROOT / source["audio"]), "rb") as stream:
            assert (stream.getnchannels(), stream.getsampwidth(), stream.getframerate(), stream.getnframes()) == (1, 2, 44100, 110250)
            original[source["source_id"]] = np.frombuffer(stream.readframes(110250), dtype="<i2")
    for path, expected in expected_hashes.items():
        assert digest(path) == expected, path
    clips = {r["id"]: r for r in protocol["clips"]}
    render_by_id = {r["id"]: r for r in rendered["clips"]}
    assert len(clips) == len(render_by_id) == len(rendered["clips"]) == 704
    assert set(clips) == set(render_by_id)
    assert neural["audio"] == [str(ROOT / c["planned_audio"]) for c in protocol["clips"]]
    assert neural["validated_audio_count"] == 704
    wave_hashes, outer_hashes = set(), defaultdict(list)
    for clip in protocol["clips"]:
        data = (ROOT / clip["planned_audio"]).read_bytes()
        assert data[:4] == b"RIFF" and len(data) == struct.unpack_from("<I", data, 4)[0] + 8
        chunks, cursor = {}, 12
        while cursor < len(data):
            name, size = struct.unpack_from("<4sI", data, cursor)
            chunks[name] = data[cursor + 8:cursor + 8 + size]
            cursor += 8 + size + size % 2
        assert struct.unpack("<HHIIHH", chunks[b"fmt "]) == (3, 1, 44100, 176400, 4, 32)
        payload = chunks[b"data"]
        assert len(payload) == clip["samples"] * 4
        assert payload[:88200] == payload[-88200:] == bytes(88200)
        assert hashlib.sha256(payload).hexdigest() == render_by_id[clip["id"]]["waveform_sha256"]
        wave_hashes.add(hashlib.sha256(payload).hexdigest())
        for segment in clip["segments"]:
            start, end = segment["start_sample"], segment["end_sample"]
            sample = original[segment["source_id"]][segment["source_start_sample"]:segment["source_end_sample"]]
            index = np.arange(len(sample))
            distance = np.minimum(np.minimum(index, len(sample) - 1 - index), 440)
            gain = np.sin(np.pi * distance / 880) ** 2
            expected = (sample.astype(float) / 32768 * gain).astype("<f4").tobytes()
            assert payload[start * 4:end * 4] == expected, clip["id"]
        outer_hashes[clip["paired_label_contrast"]].append(
            [hashlib.sha256(payload[b["start_sample"] * 4:b["end_sample"] * 4]).hexdigest()
             for b in clip["blocks"] if b["block"] != 1])
    assert len(wave_hashes) == 704
    assert len(outer_hashes) == 352 and all(len(v) == 2 and v[0] == v[1] for v in outer_hashes.values())
    per_clip = read(EVAL / "per_clip.json")
    recorded = {(r["id"], r["method"]): r for r in per_clip}
    assert len(recorded) == len(per_clip) == 2112
    assert set(recorded) == {(identifier, method) for identifier in clips for method in METHODS}
    recomputed, unmatched_breakdown = [], {m: Counter() for m in METHODS}
    for clip in protocol["clips"]:
        folder = EVAL / "predictions" / clip["id"]
        assert intervals(folder / "reference.csv") == [tuple(x) for x in clip["reference_intervals"]]
        for method in METHODS:
            prediction = intervals(folder / f"{method}.csv")
            actual = recompute(clip, prediction)
            categories = unmatched_types(clip, prediction)
            assert sum(categories.values()) == actual["change_unmatched_predictions"]
            unmatched_breakdown[method].update(categories)
            for key, value in actual.items():
                if isinstance(value, bool) or value is None:
                    assert recorded[clip["id"], method][key] == value
                else:
                    close(value, recorded[clip["id"], method][key])
            recomputed.append({"id": clip["id"], "method": method, "pair_id": clip["pair_id"],
                               **{k: clip[k] for k in ("pattern", "middle_seconds", "reattack")}, **actual})
    summary = read(EVAL / "summary.json")
    totals = []
    for scope, fields in (("overall", ()), ("factor", ("pattern", "middle_seconds", "reattack")),
                          ("source_pair", ("pair_id",))):
        groups = defaultdict(list)
        for row in recomputed:
            groups[(row["method"], *(row[k] for k in fields))].append(row)
        for key, group in sorted(groups.items()):
            row = {"scope": scope, "method": key[0], **dict(zip(fields, key[1:])), "clips": len(group)}
            for name in ("scoreable_seconds", "correct_seconds", "stable_switches", "change_matches",
                         "change_reference_count", "change_predicted_count", "change_unmatched_predictions"):
                row[name] = sum(r[name] for r in group)
            row["duration_accuracy"] = row["correct_seconds"] / row["scoreable_seconds"]
            row["true_excursion_clips"] = sum(r["both_true_edges_retained"] is not None for r in group)
            row["both_true_edges_retained"] = sum(r["both_true_edges_retained"] is True for r in group)
            matches = [r for r in summary if r["scope"] == scope and r["method"] == key[0]
                       and all(r[k] == value for k, value in zip(fields, key[1:]))]
            assert len(matches) == 1
            for name, value in row.items():
                if name in ("scope", "method", *fields, "clips"):
                    continue
                close(value, matches[0]["unmatched_label_changes" if name == "change_unmatched_predictions" else name])
            assert matches[0]["audio_files"] == len(group)
            totals.append(row)
    assert Counter(r["scope"] for r in totals) == {"overall": 3, "factor": 24, "source_pair": 132}
    costs = read(EVAL / "costs.json")
    assert len(costs) == len({r["id"] for r in costs}) == 704
    assert {r["id"] for r in costs} == set(clips)
    for cost in costs:
        assert not cost["cache_reused"]
        close(cost["projection_extract_total_seconds"], sum(cost[k] for k in
              ("projection_audio_read_seconds", "projection_resampling_seconds", "projection_feature_compute_seconds")))
        assert set(cost["decoder_seconds"]) == set(METHODS)
    stage_wall = {"render_before_manifest_write": rendered["timing"]["wall_seconds_before_manifest_write"],
                  "pre_inference_validation": neural["pre_inference_validation_seconds"],
                  "neural_including_load_warmup_and_output_io": neural["wall_seconds_including_output_io"],
                  "evaluation_including_shared_projection_and_scoring": run["evaluation_wall_seconds"]}
    cost_summary = {"nonoverlapping_recorded_wall_seconds": stage_wall,
                    "sum_recorded_wall_seconds": sum(stage_wall.values()),
                    "render_components": rendered["timing"],
                    "neural_load_seconds": neural["model_loading_seconds"],
                    "neural_warmup_seconds": neural["warmup_seconds"],
                    "neural_components": {k: sum(r["neural_stages"][k] for r in costs)
                                          for k in costs[0]["neural_stages"]},
                    "evaluation_components": {k: sum(r[k] for r in costs) for k in (
                        "projection_audio_read_seconds", "projection_resampling_seconds",
                        "projection_feature_compute_seconds", "cache_write_seconds", "cache_read_seconds",
                        "projection_cells_seconds", "external_output_read_validation_seconds",
                        "observable_seconds", "scoring_seconds", "output_write_seconds")},
                    "shared_projection_extract_seconds": sum(r["projection_extract_total_seconds"] for r in costs),
                    "decoder_seconds": {m: sum(r["decoder_seconds"][m] for r in costs) for m in METHODS},
                    "cold_projection_caches": 704, "cost_rows": 704,
                    "interpretation": "Component and loading/warmup costs are nested in stage walls, not added again. The sum excludes CLI startup, freeze guards outside these timers, final manifest writes and this audit; it is not three independent method runtimes."}
    result = {"status": "passed", "protocol_sha256": digest(PROTOCOL),
              "execution_freeze_sha256": digest(OUT / "execution_freeze.json"),
              "audit_script_sha256": digest(__file__), "hashes_checked": len(expected_hashes),
              "counts": {"source_recordings": 88, "major_minor_pairs": 44, "clips": 704,
                         "factor_cells": 8, "method_rows": 2112, "distinct_waveforms": 704,
                         "paired_outer_blocks": 352, "recomputed_summary_rows": len(totals)},
              "checks": {"all_recorded_hashes_match": True, "every_rendered_sample_matches_source_and_fade": True,
                         "all_prediction_metrics_match": True, "all_selected_aggregate_metrics_match": True,
                         "zero_onset_clips_retained": len({r["id"] for r in per_clip if r["detected_attacks"] == 0}),
                         "same_source_pair_variant_counts": dict(Counter(Counter(c["pair_id"] for c in clips.values()).values())),
                         "method_reference_denominators": {r["method"]: r["change_reference_count"] for r in totals if r["scope"] == "overall"}},
              "recomputed_summaries": totals, "unmatched_change_types": unmatched_breakdown, "costs": cost_summary,
              "independence": "The 704 variants are 88 directed anchors in 44 major/minor source pairs; reciprocal directions and eight variants are repeated constructions, not independent recordings. No inferential significance or fresh-generalization claim is audited as supported.",
              "input_sha256": {str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p): value
                               for p, value in expected_hashes.items()}}
    (OUT / "independent_audit.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": "passed", "hashes": len(expected_hashes),
                      "overall": [r for r in totals if r["scope"] == "overall"], "costs": cost_summary}, indent=2))


if __name__ == "__main__":
    main()
