"""Inspect a previously observed E-major/B-major error on paired channels."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np

from .audio import normalize_chroma
from .model import LABELS, chord_templates
from .run import read_intervals, save_csv, save_json
from .strum_hybrid import event_emissions, event_prediction, learned_onsets, viterbi
from .strum_study import ROOT, file_hash


TRIMS = (0.0, 0.1, 0.2)
METHODS = ("projection_raw", "projection_viterbi", "hybrid_librosa_raw",
           "hybrid_librosa_calibrated", "hybrid_joint_raw",
           "hybrid_joint_calibrated", "joint_model")
TARGET, RIVAL = "E:maj", "B:maj"


def frame_edges(times, duration):
    times = np.asarray(times, dtype=float)
    if times.ndim != 1 or not len(times) or not np.isfinite(times).all():
        raise ValueError("Frame times must be a nonempty finite vector")
    edges = np.r_[0.0, (times[:-1] + times[1:]) / 2, duration]
    if np.any(np.diff(edges) <= 0):
        raise ValueError("Frame cells must have positive duration")
    return edges


def intersect_spans(first, second):
    """Intersect ordered, disjoint time spans without double counting."""
    result = []
    i = j = 0
    while i < len(first) and j < len(second):
        a, b = first[i]
        c, d = second[j]
        if min(b, d) > max(a, c):
            result.append((max(a, c), min(b, d)))
        if b <= d:
            i += 1
        else:
            j += 1
    return result


def interval_weights(edges, spans):
    """Measure overlap between reference spans and frame support cells."""
    edges = np.asarray(edges, dtype=float)
    weights = np.zeros(len(edges) - 1)
    previous_end = -np.inf
    for start, end in spans:
        if not np.isfinite([start, end]).all() or start < previous_end or end <= start:
            raise ValueError("Spans must be ordered, disjoint and finite")
        weights += np.maximum(0, np.minimum(edges[1:], end) - np.maximum(edges[:-1], start))
        previous_end = end
    return weights


def label_spans(intervals, label):
    return [(start, end) for start, end, value in intervals if value == label]


def gap_summary(gap, weights):
    gap, weights = np.asarray(gap), np.asarray(weights)
    total = float(weights.sum())
    if gap.shape != weights.shape or not np.isfinite(gap).all() or np.any(weights < 0):
        raise ValueError("Gap values and nonnegative weights must align")
    return {
        "seconds": total,
        "mean_gap": float(np.dot(gap, weights) / total) if total else None,
        "e_above_b_seconds": float(weights[gap > 1e-12].sum()),
        "b_above_e_seconds": float(weights[gap < -1e-12].sum()),
        "tie_seconds": float(weights[np.abs(gap) <= 1e-12].sum()),
    }


def forced_path_contrast(emissions, states, selected, forced_state, penalty):
    """Evaluate a reference-informed path change under the unchanged objective."""
    states = np.asarray(states, dtype=int)
    selected = np.asarray(selected, dtype=int)
    alternate = states.copy()
    alternate[selected] = forced_state
    old_emissions = emissions[states[selected], selected]
    new_emissions = emissions[alternate[selected], selected]
    if not np.isfinite(old_emissions).all() or not np.isfinite(new_emissions).all():
        raise ValueError("The requested path change crosses a forced silence state")
    original_switches = int(np.count_nonzero(np.diff(states)))
    alternate_switches = int(np.count_nonzero(np.diff(alternate)))
    acoustic_gain = float(np.sum(new_emissions - old_emissions))
    penalty_change = float(penalty * (alternate_switches - original_switches))
    return {"original_emission_sum_on_selected_events": float(old_emissions.sum()),
            "forced_e_emission_sum_on_selected_events": float(new_emissions.sum()),
            "emission_gain": acoustic_gain, "original_total_switches": original_switches,
            "alternate_total_switches": alternate_switches,
            "original_total_switch_cost": float(penalty * original_switches),
            "alternate_total_switch_cost": float(penalty * alternate_switches),
            "extra_switches": alternate_switches - original_switches,
            "extra_switch_cost": penalty_change,
            "objective_delta": acoustic_gain - penalty_change}


def event_path_diagnostics(features, config, onsets, reference, saved_prediction, channel):
    starts, ends, emissions = event_emissions(features, onsets, config)
    states = viterbi(emissions, 8.0)
    rebuilt = event_prediction(features, onsets, config, 8.0)
    if len(rebuilt) != len(saved_prediction) or any(
            first[2] != second[2] or not np.allclose(first[:2], second[:2], atol=1e-10, rtol=0)
            for first, second in zip(rebuilt, saved_prediction)):
        raise ValueError("Reconstructed event path differs from the frozen predictions")
    results = []
    for number, (start, end) in enumerate(label_spans(reference, TARGET), start=1):
        selected = np.flatnonzero(((starts + ends) / 2 >= start) & ((starts + ends) / 2 < end))
        if not len(selected):
            continue
        contrast = forced_path_contrast(emissions, states, selected, LABELS.index(TARGET), 8.0)
        if contrast["objective_delta"] > 1e-8:
            raise ValueError("A forced reference path improves the decoded maximum")
        error_spans = intersect_spans([(start, end)], label_spans(saved_prediction, RIVAL))
        results.append({"channel": channel, "event": number, "reference_start": start,
                        "reference_end": end, "selected_event_start": float(starts[selected[0]]),
                        "selected_event_end": float(ends[selected[-1]]),
                        "selected_events": len(selected),
                        "original_selected_labels": sorted({LABELS[index] for index in states[selected]}),
                        "original_all_b": bool(np.all(states[selected] == LABELS.index(RIVAL))),
                        "reference_b_seconds": sum(b - a for a, b in error_spans),
                        "left_neighbour": LABELS[states[selected[0] - 1]] if selected[0] else None,
                        "right_neighbour": LABELS[states[selected[-1] + 1]] if selected[-1] + 1 < len(states) else None,
                        **contrast})
    return results


def load_saved_features(study, recording, channel, cache):
    metadata = json.loads((study / "confirmation/predictions" /
                           f"{recording}_{channel}/features.json").read_text())
    specification = metadata["specification"]
    key = hashlib.sha256(json.dumps(specification, sort_keys=True).encode()).hexdigest()
    archive = cache / key / "features.npz"
    if file_hash(archive) != metadata["archive_sha256"]:
        raise ValueError("Saved feature archive differs from the earlier comparison")
    with np.load(archive, allow_pickle=False) as arrays:
        features = {key: arrays[key].copy() for key in arrays.files}
    return features, {"archive": str(archive), "sha256": metadata["archive_sha256"],
                      "configuration": specification["config"]}


def analyse_channel(reference, predictions, features, channel):
    edges = frame_edges(features["times"], float(features["duration"]))
    chroma = normalize_chroma(features["chroma"])
    scores = chord_templates() @ chroma
    e_index, b_index = LABELS.index(TARGET), LABELS.index(RIVAL)
    gap = scores[e_index] - scores[b_index]
    expected_gap = (chroma[4] + chroma[8] - chroma[3] - chroma[6]) / np.sqrt(3)
    if not np.allclose(gap, expected_gap, atol=1e-14):
        raise ValueError("E/B score contrast does not match the template calculation")
    e_reference = label_spans(reference, TARGET)
    rows, events, transitions = [], [], []
    for trim in TRIMS:
        spans = [(start + trim, end - trim) for start, end in e_reference if end - start > 2 * trim]
        weights = interval_weights(edges, spans)
        all_stats = gap_summary(gap, weights)
        for method, prediction in predictions.items():
            error = intersect_spans(spans, label_spans(prediction, RIVAL))
            correct = intersect_spans(spans, label_spans(prediction, TARGET))
            error_weights = interval_weights(edges, error)
            error_stats = gap_summary(gap, error_weights)
            raw_e = intersect_spans(error, label_spans(predictions["projection_raw"], TARGET))
            raw_b = intersect_spans(error, label_spans(predictions["projection_raw"], RIVAL))
            rows.append({"channel": channel, "trim_seconds": trim, "method": method,
                         "reference_e_seconds": all_stats["seconds"],
                         "reference_mean_frame_gap": all_stats["mean_gap"],
                         "reference_b_above_e_seconds": all_stats["b_above_e_seconds"],
                         "predicted_e_seconds": sum(end - start for start, end in correct),
                         "predicted_b_seconds": error_stats["seconds"],
                         "b_prediction_mean_frame_gap": error_stats["mean_gap"],
                         "b_prediction_e_above_b_seconds": error_stats["e_above_b_seconds"],
                         "b_prediction_b_above_e_seconds": error_stats["b_above_e_seconds"],
                         "b_prediction_raw_e_seconds": sum(end - start for start, end in raw_e),
                         "b_prediction_raw_b_seconds": sum(end - start for start, end in raw_b)})
        for number, (start, end) in enumerate(e_reference, start=1):
            if end - start <= 2 * trim:
                continue
            event_weights = interval_weights(edges, [(start + trim, end - trim)])
            stats = gap_summary(gap, event_weights)
            average = normalize_chroma((chroma @ event_weights)[:, None])[:, 0]
            event_scores = chord_templates() @ average
            prediction = LABELS[int(np.argmax(event_scores))]
            events.append({"channel": channel, "event": number, "start": start, "end": end,
                           "trim_seconds": trim, "interior_seconds": stats["seconds"],
                           "mean_frame_gap": stats["mean_gap"],
                           "b_above_e_seconds": stats["b_above_e_seconds"],
                           "reference_segment_gap": float(event_scores[e_index] - event_scores[b_index]),
                           "reference_segment_label": prediction})
        for raw, decoded in (("projection_raw", "projection_viterbi"),
                             ("hybrid_librosa_raw", "hybrid_librosa_calibrated"),
                             ("hybrid_joint_raw", "hybrid_joint_calibrated")):
            raw_correct = intersect_spans(spans, label_spans(predictions[raw], TARGET))
            decoded_correct = intersect_spans(spans, label_spans(predictions[decoded], TARGET))
            common = intersect_spans(raw_correct, decoded_correct)
            total_raw = sum(b - a for a, b in raw_correct)
            total_decoded = sum(b - a for a, b in decoded_correct)
            both = sum(b - a for a, b in common)
            transitions.append({"channel": channel, "trim_seconds": trim, "raw": raw,
                                "decoded": decoded, "reference_e_seconds": float(weights.sum()),
                                "both_correct_seconds": both,
                                "raw_correct_decoded_wrong_seconds": total_raw - both,
                                "raw_wrong_decoded_correct_seconds": total_decoded - both,
                                "both_wrong_seconds": float(weights.sum()) - total_raw - total_decoded + both})
    return rows, events, transitions, gap


def plot_diagnostic(output, arrays, reference, events, summaries):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(12, 9), constrained_layout=True)
    fig.get_layout_engine().set(rect=(0, 0.07, 1, 0.93))
    colours = {"phone": "#c44e52", "line": "#4c72b0"}
    for channel, (times, gap) in arrays.items():
        axes[0].plot(times, gap, linewidth=0.6, alpha=0.8, color=colours[channel], label=channel.title())
    for start, end, label in reference:
        if label == TARGET:
            axes[0].axvspan(start, end, color="gray", alpha=0.12)
    axes[0].axhline(0, color="black", linewidth=0.7)
    axes[0].set(title="(a) Frame score difference: E major minus B major", xlabel="Time (s)", ylabel="Score difference")
    axes[0].legend(loc="upper right", ncols=2)
    for channel in colours:
        selected = [row for row in events if row["channel"] == channel and row["trim_seconds"] == 0.2]
        axes[1].plot([row["event"] for row in selected], [row["reference_segment_gap"] for row in selected],
                     marker="o", color=colours[channel], label=channel.title())
    axes[1].axhline(0, color="black", linewidth=0.7)
    axes[1].set(title="(b) Scores after averaging within reference E-major interiors", xlabel="E-major reference interval", ylabel="Score difference")
    axes[1].legend(loc="upper right", ncols=2)
    names = {"projection_raw": "Frame\nraw", "projection_viterbi": "Frame\nViterbi",
             "hybrid_joint_raw": "Learned segments\nraw", "hybrid_joint_calibrated": "Learned segments\nViterbi",
             "joint_model": "Complete\njoint model"}
    x = np.arange(len(names))
    for index, channel in enumerate(colours):
        values = [next(row["predicted_b_seconds"] for row in summaries if row["method"] == name
                       and row["channel"] == channel and row["trim_seconds"] == 0.2) for name in names]
        axes[2].bar(x + (index - 0.5) * 0.36, values, width=0.36, color=colours[channel], label=channel.title())
    axes[2].set_xticks(x, names.values())
    axes[2].set(title="(c) E-major reference interiors labelled B major", ylabel="Error duration (s)")
    axes[2].legend(loc="upper right", ncols=2)
    fig.suptitle("recording_1012: paired phone and pickup diagnosis", fontsize=15)
    fig.text(0.5, 0.01, "Grey spans in (a): E-major references. Panels (b,c): 0.2 s removed from each reference end.\nReference boundaries are diagnostic information, not recognizer inputs.", ha="center", fontsize=10)
    fig.savefig(output / "root_diagnostic.png", dpi=180, bbox_inches="tight")
    fig.savefig(output / "root_diagnostic.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=ROOT / "results/strumming_comparison")
    parser.add_argument("--cache", type=Path, default=ROOT / "docs/datasets/klangio_gst/features")
    parser.add_argument("--output", type=Path, default=ROOT / "results/onset_mechanisms/root_diagnostic")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output directory")
    args.output.mkdir(parents=True)
    (args.output / "source_snapshot.py").write_text(Path(__file__).read_text())
    recording = "recording_1012"
    save_json(args.output / "protocol.json", {
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "Exploratory diagnosis of a failure selected from the previous confirmation study",
        "recording": recording, "channels": ["phone", "line"], "reference_target": TARGET,
        "rival": RIVAL, "trim_seconds": TRIMS,
        "trim_rationale": "Fixed sensitivity values; 0.2 s exceeds half of an 8192/22050 s window plus half a 512/22050 s frame cell",
        "reference_access": "Reference boundaries and labels are used only for diagnostic masks and segment averages",
        "counterfactual_path": "For each reference E interval, force E on detected strum segments whose midpoints fall inside it; retain all other states, emissions and penalty=8",
        "counterfactual_scope": "Added after the initial exploratory score diagnosis; this does not select a new decoder or use reference timing for a deployable prediction",
        "source_sha256": file_hash(__file__),
    })
    summaries, events, transitions, paths, arrays, sources = [], [], [], [], {}, {}
    for channel in ("phone", "line"):
        folder = args.study / "confirmation/predictions" / f"{recording}_{channel}"
        reference = read_intervals(folder / "reference.csv")
        predictions = {method: read_intervals(folder / f"{method}.csv") for method in METHODS}
        features, source = load_saved_features(args.study, recording, channel, args.cache)
        sources[channel] = {**source, "predictions": {name: file_hash(folder / f"{name}.csv") for name in METHODS},
                            "reference_sha256": file_hash(folder / "reference.csv")}
        rows, per_event, changes, gap = analyse_channel(reference, predictions, features, channel)
        summaries.extend(rows)
        events.extend(per_event)
        transitions.extend(changes)
        detected = learned_onsets(args.study / "external/confirmation" / f"{recording}_{channel}/events.csv")
        paths.extend(event_path_diagnostics(features, source["configuration"], detected, reference,
                                            predictions["hybrid_joint_calibrated"], channel))
        arrays[channel] = (features["times"], gap)
    save_csv(args.output / "summary.csv", summaries)
    save_csv(args.output / "reference_events.csv", events)
    save_csv(args.output / "decoding_changes.csv", transitions)
    save_csv(args.output / "counterfactual_paths.csv", paths)
    save_json(args.output / "results.json", {"summary": summaries, "reference_events": events,
                                            "decoding_changes": transitions, "counterfactual_paths": paths,
                                            "sources": sources})
    plot_diagnostic(args.output, arrays, reference, events, summaries)
    print(json.dumps([row for row in summaries if row["trim_seconds"] == 0.2], indent=2))


if __name__ == "__main__":
    main()
