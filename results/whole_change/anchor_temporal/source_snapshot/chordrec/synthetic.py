"""Paired chord sequences with controlled note strengths and known tuning."""
from __future__ import annotations

import hashlib
import itertools
import json

import numpy as np

from .audio import normalize_chroma
from .model import LABELS, PITCH_CLASSES, chord_templates


def default_design():
    """Return the factorial design fixed before the controlled experiment."""
    return {
        "version": 1, "seed": 20261203, "sample_rate": 22050,
        "banks": [{"bank": i, "seed": 2026120300 + i,
                   "split": "development" if i < 2 else "confirmation"}
                  for i in range(6)],
        "tonics": list(range(12)), "registers": [36, 48, 60],
        "timbres": ["sine", "harmonic"], "thirds": [1.0, 0.5, 0.25],
        "sevenths": [0.0, 1.0], "partials": 6,
        "root_offsets": [0, 0, 5, 5, 7, 7, 0, 0],
        "qualities": ["maj", "min", "min", "maj", "maj", "min", "min", "maj"],
        "event_durations": [0.5, 1.5], "attack_seconds": 0.01,
        "release_seconds": 0.03, "decay_seconds_range": [0.7, 1.3],
        "global_gain": 0.05, "known_tuning_semitones": 0.0,
        "penalties": [0.0, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0],
        "shared_penalty": 4.0, "tie_tolerance": 1e-12,
        "interior_margin_seconds": 8192 / (2 * 22050) + 0.03,
        "transition_tolerance_seconds": 0.1,
        "methods": ["ideal", "long", "projection", "nnls"],
        "split_unit": "source bank; every derived condition remains in that bank's split",
        "strength_definition": "whole-note RMS after a common attack, decay and release envelope, before mixing",
        "selection": "pooled development duration accuracy; ties within 1e-12 choose the smaller penalty",
        "scope": "descriptive results for this synthetic factorial grid; no frame-level significance or real-guitar generalization",
    }


def manifest(design):
    """Keep every factorial variant of a source bank in the same split."""
    rows = []
    for bank, tonic, register, timbre, third, seventh in itertools.product(
            design["banks"], design["tonics"], design["registers"],
            design["timbres"], design["thirds"], design["sevenths"]):
        identifier = (f"b{bank['bank']}_r{tonic:02d}_o{register}_{timbre}"
                      f"_a{round(third * 100):03d}_s{round(seventh)}")
        rows.append(dict(sequence=identifier, bank=bank["bank"], seed=bank["seed"],
                         split=bank["split"], tonic=tonic, register=register,
                         timbre=timbre, third=third, seventh=seventh))
    if len({row["sequence"] for row in rows}) != len(rows):
        raise ValueError("The design contains duplicate conditions")
    return rows


def event_specification(record, design):
    """Balance short and long events within each quality, independently of treatment."""
    rng = np.random.default_rng(np.random.SeedSequence(
        [record["seed"], record["tonic"], record["register"], 1]))
    durations = np.full(8, design["event_durations"][1])
    for quality in ("maj", "min"):
        indices = [i for i, value in enumerate(design["qualities"]) if value == quality]
        durations[rng.choice(indices, size=2, replace=False)] = design["event_durations"][0]
    events, start = [], 0.0
    for index, (offset, quality, seconds) in enumerate(zip(
            design["root_offsets"], design["qualities"], durations)):
        root_midi = record["register"] + record["tonic"] + offset
        label = f"{PITCH_CLASSES[root_midi % 12]}:{quality}"
        events.append(dict(event=index, start=start, end=start + float(seconds),
                           root_midi=root_midi, quality=quality, label=label))
        start += float(seconds)
    return events


def note_wave(midi, seconds, bank_seed, event, timbre, design):
    """Synthesize one unit-RMS note; treatment amplitudes are applied afterward."""
    sr = design["sample_rate"]
    n = round(seconds * sr)
    if n < 2 or timbre not in ("sine", "harmonic"):
        raise ValueError("Expected a supported timbre and a positive note duration")
    frequency = 440.0 * 2 ** ((midi - 69) / 12)
    harmonics = np.arange(1, (1 if timbre == "sine" else design["partials"]) + 1)
    if frequency * harmonics[-1] >= sr / 2:
        raise ValueError("A synthetic partial reaches Nyquist")
    rng = np.random.default_rng(np.random.SeedSequence([bank_seed, midi, event, 2]))
    phases = rng.uniform(0, 2 * np.pi, design["partials"])
    t = np.arange(n) / sr
    wave = np.sum(np.sin(2 * np.pi * frequency * harmonics[:, None] * t
                         + phases[:len(harmonics), None]) / harmonics[:, None], axis=0)
    decay_rng = np.random.default_rng(np.random.SeedSequence([bank_seed, 3]))
    decay = decay_rng.uniform(*design["decay_seconds_range"])
    envelope = np.exp(-t / decay)
    attack = min(round(design["attack_seconds"] * sr), n // 2)
    release = min(round(design["release_seconds"] * sr), n // 2)
    envelope[:attack] *= np.sin(np.linspace(0, np.pi / 2, attack)) ** 2
    envelope[-release:] *= np.sin(np.linspace(np.pi / 2, 0, release)) ** 2
    wave *= envelope
    rms = np.sqrt(np.mean(wave ** 2))
    if rms <= 1e-12:
        raise ValueError("A synthetic note has negligible RMS")
    return wave / rms


def synthesize(record, design, *, components=False):
    """Render paired conditions from exactly the same component waveforms."""
    events = event_specification(record, design)
    pieces, component_pieces = [], []
    for event in events:
        offsets = [0, 4 if event["quality"] == "maj" else 3, 7, 10]
        waves = np.stack([note_wave(event["root_midi"] + offset,
                                   event["end"] - event["start"], record["seed"],
                                   event["event"], record["timbre"], design)
                          for offset in offsets])
        weights = np.array([1.0, record["third"], 1.0, record["seventh"]])
        pieces.append(design["global_gain"] * (weights @ waves))
        if components:
            component_pieces.append(waves)
    audio = np.concatenate(pieces).astype(np.float32)
    if not np.all(np.isfinite(audio)) or np.max(np.abs(audio)) >= 1:
        raise ValueError("The shared synthesis gain must avoid clipping in every condition")
    reference = [(e["start"], e["end"], e["label"]) for e in events]
    return audio, reference, component_pieces if components else events


def ideal_vector(root, quality, third, seventh):
    """Represent intended note strengths without harmonics or spectral leakage."""
    if quality not in ("maj", "min") or min(third, seventh) < 0:
        raise ValueError("Expected a major/minor quality and nonnegative strengths")
    vector = np.zeros(12)
    vector[root % 12] = 1.0
    vector[(root + 7) % 12] = 1.0
    vector[(root + (4 if quality == "maj" else 3)) % 12] = third
    vector[(root + 10) % 12] = seventh
    return normalize_chroma(vector[:, None])[:, 0]


def ideal_frames(record, design, times):
    """Sample piecewise-constant ideal activations on the audio frame grid."""
    chroma = np.zeros((12, len(times)))
    events = event_specification(record, design)
    for event in events:
        mask = (times >= event["start"]) & (times < event["end"])
        chroma[:, mask] = ideal_vector(event["root_midi"] % 12, event["quality"],
                                      record["third"], record["seventh"])[:, None]
    if len(times) and times[-1] == events[-1]["end"]:
        last = events[-1]
        chroma[:, -1] = ideal_vector(last["root_midi"] % 12, last["quality"],
                                     record["third"], record["seventh"])
    return chroma


def ideal_results(design):
    """Record all maximizing templates separately from the selected label."""
    rows = []
    for root, quality, third, seventh in itertools.product(
            design["tonics"], ("maj", "min"), design["thirds"], design["sevenths"]):
        vector = ideal_vector(root, quality, third, seventh)
        scores = chord_templates() @ vector
        correct = root + (12 if quality == "min" else 0)
        opposite = (correct + 12) % 24
        maximizers = np.flatnonzero(scores.max() - scores <= design["tie_tolerance"])
        winner = int(scores.argmax())
        expected_margin = third / (np.sqrt(3) * np.sqrt(2 + third ** 2 + seventh ** 2))
        rows.append(dict(root=PITCH_CLASSES[root], reference_quality=quality,
                         third=third, seventh=seventh, margin=float(scores[correct] - scores[opposite]),
                         expected_margin=float(expected_margin), prediction=LABELS[winner],
                         maximizers="|".join(LABELS[i] for i in maximizers),
                         ties=len(maximizers), reference_in_maximizers=bool(correct in maximizers),
                         deterministic_correct=bool(winner == correct),
                         tie_selected_label=bool(len(maximizers) > 1),
                         root_error=bool(winner % 12 != root),
                         quality_error=bool(winner % 12 == root and winner != correct)))
    return rows


def design_hash(design):
    return hashlib.sha256(json.dumps(design, sort_keys=True).encode()).hexdigest()
