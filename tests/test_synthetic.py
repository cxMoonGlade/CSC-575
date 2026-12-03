"""Check pairing, algebraic controls and the development-selection boundary."""

from collections import Counter
import json

import numpy as np
import pytest

from chordrec import controlled
from chordrec.model import LABELS, PITCH_CLASSES
from chordrec.synthetic import (
    default_design, design_hash, event_specification, ideal_frames, ideal_results,
    ideal_vector, manifest, note_wave, synthesize,
)


@pytest.fixture
def design():
    return default_design()


def test_manifest_keeps_source_banks_and_all_variants_in_one_split(design):
    records = manifest(design)
    assert len(records) == len({row["sequence"] for row in records}) == 2592
    assert Counter(row["split"] for row in records) == {"development": 864, "confirmation": 1728}
    for bank in range(6):
        group = [row for row in records if row["bank"] == bank]
        assert len(group) == 432
        assert {row["split"] for row in group} == {"development" if bank < 2 else "confirmation"}
        assert {row["seed"] for row in group} == {2026120300 + bank}
        assert len({(row["tonic"], row["register"], row["timbre"], row["third"], row["seventh"])
                    for row in group}) == 432


def test_event_timing_is_paired_and_balanced_with_both_transition_types(design):
    schedules = {}
    for record in manifest(design):
        key = record["bank"], record["tonic"], record["register"]
        events = event_specification(record, design)
        if key in schedules:
            assert events == schedules[key]
            continue
        schedules[key] = events
        assert events[0]["start"] == 0 and events[-1]["end"] == 8
        for quality in ("maj", "min"):
            durations = [e["end"] - e["start"] for e in events if e["quality"] == quality]
            assert Counter(durations) == {0.5: 2, 1.5: 2}
        same_root = 0
        for left, right in zip(events[:-1], events[1:]):
            assert left["end"] == right["start"]
            if left["root_midi"] == right["root_midi"]:
                same_root += 1
                assert left["quality"] != right["quality"]
        assert same_root == 4
        for event, offset in zip(events, design["root_offsets"]):
            assert event["root_midi"] == record["register"] + record["tonic"] + offset
            assert event["label"] == f"{PITCH_CLASSES[event['root_midi'] % 12]}:{event['quality']}"
    assert len(schedules) == 216
    assert len({tuple(e["end"] - e["start"] for e in events) for events in schedules.values()}) > 1


@pytest.mark.parametrize("timbre", ["sine", "harmonic"])
@pytest.mark.parametrize("midi,seconds", [(36, 1.5), (88, 0.5)])
def test_note_strength_is_rms_after_envelope_and_source_is_reproducible(design, timbre, midi, seconds):
    wave = note_wave(midi, seconds, 2026120300, 3, timbre, design)
    assert len(wave) == round(seconds * design["sample_rate"])
    assert np.isfinite(wave).all()
    assert np.sqrt(np.mean(wave**2)) == pytest.approx(1, abs=1e-14)
    assert wave[0] == 0 and abs(wave[-1]) < 1e-25
    np.testing.assert_array_equal(wave, note_wave(midi, seconds, 2026120300, 3, timbre, design))
    assert not np.array_equal(wave, note_wave(midi, seconds, 2026120301, 3, timbre, design))


@pytest.mark.parametrize("timbre", ["sine", "harmonic"])
def test_treatment_changes_only_its_component_waveform(design, timbre):
    record = dict(manifest(design)[0], timbre=timbre, third=1.0, seventh=0.0)
    base, reference, waves = synthesize(record, design, components=True)
    seventh, seventh_reference, seventh_waves = synthesize(dict(record, seventh=1.0), design, components=True)
    weak, weak_reference, weak_waves = synthesize(dict(record, third=0.25), design, components=True)
    assert reference == seventh_reference == weak_reference
    for original, added, attenuated in zip(waves, seventh_waves, weak_waves):
        np.testing.assert_array_equal(original, added)
        np.testing.assert_array_equal(original, attenuated)
    np.testing.assert_allclose(seventh.astype(float) - base, design["global_gain"] *
                               np.concatenate([w[3] for w in waves]), atol=6e-8, rtol=0)
    np.testing.assert_allclose(weak.astype(float) - base, -0.75 * design["global_gain"] *
                               np.concatenate([w[1] for w in waves]), atol=6e-8, rtol=0)
    assert len(base) == 8 * design["sample_rate"]
    assert max(np.max(np.abs(x)) for x in (base, seventh, weak)) < 1


def test_ideal_quality_margins_and_minor_seventh_ties_hold_for_every_strength(design):
    rows = ideal_results(design)
    assert len(rows) == 144
    for row in rows:
        root = PITCH_CLASSES.index(row["root"])
        expected = row["third"] / np.sqrt(3 * (2 + row["third"]**2 + row["seventh"]**2))
        assert row["margin"] == pytest.approx(expected, abs=1e-14)
        assert row["expected_margin"] == pytest.approx(expected, abs=1e-14)
        assert row["margin"] > 0 and not row["quality_error"]
        maximizers = row["maximizers"].split("|")
        assert row["prediction"] in maximizers
        assert row["reference_in_maximizers"]
        if row["reference_quality"] == "min" and row["seventh"] == 1:
            assert set(maximizers) == {f"{row['root']}:min", f"{PITCH_CLASSES[(root + 3) % 12]}:maj"}
            assert row["ties"] == 2 and row["tie_selected_label"]
        else:
            assert row["ties"] == 1 and row["deterministic_correct"]


def test_ideal_frames_use_new_event_at_boundary_and_cover_final_endpoint(design):
    record = manifest(design)[0]
    events = event_specification(record, design)
    times = np.array([e["start"] for e in events] + [8.0])
    chroma = ideal_frames(record, design, times)
    for index, event in enumerate(events + [events[-1]]):
        np.testing.assert_array_equal(chroma[:, index], ideal_vector(
            event["root_midi"] % 12, event["quality"], record["third"], record["seventh"]))
    np.testing.assert_allclose(np.linalg.norm(chroma, axis=0), 1)


def test_development_weights_split_frame_cells_at_reference_changes():
    weights = controlled.label_weights([(0, 0.8, "C:maj"), (0.8, 2.4, "C:min")],
                                       np.array([0.0, 1.0, 2.0]), 2.4)
    assert weights.sum() == pytest.approx(2.4)
    np.testing.assert_allclose(weights[:, LABELS.index("C:maj")], [0.5, 0.3, 0])
    np.testing.assert_allclose(weights[:, LABELS.index("C:min")], [0, 0.7, 0.9])


def test_cache_reuses_identical_features_and_rejects_changed_input_or_bytes(tmp_path, design):
    design = dict(design, methods=["ideal"])
    record = manifest(design)[0]
    config = {"sample_rate": 22050, "hop_length": 512}
    protocol = {"design_sha256": design_hash(design), "sources": {"test": "fixed"}}
    first, reference, cost = controlled.cached_features(record, design, config, protocol, tmp_path)
    second, cached_reference, cached_cost = controlled.cached_features(record, design, config, protocol, tmp_path)
    assert not cost["cache_hit"] and cached_cost["cache_hit"]
    assert json.loads(json.dumps(reference)) == cached_reference
    for key in first["ideal"]:
        np.testing.assert_array_equal(first["ideal"][key], second["ideal"][key])
    assert not (tmp_path / record["sequence"] / "audio.wav").exists()
    with pytest.raises(ValueError, match="different experiment"):
        controlled.cached_features(record, design, dict(config, tuning=0.1), protocol, tmp_path)
    archive = tmp_path / record["sequence"] / "ideal.npz"
    archive.write_bytes(archive.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="feature bytes changed"):
        controlled.cached_features(record, design, config, protocol, tmp_path)


@pytest.fixture
def selected_experiment(tmp_path, design):
    design = dict(design, methods=["ideal"], penalties=[0.0, 0.5, 1.0])
    controlled.save_json(tmp_path / "protocol.json", {"fixture": "development selection"})
    candidates = [dict(method="ideal", penalty=penalty, correct_seconds=correct, scoreable_seconds=8.0)
                  for penalty, correct in [(0.0, 6.0), (0.5, 7.0), (1.0, 7.0)]]
    controlled.save_csv(tmp_path / "development_candidates.csv", candidates)
    controlled.save_csv(tmp_path / "development_per_sequence.csv", candidates)
    controlled.save_json(tmp_path / "selection.json", dict(
        penalties={"ideal": 0.5}, protocol_sha256=controlled.sha256(tmp_path / "protocol.json"),
        candidate_results_sha256=controlled.sha256(tmp_path / "development_candidates.csv"),
        per_sequence_results_sha256=controlled.sha256(tmp_path / "development_per_sequence.csv"),
        development_banks=[0, 1],
    ))
    return tmp_path, design


def test_selection_recomputes_development_optimum_and_prefers_smaller_tied_penalty(selected_experiment):
    output, design = selected_experiment
    assert controlled.verify_selection(output, design)["penalties"] == {"ideal": 0.5}
    selection = controlled.read_json(output / "selection.json")
    selection["penalties"]["ideal"] = 1.0
    controlled.save_json(output / "selection.json", selection)
    with pytest.raises(ValueError, match="development optimum"):
        controlled.verify_selection(output, design)


def test_selection_rejects_changed_development_evidence(selected_experiment):
    output, design = selected_experiment
    path = output / "development_per_sequence.csv"
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="Development evidence changed"):
        controlled.verify_selection(output, design)


def test_partial_confirmation_cannot_resume_with_changed_selection(selected_experiment, monkeypatch):
    output, design = selected_experiment
    controlled.save_json(output / "manifest.json", [next(r for r in manifest(design) if r["bank"] == 2)])
    controlled.save_json(output / "confirmation_started.json", {"selection_sha256": "a different selection"})
    monkeypatch.setattr(controlled, "verify", lambda _: (design, {}, {}))
    with pytest.raises(ValueError, match="selection changed after confirmation began"):
        controlled.confirmation(output, output / "unused_cache")
    assert not (output / "unused_cache").exists()
