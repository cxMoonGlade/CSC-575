"""Check the study design, renderer, and duration totals before confirmation."""

from collections import Counter, defaultdict
from itertools import product

import numpy as np
import pytest

from chordrec import controlled, seventh_study as study
from chordrec.controlled_metrics import frame_statistics
from chordrec.model import LABELS
from chordrec.seventh_templates import pooled_scores
from chordrec.synthetic import default_design, event_specification, ideal_vector, manifest, note_wave, synthesize


@pytest.fixture
def design():
    return default_design()


def old_source_record(design, **updates):
    """Use an already developed source bank for renderer checks."""
    return dict(manifest(design)[0], dataset="primary", voicing="root", **updates)


def test_manifest_counts_unique_conditions_and_disjoint_source_seeds(design):
    records = study.new_manifest()
    assert len(records) == len({row["sequence"] for row in records}) == 3168
    assert Counter(row["dataset"] for row in records) == {
        "primary": 1728, "stress": 1152, "sixth": 288,
    }
    assert {row["split"] for row in records} == {"confirmation"}
    assert not {row["bank"] for row in records} & {bank["bank"] for bank in design["banks"]}
    assert not {row["seed"] for row in records} & {bank["seed"] for bank in design["banks"]}
    seeds = defaultdict(set)
    splits = defaultdict(set)
    for record in records:
        seeds[record["bank"]].add(record["seed"])
        splits[record["seed"]].add(record["split"])
    assert all(len(values) == 1 for values in seeds.values())
    assert len(set.union(*seeds.values())) == 6
    assert all(values == {"confirmation"} for values in splits.values())


@pytest.mark.parametrize("dataset,banks,thirds,extensions,voicings", [
    ("primary", range(6, 10), (1., .5, .25), (0., 1.), ("root",)),
    ("stress", range(10, 12), (.125, .75), (.5, 1.5), ("root", "raised_root")),
    ("sixth", range(10, 12), (1.,), (1.,), ("root", "raised_root")),
])
def test_manifest_contains_each_prespecified_factorial_condition(dataset, banks, thirds, extensions, voicings):
    keys = ("bank", "tonic", "register", "timbre", "third", "seventh", "voicing")
    actual = [tuple(row[key] for key in keys) for row in study.new_manifest() if row["dataset"] == dataset]
    expected = set(product(banks, range(12), (36, 48, 60), ("sine", "harmonic"), thirds, extensions, voicings))
    assert len(actual) == len(expected)
    assert set(actual) == expected


def test_event_schedule_is_shared_across_treatment_and_voicing_conditions(design):
    records = study.new_manifest()
    schedules = {}
    for record in records:
        key = record["seed"], record["tonic"], record["register"]
        events = event_specification(record, design)
        if key in schedules:
            assert events == schedules[key]
        else:
            schedules[key] = events
            assert events[0]["start"] == 0
            assert events[-1]["end"] == 8
            assert all(left["end"] == right["start"] for left, right in zip(events, events[1:]))
    assert len(schedules) == 6 * 12 * 3


@pytest.mark.parametrize("timbre", ["sine", "harmonic"])
@pytest.mark.parametrize("third,seventh", [(1., 0.), (.25, 1.)])
def test_root_position_renderer_matches_original_samples_and_labels(design, timbre, third, seventh):
    record = old_source_record(design, timbre=timbre, third=third, seventh=seventh)
    expected, expected_reference, _ = synthesize(record, design)
    actual, reference = study.render(record, design)
    np.testing.assert_array_equal(actual, expected)
    assert reference == expected_reference
    assert actual.dtype == np.float32
    assert len(actual) == 8 * design["sample_rate"]


@pytest.mark.parametrize("timbre", ["sine", "harmonic"])
def test_raised_root_changes_only_the_root_component_by_one_octave(design, timbre):
    record = old_source_record(design, tonic=11, register=60, timbre=timbre, third=.125, seventh=1.5)
    original, expected_reference, components = synthesize(record, design, components=True)
    raised, reference = study.render(dict(record, dataset="stress", voicing="raised_root"), design)
    differences = []
    for event, waves in zip(event_specification(record, design), components):
        shifted = note_wave(event["root_midi"] + 12, event["end"] - event["start"],
                            record["seed"], event["event"], timbre, design)
        differences.append(shifted - waves[0])
    np.testing.assert_allclose(raised.astype(float) - original, design["global_gain"] *
                               np.concatenate(differences), atol=6e-8, rtol=0)
    assert reference == expected_reference
    assert np.max(np.abs(raised)) < 1


@pytest.mark.parametrize("voicing,root_offset", [("root", 0), ("raised_root", 12)])
def test_major_sixth_foil_uses_major_thirds_and_nine_semitone_extension(design, monkeypatch, voicing, root_offset):
    record = dict(old_source_record(design, third=1., seventh=1.), dataset="sixth", voicing=voicing)
    calls = []

    def capture(midi, seconds, seed, event, timbre, specification):
        calls.append((midi, seconds, seed, event, timbre))
        return note_wave(midi, seconds, seed, event, timbre, specification)

    monkeypatch.setattr(study, "note_wave", capture)
    audio, reference = study.render(record, design)
    expected_calls = []
    for event in event_specification(record, design):
        root = event["root_midi"]
        expected_calls.extend((root + offset, event["end"] - event["start"], record["seed"],
                               event["event"], record["timbre"]) for offset in (root_offset, 4, 7, 9))
    assert calls == expected_calls
    assert [label for _, _, label in reference] == [
        LABELS[event["root_midi"] % 12] for event in event_specification(record, design)
    ]
    assert len(audio) == 8 * design["sample_rate"]
    assert np.isfinite(audio).all()


def explicit_statistics(feature, reference, predictions, scores, guard):
    """Integrate each reference/frame intersection without the study's weights."""
    times = feature["times"]
    edges = [0., *[(left + right) / 2 for left, right in zip(times, times[1:])], feature["duration"]]
    totals = {}
    for region, trim in (("all", 0.), ("interior", guard)):
        for start, end, label in reference:
            start, end = start + trim, end - trim
            if end <= start:
                continue
            target = LABELS.index(label)
            quality = label.split(":")[1]
            for frame, (left, right) in enumerate(zip(edges, edges[1:])):
                overlap = max(0., min(right, end) - max(left, start))
                if not overlap:
                    continue
                column = scores[:, frame]
                maximum = max(column)
                maximizing_labels = {index for index, score in enumerate(column) if maximum - score <= 1e-12}
                quality_margin = column[target] - column[(target + 12) % 24]
                competitor_margin = column[target] - max(score for index, score in enumerate(column) if index != target)
                for decoder, prediction in predictions.items():
                    row = totals.setdefault((decoder, quality, region), dict.fromkeys(study.FIELDS, 0.))
                    chosen = prediction[frame]
                    same_root = chosen < 24 and chosen % 12 == target % 12
                    values = dict(
                        scoreable_seconds=1, correct_seconds=chosen == target,
                        root_error_seconds=not same_root,
                        quality_error_seconds=same_root and chosen != target,
                        chord_to_n_seconds=chosen == 24,
                        quality_margin_sum=quality_margin,
                        competitor_margin_sum=competitor_margin,
                        negative_quality_margin_seconds=quality_margin < -1e-12,
                        top_tie_seconds=len(maximizing_labels) > 1,
                        reference_in_maximizers_seconds=target in maximizing_labels,
                    )
                    for field, value in values.items():
                        row[field] += overlap * value
    return totals


@pytest.fixture
def metric_case():
    feature = {"times": np.array([0., .4, 1.1, 1.9, 2.7]), "duration": 3.4}
    reference = [(0., .65, "C:maj"), (.65, 1.4, "C:min"),
                 (1.6, 2.05, "G:maj"), (2.05, 3.4, "G:min")]
    chroma = np.column_stack([
        ideal_vector(0, "maj", 1, 0), ideal_vector(0, "min", .25, 1),
        np.zeros(12), ideal_vector(7, "maj", .5, 1), ideal_vector(7, "min", 1, 0),
    ])
    predictions = {"first": np.array([0, 12, 24, 7, 9]), "second": np.array([12, 3, 0, 19, 19])}
    return feature, reference, chroma, predictions, .2


@pytest.mark.parametrize("mode", ["triad", "pooled"])
def test_native_score_statistics_match_independent_interval_integration(metric_case, mode):
    feature, reference, chroma, predictions, guard = metric_case
    scores = pooled_scores(chroma, mode=mode)
    expected = explicit_statistics(feature, reference, predictions, scores, guard)
    actual = study.statistics(feature, reference, predictions, scores, guard)
    assert len(actual) == len(expected) == 8
    for row in actual:
        key = row["decoder"], row["reference_quality"], row["region"]
        for field in study.FIELDS:
            assert row[field] == pytest.approx(expected[key][field], abs=1e-12), (key, field)
        assert row["correct_seconds"] + row["root_error_seconds"] + row["quality_error_seconds"] == pytest.approx(
            row["scoreable_seconds"]
        )
        assert row["chord_to_n_seconds"] <= row["root_error_seconds"] + 1e-12


def test_triad_statistics_reproduce_the_existing_independent_evaluator(metric_case):
    feature, reference, chroma, predictions, guard = metric_case
    original = frame_statistics(feature["times"], chroma, predictions, reference, feature["duration"], interior_margin=guard)
    lookup = {(row["decoder"], row["reference_quality"], row["region"]): row for row in original}
    names = {"quality_margin_sum": "margin_sum", "quality_error_seconds": "same_root_wrong_quality_seconds",
             "negative_quality_margin_seconds": "negative_margin_seconds"}
    for row in study.statistics(feature, reference, predictions, pooled_scores(chroma, mode="triad"), guard):
        other = lookup[row["decoder"], row["reference_quality"], row["region"]]
        for field in study.FIELDS:
            if field != "competitor_margin_sum":
                assert row[field] == pytest.approx(other[names.get(field, field)], abs=1e-12)


def test_statistics_uses_supplied_pooled_emissions_for_margins_and_ties():
    feature = {"times": np.array([.5]), "duration": 1.}
    reference = [(0., 1., "C:min")]
    chroma = ideal_vector(0, "min", 1, 1)[:, None]
    predictions = {"raw": np.array([12])}
    by_mode = {mode: study.statistics(feature, reference, predictions, pooled_scores(chroma, mode=mode), 0.)[0]
               for mode in study.MODES}
    assert by_mode["triad"]["top_tie_seconds"] == 1
    assert by_mode["triad"]["competitor_margin_sum"] == pytest.approx(0, abs=1e-12)
    assert by_mode["pooled"]["top_tie_seconds"] == 0
    assert by_mode["pooled"]["competitor_margin_sum"] > 0
    assert by_mode["pooled"]["quality_margin_sum"] != pytest.approx(by_mode["triad"]["quality_margin_sum"])


def test_aggregate_totals_conserve_errors_and_weight_rates_by_duration(metric_case):
    feature, reference, chroma, predictions, guard = metric_case
    rows = study.statistics(feature, reference, predictions, pooled_scores(chroma), guard)
    summaries = study.summarize(rows, ("decoder", "region"))
    assert len(summaries) == 4
    for summary in summaries:
        group = [row for row in rows if row["decoder"] == summary["decoder"] and row["region"] == summary["region"]]
        for field in study.FIELDS:
            assert summary[field] == pytest.approx(sum(row[field] for row in group), abs=1e-12)
        assert summary["chord_accuracy"] + summary["root_error_rate"] + summary["quality_error_rate"] == pytest.approx(1)
        assert summary["chord_accuracy"] == pytest.approx(
            sum(row["correct_seconds"] for row in group) / sum(row["scoreable_seconds"] for row in group)
        )
        assert summary["scoreable_seconds"] == pytest.approx(3.2 if summary["region"] == "all" else 1.6)


def test_reference_events_shorter_than_twice_guard_have_no_interior_duration():
    feature = {"times": np.array([.1]), "duration": .2}
    rows = study.statistics(feature, [(0., .2, "C:maj")], {"raw": np.array([0])}, np.zeros((24, 1)), .1)
    assert len(rows) == 1
    assert rows[0]["region"] == "all"
    assert rows[0]["scoreable_seconds"] == pytest.approx(.2)


@pytest.fixture
def selected_study(tmp_path, design):
    design = dict(design, penalties=[0., .5, 1.])
    candidates = [dict(mode=mode, penalty=penalty, correct_seconds=correct, scoreable_seconds=8.)
                  for mode, correct_values in (("triad", (6., 7., 7. + 4e-12)), ("pooled", (7., 6., 5.)))
                  for penalty, correct in zip(design["penalties"], correct_values)]
    controlled.save_json(tmp_path / "protocol.json", {"fixture": "protected development selection"})
    controlled.save_csv(tmp_path / "development_candidates.csv", candidates)
    controlled.save_csv(tmp_path / "development_per_sequence.csv", [dict(sequence="fixture", **row) for row in candidates])
    controlled.save_json(tmp_path / "selection.json", dict(
        penalties={"triad": .5, "pooled": 0.}, candidates=candidates,
        protocol_sha256=controlled.sha256(tmp_path / "protocol.json"),
        inputs={name: controlled.sha256(tmp_path / name)
                for name in ("development_candidates.csv", "development_per_sequence.csv")},
    ))
    return tmp_path, design, candidates


def rewrite_candidates_with_hash(output, candidates):
    """Keep test evidence internally hashed while exercising content checks."""
    controlled.save_csv(output / "development_candidates.csv", candidates)
    selection = controlled.read_json(output / "selection.json")
    selection["inputs"]["development_candidates.csv"] = controlled.sha256(output / "development_candidates.csv")
    controlled.save_json(output / "selection.json", selection)


def test_selection_uses_hashed_grid_and_smaller_penalty_within_tolerance(selected_study):
    output, design, _ = selected_study
    assert study.verified_selection(output, design)["penalties"] == {"triad": .5, "pooled": 0.}


@pytest.mark.parametrize("filename", ["development_candidates.csv", "development_per_sequence.csv"])
def test_selection_rejects_corrupted_development_file(selected_study, filename):
    output, design, _ = selected_study
    path = output / filename
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="Development evidence changed"):
        study.verified_selection(output, design)


@pytest.mark.parametrize("filename", ["development_candidates.csv", "development_per_sequence.csv"])
def test_selection_requires_hashes_for_both_development_files(selected_study, filename):
    output, design, _ = selected_study
    selection = controlled.read_json(output / "selection.json")
    del selection["inputs"][filename]
    controlled.save_json(output / "selection.json", selection)
    with pytest.raises(ValueError):
        study.verified_selection(output, design)


def test_selection_rejects_different_protocol(selected_study):
    output, design, _ = selected_study
    controlled.save_json(output / "protocol.json", {"fixture": "another protocol"})
    with pytest.raises(ValueError, match="another protocol"):
        study.verified_selection(output, design)


@pytest.mark.parametrize("change", ["missing", "duplicate", "unknown_mode", "off_grid"])
def test_selection_rejects_incomplete_or_changed_candidate_grid(selected_study, change):
    output, design, candidates = selected_study
    if change == "missing":
        candidates.pop()
    elif change == "duplicate":
        candidates[-1] = dict(candidates[0])
    elif change == "unknown_mode":
        candidates[-1]["mode"] = "other"
    else:
        candidates[-1]["penalty"] = .75
    rewrite_candidates_with_hash(output, candidates)
    with pytest.raises(ValueError, match="complete fixed grid"):
        study.verified_selection(output, design)


@pytest.mark.parametrize("correct,duration", [(1., 0.), (1., -1.), (-1., 8.), (9., 8.),
                                              (np.nan, 8.), (np.inf, 8.), (1., np.nan), (1., np.inf)])
def test_selection_rejects_invalid_candidate_durations(selected_study, correct, duration):
    output, design, candidates = selected_study
    candidates[0].update(correct_seconds=correct, scoreable_seconds=duration)
    rewrite_candidates_with_hash(output, candidates)
    with pytest.raises(ValueError, match="Invalid development durations"):
        study.verified_selection(output, design)


@pytest.mark.parametrize("mode", study.MODES)
def test_selection_rejects_penalty_changed_away_from_csv_optimum(selected_study, mode):
    output, design, _ = selected_study
    selection = controlled.read_json(output / "selection.json")
    selection["penalties"][mode] = 1.
    controlled.save_json(output / "selection.json", selection)
    with pytest.raises(ValueError, match="development optimum"):
        study.verified_selection(output, design)


def test_selection_does_not_trust_the_embedded_candidate_copy(selected_study):
    output, design, _ = selected_study
    selection = controlled.read_json(output / "selection.json")
    for candidate in selection["candidates"]:
        candidate["correct_seconds"] = 8. if candidate["penalty"] == 1. else 0.
    controlled.save_json(output / "selection.json", selection)
    assert study.verified_selection(output, design)["penalties"] == {"triad": .5, "pooled": 0.}
    selection["penalties"] = {"triad": 1., "pooled": 1.}
    controlled.save_json(output / "selection.json", selection)
    with pytest.raises(ValueError, match="development optimum"):
        study.verified_selection(output, design)


def test_selection_rechecks_optimum_when_candidate_values_and_hash_are_changed(selected_study):
    output, design, candidates = selected_study
    candidates[0]["correct_seconds"] = 8.
    rewrite_candidates_with_hash(output, candidates)
    with pytest.raises(ValueError, match="development optimum"):
        study.verified_selection(output, design)
