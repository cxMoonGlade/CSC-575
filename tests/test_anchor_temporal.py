"""Synthetic acoustic geometry and provenance tests; no exposed audio is read."""
import copy
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="module")
def module():
    path = Path(__file__).resolve().parents[1] / "docs/research/whole_change_2026-12-08/anchor_temporal.py"
    spec = importlib.util.spec_from_file_location("anchor_temporal_core_test", path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def test_exact_intersections_include_zero_frame_weight(module):
    # Frame cells are [0,.5), [.5,1.5), [1.5,2). The first event
    # receives .25*[1,0] + 1*[0,1] + .25*[0,0], divided by 1.5.
    vectors, coverage, reasons = module.pool_cells([0, 1, 2], [[1, 0], [0, 1], [0, 0]], [.25, 1.75], 2)
    np.testing.assert_allclose(vectors[0], np.array([.25, 1]) / np.hypot(.25, 1))
    np.testing.assert_array_equal(vectors[1], [0, 0])
    assert coverage[0]["total_weight_seconds"] == 1.5
    assert coverage[0]["retained_weight_seconds"] == 1.5
    assert coverage[0]["zero_frame_weight_fraction"] == pytest.approx(1 / 6)
    assert coverage[1]["zero_frame_weight_fraction"] == 1
    assert reasons == [None, "zero_mean"]


def test_internal_support_is_geometric_and_keeps_zero_frames(module):
    # Only the middle nominal window [.5,1.5) is fully inside [.5,1.5).
    starts = [.5, 1.5]
    q, coverage, reasons = module.pool_cells([0, 1, 2], [[1, 0], [0, 0], [0, 1]], starts, 2,
                                            internal=True, half_window=.5)
    assert reasons == ["zero_mean", "empty_internal_support"]
    assert coverage[0]["frame_count"] == 1
    assert coverage[0]["retained_weight_seconds"] == 1
    assert coverage[0]["zero_frame_weight_fraction"] == 1
    assert coverage[1]["retained_fraction"] == 0
    assert coverage[1]["zero_frame_weight_fraction"] is None
    np.testing.assert_array_equal(q, np.zeros((2, 2)))
    for offset, retained in ((.5e-12, True), (2e-12, False)):
        _, values, _ = module.pool_cells([0, 1, 2], [[1, 0]] * 3, [.5 + offset, 1.5], 2,
                                         internal=True, half_window=.5)
        assert bool(values[0]["retained_weight_seconds"]) == retained


def test_internal_denominator_and_crossing_support_fraction(module):
    q, c, r = module.pool_cells([0, 1, 2, 3], [[1, 0], [1, 0], [0, 1], [0, 1]], [.2, 2.2], 3,
                                internal=True, half_window=.5)
    # Centre 1 is internal; centre 0 and centre 2 cross the first event.
    np.testing.assert_array_equal(q[0], [1, 0])
    assert c[0]["retained_weight_seconds"] == 1
    assert c[0]["retained_fraction"] == .5
    assert c[0]["nominal_crossing_weight_fraction"] == pytest.approx(.5)
    assert r[0] is None


def test_saved_float32_precision_defines_distances(module, tmp_path):
    q = module.normalize_rows(np.array([[.123456789, .987654321], [.731234567, .253456789]]))[0]
    target = tmp_path / "vectors.npz"
    np.savez_compressed(target, raw=q.astype(np.float32))
    with np.load(target) as saved:
        actual, rank, reason = module.distances(saved["raw"], [None, None])
        x, y = saved["raw"].astype(np.float64)
    expected = 1 - np.dot(x, y) / np.linalg.norm(x) / np.linalg.norm(y)
    assert actual[0] == pytest.approx(expected, abs=1e-15)
    assert abs(actual[0] - module.distances(q, [None, None])[0][0]) > 1e-10
    assert rank.tolist() == [.5] and reason == [None]


def test_zero_cells_and_missing_support_do_not_enter_ranks(module):
    values, rank, reason = module.distances([[1., 0], [0., 0], [0., 1], [1., 0]], [None, "zero_mean", None, None])
    assert np.isnan(values[:2]).all() and values[2] == 1
    assert np.isnan(rank[:2]).all() and rank[2] == .5
    assert reason == ["right:zero_mean", "left:zero_mean", None]
    with pytest.raises(ValueError, match="Nonfinite"):
        module.distances([[1., np.inf]], [None])


def test_exact_midrank_ties_and_pairwise_reranking(module):
    np.testing.assert_allclose(module.midranks([2., 1., 2., np.nan, 4.]), [.5, .125, .5, np.nan, .875], equal_nan=True)
    result = module.paired_spearman([0., .2, .8, np.nan], [.9, np.nan, .1, 0.])
    assert result["finite_pairs"] == 2 and result["missing_pairs"] == 2
    assert result["correlation"] == pytest.approx(-1)
    assert result["coverage"] == .5
    assert module.paired_spearman([1], [2])["reason"] == "fewer_than_two_finite_pairs"
    assert module.paired_spearman([1, 1], [2, 3])["reason"] == "zero_variance"
    assert module.paired_spearman([], [])["coverage"] is None
    with pytest.raises(ValueError, match="identical"):
        module.paired_spearman([1], [2, 3])


def test_geometry_keeps_every_original_internal_edge_and_prefix(module):
    result = module.geometry([.2, .5, 1., 1.5, 2.], np.array([0, 0, 1, 0, 0]), 3.)
    assert result["prefix_seconds"] == .2
    assert [r["internal_edges"] for r in result["runs"]] == [[0], [], [3]]
    assert [r["start_edge"] for r in result["runs"]] == [None, 1, 2]
    assert [r["end_edge"] for r in result["runs"]] == [1, 2, None]
    assert len(result["abas"]) == 1 and result["abas"][0]["run_index"] == 1
    np.testing.assert_array_equal(result["cell_run_index"], [0, 0, 1, 2, 2])
    empty = module.geometry([], np.array([], dtype=int), 3)
    assert empty["runs"] == empty["abas"] == [] and empty["prefix_seconds"] == 3
    with pytest.raises(ValueError):
        module.geometry([0, 1, 1], np.array([0, 1, 0]), 3)
    with pytest.raises(ValueError):
        module.frame_edges([0, 1], np.nan)


def test_absent_run_endpoints_remain_explicit(module):
    geometry = module.geometry([0, 1, 2], np.array([0, 1, 0]), 3)
    rows = module.endpoint_signals(geometry, {"raw_full": {"distance": [0.2, 0.8], "rank": [.25, .75], "reason": [None, None]}})
    assert rows[0]["endpoint_signals"]["raw_full"]["start"]["reason"] == "absent_adjacent_cell"
    assert rows[1]["endpoint_signals"]["raw_full"]["end"]["distance"] == .8
    assert rows[-1]["endpoint_signals"]["raw_full"]["end"]["distance"] is None


def record(ident, dataset="klangio", channel="phone", duration=2.):
    return {"id": ident, "audio": ident + ".wav", "audio_sha256": ident, "dataset": dataset,
            "channel": channel, "population": "synthetic", "source_group": "same", "duration": duration}


def test_pairing_rejects_duration_mismatch_and_does_not_pair_idmt(module):
    pair = [record("phone"), record("line", channel="line")]
    module.validate_records(pair, expected=False)
    assert pair[0]["counterpart_id"] == "line"
    wrong = copy.deepcopy(pair)
    wrong[1]["duration"] += 1e-6
    with pytest.raises(ValueError, match="same-duration"):
        module.validate_records(wrong, expected=False)
    idmt = [record("slow", dataset="idmt"), record("fast", dataset="idmt", duration=1)]
    module.validate_records(idmt, expected=False)
    assert all(r["counterpart_id"] is None for r in idmt)
    with pytest.raises(ValueError, match="Duplicate"):
        module.validate_records(pair + pair[:1], expected=False)


def feature_archive(module, base, chroma=None):
    base.mkdir(parents=True)
    path = base / "features.npz"
    values = {"times": np.array([0, .5, 1., 1.5, 2.]), "duration": np.array(2.), "tuning": np.array(0.),
              "rms": np.zeros(5), "chroma": np.tile(np.eye(12)[:, 0, None], (1, 5)) if chroma is None else chroma}
    np.savez_compressed(path, **values)
    metadata = {"archive_sha256": module.digest(path), "specification": {"audio_sha256": "audio", "config": module.FEATURE_CONFIG}}
    (base / "metadata.json").write_text(json.dumps(metadata))
    return path, values


def test_duplicate_cache_aliases_require_equal_arrays_not_equal_archives(module, tmp_path, monkeypatch):
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(module, "CACHE_ROOTS", ("cache",))
    path, values = feature_archive(module, tmp_path / "cache/z")
    feature_archive(module, tmp_path / "cache/a")
    rows = [{"id": "a", "audio_sha256": "audio", "duration": 2.}]
    module.projection_aliases(rows, module.Ledger())
    assert rows[0]["projection"] == "cache/a/features.npz" and len(rows[0]["projection_aliases"]) == 2
    values["chroma"][0, 0] = .5
    np.savez_compressed(path, **values)
    metadata = json.loads(path.with_name("metadata.json").read_text())
    metadata["archive_sha256"] = module.digest(path)
    path.with_name("metadata.json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="caches disagree"):
        module.projection_aliases(rows, module.Ledger())


def test_projection_reconstruction_has_only_fixed_absolute_tolerance(module):
    from chordrec.complement_decode import projection_cells
    feature = {"times": np.array([0., 1., 2.]), "duration": 2., "chroma": np.eye(12)[:, [0, 4, 7]]}
    saved = projection_cells(feature, np.array([.1, 1.2]))
    assert module.verify_projection(feature, [.1, 1.2], saved)["exact_equal"]
    tiny = saved.copy()
    tiny[0, 0] += 5e-13
    result = module.verify_projection(feature, [.1, 1.2], tiny)
    assert not result["exact_equal"] and result["rtol"] == 0 and result["atol"] == 1e-12
    tiny[0, 0] += 2e-12
    with pytest.raises(ValueError, match="does not reproduce"):
        module.verify_projection(feature, [.1, 1.2], tiny)


def test_hash_ledger_rejects_changed_previously_bound_bytes(module, tmp_path):
    path = tmp_path / "historical.npz"
    path.write_bytes(b"old artifact")
    old = module.digest(path)
    ledger = module.Ledger()
    ledger.track(path, old)
    path.write_bytes(b"new artifact")
    with pytest.raises(ValueError, match="hash changed"):
        ledger.track(path, old)


def test_quantiles_retain_missing_and_empty_denominators(module):
    assert module.quantiles([None, np.nan]) == {"total": 2, "finite": 0, "missing": 2, "q1": None, "median": None, "q3": None}
    assert module.quantiles([])["total"] == 0
    assert module.quantiles([1, 2, 8, None])["q1"] == 1.5


def test_raw_extractor_on_synthetic_tone_and_cancelling_stereo(module, tmp_path):
    import soundfile as sf
    native = 44100
    t = np.arange(native) / native
    tone = np.sin(2 * np.pi * (37 * module.SR / module.FFT) * t).astype(np.float32)
    mono, stereo = tmp_path / "tone.wav", tmp_path / "cancel.wav"
    sf.write(mono, tone, native, subtype="FLOAT")
    sf.write(stereo, np.c_[tone, -tone], native, subtype="FLOAT")
    times, frames, costs = module.extract_raw(mono, 1.)
    assert frames.shape == (len(times), 754)
    np.testing.assert_array_equal(times, np.arange(len(times)) * 512 / 22050)
    assert np.argmax(frames[len(frames) // 2]) == 37 - 25
    np.testing.assert_allclose(np.linalg.norm(frames, axis=1), 1.)
    assert all(value >= 0 for value in costs.values())
    other_times, zero, _ = module.extract_raw(stereo, 1.)
    np.testing.assert_array_equal(other_times, times)
    assert not zero.any()  # Channel averaging precedes magnitude extraction.
    with pytest.raises(ValueError, match="duration"):
        module.extract_raw(mono, .999)


def test_observation_barrier_rejects_partial_or_mutated_outputs(module, tmp_path, monkeypatch):
    monkeypatch.setattr(module, "ROOT", tmp_path)
    study = tmp_path / "study"
    study.mkdir()
    with pytest.raises(FileNotFoundError):
        module.require_acoustic_complete(study)
    records = [record("phone"), record("line", channel="line")]
    module.validate_records(records, expected=False)
    for i, row in enumerate(records):
        path, _ = feature_archive(module, tmp_path / f"features/{row['id']}")
        row["projection"] = str(path)
        grid = tmp_path / f"{row['id']}.npz"
        np.savez_compressed(grid, times=np.array([.2, .6, 1.3]) if i == 0 else np.array([.1, .9, 1.2, 1.8]),
                            path=np.array([0, 1, 0]) if i == 0 else np.array([0, 0, 1, 0]))
        row["grid"] = str(grid)
    counts = {"files": 2, "grids": 4, "cells": 14, "edges": 10, "own_cells": 7, "own_edges": 5}
    manifest = {"records": records, "counts": counts}
    (study / "manifest.json").write_text(json.dumps(manifest))
    (study / "freeze.json").write_text("{}")
    calls = []
    def extract(path, duration):
        calls.append(str(path))
        assert duration == 2
        return np.array([0, .5, 1., 1.5, 2.]), np.array([[1., 0], [1., 0], [0, 1.], [0, 1.], [0, 0.]]), {}
    def checking(path, evaluation=False):
        assert not evaluation, "Acoustic stage must never request reference inputs"
        return manifest, {}
    monkeypatch.setattr(module, "extract_raw", extract)
    monkeypatch.setattr(module, "check", checking)
    assert module.observe(study) == counts
    assert len(calls) == 2  # Each recording is extracted once for both grids.
    complete = module.require_acoustic_complete(study)
    assert complete["counts"] == counts
    for row in complete["grids"]:
        with np.load(tmp_path / row["vectors"]) as arrays:
            assert arrays["raw_full"].dtype == np.float32
            assert arrays["projected_internal"].dtype == np.float64
        values = json.loads((tmp_path / row["metadata"]).read_text())
        assert values["own_grid"] == (row["grid_id"] == row["measured_audio_id"])
        assert len(values["edge_times"]) == row["edges"]
    changed = tmp_path / complete["grids"][0]["metadata"]
    changed.write_text(changed.read_text() + " ")
    with pytest.raises(ValueError, match="changed before annotation"):
        module.require_acoustic_complete(study)
    with pytest.raises(FileExistsError):
        module.observe(study)
