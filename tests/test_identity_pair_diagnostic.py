"""Synthetic ordered-pair identities, numerical ties and staged data flow."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="module")
def module():
    path = Path(__file__).resolve().parents[1] / "docs/research/whole_change_2026-12-08/identity_pair_diagnostic.py"
    spec = importlib.util.spec_from_file_location("identity_pair_test", path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def test_Q_matches_full_residual_and_R_forward_minus_reverse(module):
    rng = np.random.default_rng(47)
    chroma = rng.random((5, 12))
    chroma /= np.linalg.norm(chroma, axis=1)[:, None]
    templates = module.chord_templates()
    projection = chroma @ templates.T
    neural = rng.random((5, 24))
    result = module.pair_scores(neural, projection)
    difference = templates[None, :, :] - templates[:, None, :]
    for j in range(4):
        delta = chroma[j + 1] - chroma[j]
        direct = -np.sum((delta - difference) ** 2, axis=2) + np.sum(delta ** 2)
        np.testing.assert_allclose(result["Q"][j], direct, atol=1e-15, rtol=0)
        np.testing.assert_allclose(result["R"][j], result["S"][j] - result["S"][j].T, atol=1e-15, rtol=0)
        assert result["N"][j, 2, 8] == neural[j, 2] + neural[j + 1, 8]
    assert np.all(result["Q"][:, np.arange(24), np.arange(24)] == 0)


def test_integer_difference_classes_and_ideal_top_sets(module):
    geometry = module.template_geometry()
    counts = sorted(len(g["pairs"]) for g in geometry["groups"])
    assert len(counts) == 505
    assert counts.count(1) == 456 and counts.count(2) == 48 and counts.count(24) == 1
    t = module.chord_templates()
    result = module.pair_scores(np.zeros((2, 24)), np.stack([t[0], t[5]]) @ t.T)
    old, old_mask = module.score_summary(result["R"][0])
    new, new_mask = module.score_summary(result["Q"][0])
    assert set(map(tuple, np.argwhere(old_mask))) == {(0, 5), (0, 14), (16, 5), (16, 14)}
    assert new["top_size"] == 1 and new_mask[0, 5]
    assert module.rank_pair(result["Q"][0], [0, 5])["unique_correct"]
    assert not module.rank_pair(result["R"][0], [0, 5])["unique_correct"]


def test_alias_c_major_to_c_minor_and_e_major_to_g_sharp_minor(module):
    t = module.chord_templates()
    g = module.template_geometry()
    assert g["pair_to_group"][0, 12] == g["pair_to_group"][4, 20]
    scores = module.pair_scores(np.zeros((2, 24)), np.stack([t[0], t[12]]) @ t.T)
    assert max(module.alias_spreads(scores, g["groups"]).values()) < module.EPS
    summary, mask = module.score_summary(scores["Q"][0])
    assert summary["top_size"] == 2
    assert set(map(tuple, np.argwhere(mask))) == {(0, 12), (4, 20)}
    for pair in ([0, 12], [4, 20]):
        rank = module.rank_pair(scores["Q"][0], pair)
        assert rank["best_rank"] == 1 and rank["worst_rank"] == 2 and not rank["unique_correct"]
    scores["Q"][0, 0, 12] += 2 * module.EPS
    with pytest.raises(ValueError, match="Structurally identical"):
        module.alias_spreads(scores, g["groups"])


def test_all_ideal_differences_at_fixed_quarter_and_three_quarter_strength(module):
    t = module.chord_templates()
    g = module.template_geometry()
    # The same fixed Q is evaluated; this is a semantic test, not a scale search.
    for a in range(24):
        for b in range(24):
            if a == b:
                continue
            true_difference = g["pair_to_group"][a, b]
            for alpha in (.25, .75):
                means = np.stack([t[a], (1 - alpha) * t[a] + alpha * t[b]])
                q = module.pair_scores(np.zeros((2, 24)), means @ t.T)["Q"][0]
                _, top = module.score_summary(q)
                expected = module.STAY if alpha == .25 else g["pair_to_group"] == true_difference
                np.testing.assert_array_equal(top, expected)


def test_all_stays_are_ambiguous_and_R_allowance_is_algebraic(module):
    scores = module.pair_scores(np.zeros((2, 24)), np.zeros((2, 24)))
    r, _ = module.score_summary(scores["R"][0])
    q, _ = module.score_summary(scores["Q"][0])
    assert (r["top_size"], r["preference"]) == (576, "tie")
    assert (q["top_size"], q["preference"]) == (24, "strict_stay")
    rank = module.rank_pair(scores["Q"][0], [5, 5])
    assert rank["target_in_top"] and not rank["unique_correct"]
    assert (rank["best_rank"], rank["worst_rank"]) == (1, 24)
    distinct = module.pair_scores(np.zeros((2, 24)), np.stack([np.zeros(24), np.arange(24.)]))["R"][0]
    assert np.count_nonzero(distinct[~module.STAY] > module.EPS) == 276
    assert np.all(np.diag(distinct) == 0)


def test_numerical_tie_bounds_and_change_stay_preference(module):
    scores = np.full((24, 24), -3.)
    scores[0, 0] = 0
    scores[0, 1] = .5 * module.EPS
    summary, top = module.score_summary(scores)
    assert summary["preference"] == "tie" and summary["top_size"] == 2
    np.testing.assert_array_equal(np.argwhere(top), [[0, 0], [0, 1]])
    rank = module.rank_pair(scores, [0, 0])
    assert (rank["best_rank"], rank["worst_rank"]) == (1, 2)
    scores[0, 1] = 2 * module.EPS
    assert module.score_summary(scores)[0]["preference"] == "strict_change"
    assert module.rank_pair(scores, [0, 0])["best_rank"] == 2
    assert module.rank_pair(scores, None)["best_rank"] is None


def annotation(times, path, *, zero=False):
    return {"id": "zero" if zero else "toy", "population": "synthetic", "source_group": "piece", "old_isolated_actions": [],
        "reference_attachment": {"normalized_reference": [] if zero else [[0., 1., "C:maj"], [1., 3., "F:maj"]],
            "edge_categories": ["outside_reference", "outside_reference"] if zero else ["matched_reference_change", "stable_interior"],
            "edge_reference_times": [None, None] if zero else [1., None], "zero_reference_support": zero,
            "reference_changes": [] if zero else [{"reference_id": [1., "C:maj", "F:maj"], "matched_event_edge_index": 0,
                "matched_event_time": float(times[1]), "original_labelled_identity_matched": False, "original_timing_identity_matched": False}]}}


def test_reference_attachment_preserves_internal_match_and_pool_contamination(module):
    times, path = np.array([0., .95, 2.]), np.array([0, 0, 5])
    saved = annotation(times, path)
    rows, _ = module.edge_targets(saved, times, path, 3.)
    assert rows[0]["original_edge_type"] == "internal" and rows[0]["target_pair"] == [0, 5]
    assert rows[0]["original_timing_identity_matched"] is False
    assert rows[0]["right_cell"]["target_label_seconds"] == 1.
    assert rows[0]["right_cell"]["target_label_fraction"] == pytest.approx(1 / 1.05)
    assert rows[0]["right_cell"]["scoreable_fraction"] == 1.
    assert rows[1]["target_pair"] == [5, 5] and rows[1]["original_edge_type"] == "run_boundary"
    unsupported = annotation(times, path, zero=True)
    unknown, _ = module.edge_targets(unsupported, times, path, 3.)
    assert all(row["target_pair"] is None for row in unknown)
    assert all(row["right_cell"]["scoreable_fraction"] == 0 for row in unknown)
    assert all(row["right_cell"]["target_label_fraction"] is None for row in unknown)


def test_unmatched_near_boundary_has_no_invented_target(module):
    times, path = np.array([0., 1.05, 2.]), np.array([0, 0, 5])
    saved = annotation(times, path)
    saved["reference_attachment"]["reference_changes"] = []
    saved["reference_attachment"]["edge_categories"][0] = "unmatched_nonstable"
    saved["reference_attachment"]["edge_reference_times"][0] = None
    rows, _ = module.edge_targets(saved, times, path, 3.)
    assert rows[0]["target_pair"] is None and rows[0]["left_cell"]["scoreable_fraction"] == 1
    assert rows[1]["target_pair"] == [5, 5]


def test_invalid_evidence_and_reference_mismatch_stop(module, tmp_path):
    with pytest.raises(ValueError, match="finite"):
        module.pair_scores(np.full((2, 24), np.nan), np.zeros((2, 24)))
    for n in (0, 1):
        result = module.pair_scores(np.zeros((n, 24)), np.zeros((n, 24)))
        assert all(matrix.shape == (0, 24, 24) for matrix in result.values())
    times, path = np.array([0., 1., 2.]), np.array([0, 0, 5])
    saved = annotation(times, path)
    saved["reference_attachment"]["reference_changes"][0]["matched_event_time"] = 1.01
    with pytest.raises(ValueError, match="matching disagrees"):
        module.edge_targets(saved, times, path, 3.)
    evidence = tmp_path / "bad.npz"
    np.savez_compressed(evidence, times=times, path_joint_model=path, neural=np.zeros((3, 24)), projection=np.zeros((3, 24)))
    with pytest.raises(ValueError, match="argmax"):
        module.read_evidence(evidence, 3.)


def synthetic_study(module, tmp_path):
    study = tmp_path / "study"
    study.mkdir()
    records, evidence_hashes, annotation_hashes = [], {}, {}
    templates = module.chord_templates()
    for zero in (False, True):
        ident = "zero" if zero else "toy"
        times = np.array([.25, 1., 2.]) if zero else np.array([0., 1., 2.])
        path = np.array([0, 0, 0]) if zero else np.array([0, 0, 5])
        neural = np.eye(24)[path]
        projection = templates[[0, 0, 0] if zero else [0, 5, 5]] @ templates.T
        evidence, annotations = tmp_path / f"{ident}.npz", tmp_path / f"{ident}.json"
        np.savez_compressed(evidence, times=times, neural=neural, projection=projection, path_joint_model=path)
        annotations.write_text(json.dumps(annotation(times, path, zero=zero)))
        evidence_hashes[str(evidence)] = module.digest(evidence)
        annotation_hashes[str(annotations)] = module.digest(annotations)
        records.append({"id": ident, "population": "synthetic", "source_group": "piece", "duration": 3.,
                        "evidence": str(evidence), "annotation": str(annotations), "annotation_sha256": module.digest(annotations), "event_count": len(times)})
    manifest = {"records": records, "counts": {"records": 2, "events": 6, "edges": 4}, "zero_support_records": 1,
                "expected_old_action_cases": 0}
    module.save(study / "manifest.json", manifest)
    module.save(study / "template_geometry.json", module.template_geometry())
    module.save(study / "freeze.json", {"schema": "identity_pair_freeze_v1", "sources": {}, "versions": {},
                "inputs": {str(study / name): module.digest(study / name) for name in ("manifest.json", "template_geometry.json")},
                "evidence_inputs": evidence_hashes, "annotation_inputs": annotation_hashes})
    return study, records


def test_complete_synthetic_stages_never_load_targets_before_marker(module, tmp_path, monkeypatch):
    monkeypatch.setattr(module, "ROOT", tmp_path)
    study, records = synthetic_study(module, tmp_path)
    read = module.read_json
    annotation_paths = {Path(r["annotation"]) for r in records}
    reads = []
    def guarded(path):
        if Path(path) in annotation_paths:
            assert (study / "observation_complete.json").exists()
            reads.append(str(path))
        return read(path)
    monkeypatch.setattr(module, "read_json", guarded)
    with pytest.raises(FileNotFoundError):
        module.annotate(study)
    assert reads == [] and not (study / "annotations").exists()
    assert module.observe(study) == {"records": 2, "events": 6, "edges": 4}
    assert reads == []
    complete = module.completed_observations(study)
    assert len(complete["records"]) == 2
    counts = module.annotate(study)
    assert counts["target_known"] == counts["target_missing"] == 2
    assert counts["zero_support_records"] == 1 and counts["old_action_cases"] == 0
    rows = read(study / "annotations/records/toy.json")["edges"]
    assert rows[0]["scores"]["Q"]["unique_correct"]
    assert rows[0]["scores"]["R"]["target_in_top"] and not rows[0]["scores"]["R"]["unique_correct"]
    assert rows[1]["scores"]["Q"]["top_size"] == 24 and not rows[1]["scores"]["Q"]["unique_correct"]
    summary = read(study / "annotations/summaries.json")
    cells = [r for r in summary if r["scope"] == "population"]
    assert len(cells) == 8 and sum(r["total"] for r in cells) == 4
    empty = next(r for r in cells if r["total"] == 0)
    assert empty["scores"]["Q"]["best_rank"]["median"] is None
    assert empty["scores"]["Q"]["top_set_coverage_fraction"] is None
    with pytest.raises(FileExistsError):
        module.observe(study)


def test_observation_barrier_rejects_changed_artifact_or_annotation(module, tmp_path, monkeypatch):
    monkeypatch.setattr(module, "ROOT", tmp_path)
    study, records = synthetic_study(module, tmp_path)
    module.observe(study)
    path = Path(records[0]["annotation"])
    path.write_text(path.read_text() + " ")
    with pytest.raises(ValueError, match="Previously bound input"):
        module.annotate(study)
    assert not (study / "annotations").exists()
    observed = study / "observations/toy/edges.json"
    observed.write_text(observed.read_text() + " ")
    with pytest.raises(ValueError, match="Previously bound input"):
        module.completed_observations(study)


def test_completion_index_rejects_duplicate_wrong_counts_and_cross_record_paths(module, tmp_path, monkeypatch):
    import copy
    monkeypatch.setattr(module, "ROOT", tmp_path)
    study, _ = synthetic_study(module, tmp_path)
    module.observe(study)
    marker_path = study / "observation_complete.json"
    good = json.loads(marker_path.read_text())
    duplicate = copy.deepcopy(good)
    duplicate["records"].append(duplicate["records"][0])
    wrong_count = copy.deepcopy(good)
    wrong_count["records"][0]["events"] += 1
    wrong_count["records"][1]["events"] -= 1  # Totals alone still agree.
    wrong_path = copy.deepcopy(good)
    wrong_path["records"][0]["archive"] = wrong_path["records"][1]["archive"]
    for bad in (duplicate, wrong_count, wrong_path):
        marker_path.write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            module.completed_observations(study)
