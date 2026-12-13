"""Miniature workflow checks; no real records, features or fitted models are read."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

SOURCE = Path(__file__).resolve().parents[1] / "docs/research/whole_change_2026-12-08/action_evidence.py"
spec = importlib.util.spec_from_file_location("action_evidence_workflow", SOURCE)
study_code = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study_code)


@pytest.fixture
def miniature(tmp_path, monkeypatch):
    m = study_code
    monkeypatch.setattr(m, "relative", lambda p: str(Path(p).resolve().relative_to(tmp_path)))
    monkeypatch.setattr(m, "path_of", lambda p: (tmp_path / p).resolve())
    source = tmp_path / "bound_source.py"
    source.write_text("fixture_source = 1\n")
    monkeypatch.setattr(m, "source_paths", lambda prior: [source])
    records, cases, groups = [], [], {}
    inputs = m.core.Inputs()
    classes = ("isolated_strong", "preservation_failure")
    for i, dataset in enumerate(("klangio", "klangio", "idmt", "idmt", "klangio")):
        rid, group = f"record_{i}", f"{dataset}:group_{i}"
        states = np.array([0] if i == 4 else [0, 1, 0, 2, 0])
        times = np.arange(len(states)) * (.4 + .1 * i)
        duration = float((len(states)) * (.4 + .1 * i))
        e = .15 + np.eye(24)[states] * (.8 + .03 * i)
        p = .2 * np.eye(24)[states] + (.6 + .02 * i) * np.eye(24)[(states + 1) % 24]
        ends = np.r_[times[1:], duration]
        runs = [dict(run_index=j, lo=j, hi=j+1, state=int(s), start=float(times[j]),
                     end=float(ends[j]), event_count=1, projection_mean=p[j].tolist())
                for j, s in enumerate(states)]
        abas = [dict(run_index=j, a_state=0, b_state=int(states[j]), event_start=j,
                     event_end_exclusive=j+1, start=float(times[j]), end=float(times[j+1]))
                for j in (() if i == 4 else (1, 3))]
        observed = dict(events=[{} for _ in states], runs=runs, abas=abas, duration=duration)
        record = dict(id=rid, dataset=dataset, population=dataset, source_group=f"group_{i}",
                      fit_group=group, duration=duration, case_lo=len(cases),
                      original_runs=f"{rid}.json", observation_npz=f"{rid}.npz", action_targets=f"{rid}_targets.json")
        case_rows = m.case_metadata(record, observed)
        cases.extend(case_rows)
        record["case_hi"] = len(cases)
        actions = [{**c, "target_class": "remaining_neutral" if i == 3 else classes[j]}
                   for j, c in enumerate(case_rows)]
        m.save(tmp_path / record["original_runs"], observed)
        m.save_archive(tmp_path / record["observation_npz"], dict(times=times, a=states, E=e, P=p))
        m.save(tmp_path / record["action_targets"], dict(id=rid, actions=actions))
        for key in ("original_runs", "observation_npz", "action_targets"):
            inputs.track(tmp_path / record[key])
        records.append(record)
        groups[group] = [rid]
    folds = []
    for i, group in enumerate(sorted(groups)):
        indices = [j for j, c in enumerate(cases) if c["fit_group"] == group]
        folds.append(dict(index=i, group=group, records=groups[group], case_indices=indices,
                          fit_required=bool(indices), skip_reason=None if indices else "No actions"))
    manifest = dict(records=records, cases=cases, groups=groups, folds=folds,
                    counts=dict(records=5, groups=5, cases=8, active_groups=4, empty_groups=1, fits=16))
    monkeypatch.setattr(m, "build_manifest", lambda: (manifest, inputs, {"sources": {}}))
    test_record = tmp_path / "tests.json"
    m.save(test_record, dict(status="passed", sources={"bound_source.py": m.digest(source)},
                            sources_unchanged=True, passed=1, failures=0, errors=0))
    return m, tmp_path / "study", test_record, manifest, source


def test_prepare_freezes_before_features_and_attaches_targets_last(miniature, monkeypatch):
    m, study, tests, manifest, _ = miniature
    original_read, observe = m.read, m.observe_record
    target_files = {m.path_of(r["action_targets"]) for r in manifest["records"]}
    reads = []
    def guarded_read(path):
        if Path(path).resolve() in target_files:
            assert (study / "freeze.json").exists() and (study / "observations_complete.json").exists()
            reads.append(path)
        return original_read(path)
    def guarded_observe(*args):
        assert (study / "freeze.json").exists() and not reads
        return observe(*args)
    monkeypatch.setattr(m, "read", guarded_read)
    monkeypatch.setattr(m, "observe_record", guarded_observe)
    m.prepare(study, test_record=tests)
    assert len(reads) == 5 and not (study / "prediction_complete.json").exists()
    assert np.load(study / "observations/features.npy").shape == (8, 18)
    assert m.read(study / "targets_complete.json")["proper_losses_evaluated"] is False
    for fold in manifest["folds"]:
        target = m.archive(study / "targets" / f"group_{fold['index']:03d}.npz")["targets"]
        expected = (np.zeros((0, 2)) if not fold["fit_required"] else
                    np.zeros((2, 2)) if fold["group"].endswith("group_3") else np.eye(2)[[1, 0]])
        np.testing.assert_array_equal(target, expected)


def test_small_fits_exclude_heldout_targets_and_keep_neutral_empty_groups(miniature, monkeypatch):
    m, study, tests, manifest, _ = miniature
    m.prepare(study, test_record=tests)
    loader, archive = m.load_training_targets, m.archive
    active, loaded = [], []
    def guarded_archive(path):
        if active and Path(path).parent.name == "targets":
            assert Path(path).name != active[-1]
        return archive(path)
    def guarded_loader(path, data, held):
        fold = next(f for f in data["folds"] if f["group"] == held)
        active.append(f"group_{fold['index']:03d}.npz")
        try:
            result = loader(path, data, held)
        finally:
            active.pop()
        assert held not in result[3] and len(result[3]) == 3
        loaded.append(held)
        return result
    monkeypatch.setattr(m, "archive", guarded_archive)
    monkeypatch.setattr(m, "load_training_targets", guarded_loader)
    assert m.fit_predict(study)["fits"] == 16 and len(loaded) == 4
    marker = m.read(study / "prediction_complete.json")
    assert marker["score_rows"] == 32 and len(marker["skipped_folds"]) == 1
    empty = marker["skipped_folds"][0]
    assert not (study / "fits" / f"group_{empty['index']:03d}").exists()
    assert not marker["proper_losses_evaluated"] and not marker["action_decisions_generated"]
    m.evaluate(study)
    rows = m.read(study / "evaluation/summaries.json")["rows"]
    special = [r for r in rows if r["level"] == "source_group" and r["name"].endswith(("group_3", "group_4"))]
    assert len(special) == 8 and all(r["conditional_group_mean_CE"] is None for r in special)
    assert all(r["neutral_strong_score_distribution"]["n"] == 2 for r in special if r["name"].endswith("group_3"))


def test_incomplete_head_inventory_refuses_before_evaluation(miniature):
    m, study, tests, _, _ = miniature
    m.prepare(study, test_record=tests)
    with pytest.raises(FileNotFoundError):
        m.evaluate(study)
    m.fit_predict(study)
    path = study / "prediction_complete.json"
    marker = m.read(path)
    marker["predictions"].pop()
    path.write_text(json.dumps(marker))
    with pytest.raises(ValueError, match="[Gg]roup/head.*predictions"):
        m.evaluate(study)
    assert not (study / "evaluation").exists()


@pytest.mark.parametrize("kind", ["target", "prediction", "source"])
def test_tampering_refuses_without_evaluation_outputs(miniature, kind):
    m, study, tests, _, source = miniature
    m.prepare(study, test_record=tests)
    m.fit_predict(study)
    if kind == "source":
        source.write_text("fixture_source = 2\n")
    else:
        path = (next((study / "targets").glob("group_*.npz")) if kind == "target"
                else next((study / "scores").glob("*/*.npz")))
        values = m.archive(path)
        key = "labels" if kind == "target" else "log_probabilities"
        values[key] = values[key] + 1 if kind == "prediction" else 1 - values[key]
        with path.open("wb") as stream:
            np.savez(stream, **values)
    with pytest.raises(ValueError):
        m.evaluate(study)
    assert not (study / "evaluation").exists() and not (study / "evaluation_complete.json").exists()
