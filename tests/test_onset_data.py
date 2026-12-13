import json

import pytest

from chordrec import onset_data


def catalog():
    rows = []
    for group in ("1", "2", "4"):
        for index in range(1, 10):
            rows.append({"recording": f"recording_{group}{index:03d}",
                         "recording_group": group, "first_onset": 1,
                         "last_onset": 61, "events": 40 + index * 12,
                         "chord_changes": 5 + index * 2, "repeated_strums": 20,
                         "minor_events": int(group == "1" and index == 3),
                         "unsupported_events": 0,
                         "direction_group": "D" if index == 1 else "mixed"})
    return rows


def test_selection_excludes_previous_records_and_preserves_group_coverage():
    chosen, trace = onset_data.select_records(catalog(), {"recording_1001", "recording_2009"})
    ids = {row["recording"] for row in chosen}
    assert len(ids) == 12
    assert not ids & {"recording_1001", "recording_2009"}
    assert "recording_1003" in ids
    assert any(row["direction_group"] == "D" for row in chosen)
    assert all(sum(row["recording_group"] == group for row in chosen) == 4
               for group in ("1", "2", "4"))
    assert (chosen, trace) == onset_data.select_records(list(reversed(catalog())), {"recording_2009", "recording_1001"})


def test_selection_rejects_insufficient_group_material():
    rows = [row for row in catalog() if row["recording_group"] != "4"]
    with pytest.raises(ValueError, match="group 4"):
        onset_data.select_records(rows, set())


def test_prior_result_folders_extend_manifest_exclusions(tmp_path):
    (tmp_path / "extra" / "recording_1028_phone").mkdir(parents=True)
    (tmp_path / "recording_1003_line").mkdir()
    (tmp_path / "recording_9999_phone").write_text("not a result folder")
    used = onset_data.used_recordings({"records": [{"recording": "recording_2007"}]}, tmp_path)
    assert used == {"recording_2007", "recording_1028", "recording_1003"}


def test_rates_use_bounded_onset_span():
    row = {"first_onset": 2, "last_onset": 7, "chord_changes": 2, "events": 6}
    assert onset_data.selection_features(row) == (24, 1)
    with pytest.raises(ValueError, match="positive"):
        onset_data.selection_features({**row, "last_onset": 2})


def test_prepare_refuses_to_replace_existing_manifest(monkeypatch, tmp_path):
    path = tmp_path / "manifest.json"
    original = '{"records": [], "version": 8}\n'
    path.write_text(original)
    monkeypatch.setattr(onset_data, "build_manifest", lambda *args: {"records": [], "version": 9})
    with pytest.raises(ValueError, match="refusing replacement"):
        onset_data.prepare(tmp_path)
    assert path.read_text() == original


def test_prepare_preserves_matching_manifest(monkeypatch, tmp_path):
    value = {"records": [], "version": 1}
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(value))
    old_time = path.stat().st_mtime_ns
    monkeypatch.setattr(onset_data, "build_manifest", lambda *args: value)
    assert onset_data.prepare(tmp_path) == value
    assert path.stat().st_mtime_ns == old_time


def test_prepare_refuses_corrupt_existing_annotation(monkeypatch, tmp_path):
    source = tmp_path / "source"
    (source / "annotations").mkdir(parents=True)
    (source / "annotations" / "recording_1004.strums").write_text("expected")
    target = tmp_path / "new" / "annotations" / "recording_1004.strums"
    target.parent.mkdir(parents=True)
    target.write_text("modified")
    manifest = {"records": [{"annotation": str(target)}]}
    monkeypatch.setattr(onset_data, "build_manifest", lambda *args: manifest)
    with pytest.raises(ValueError, match="Existing annotation differs"):
        onset_data.prepare(tmp_path / "new", source)
    assert target.read_text() == "modified"


def test_build_rejects_changed_source_tree(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({"source_tree_sha256": "wrong"}))
    (tmp_path / "source_tree.json").write_text(json.dumps({"sha": onset_data.COMMIT, "tree": []}))
    with pytest.raises(ValueError, match="Source tree differs"):
        onset_data.build_manifest(tmp_path / "new", tmp_path)
