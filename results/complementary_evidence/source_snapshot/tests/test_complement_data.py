import json

import pytest

from chordrec import complement_data


def catalog():
    return [{"recording": f"recording_{group}{index:03d}", "recording_group": group,
             "chord_changes": 2, "repeated_strums": 2, "unsupported_events": 0}
            for group in ("1", "2", "4") for index in range(1, 9)]


def test_selection_is_order_invariant_and_excludes_exposed_and_ineligible_records():
    rows = catalog()
    rows[0]["unsupported_events"] = 1
    excluded = {"recording_2004", "recording_4002"}
    chosen = complement_data.select_records(rows, excluded)
    ids = {row["recording"] for row in chosen}
    assert len(ids) == 12
    assert not ids & (excluded | {"recording_1001"})
    assert all(sum(row["recording_group"] == group for row in chosen) == 4
               for group in ("1", "2", "4"))
    assert chosen == complement_data.select_records(list(reversed(rows)), excluded)


def test_selection_rejects_insufficient_groups_and_duplicate_ids():
    with pytest.raises(ValueError, match="group 4"):
        complement_data.select_records(catalog()[:16], set())
    with pytest.raises(ValueError, match="unique"):
        complement_data.select_records(catalog() + catalog()[:1], set())


def test_prepare_preserves_an_existing_frozen_manifest(monkeypatch, tmp_path):
    manifest = {"records": [], "version": 1}
    path = tmp_path / "manifest.json"
    original = json.dumps(manifest)
    path.write_text(original)
    before = path.stat().st_mtime_ns
    monkeypatch.setattr(complement_data, "build_manifest", lambda *args: manifest)
    assert complement_data.prepare(tmp_path) == manifest
    assert path.stat().st_mtime_ns == before
    monkeypatch.setattr(complement_data, "build_manifest", lambda *args: {"records": [], "version": 2})
    with pytest.raises(ValueError, match="refusing replacement"):
        complement_data.prepare(tmp_path)
    assert path.read_text() == original


def test_preservation_rejects_changed_bytes(tmp_path):
    path = tmp_path / "annotation.strums"
    complement_data._save_once(path, b"original")
    with pytest.raises(ValueError, match="refusing replacement"):
        complement_data._save_once(path, b"changed")
    assert path.read_bytes() == b"original"
