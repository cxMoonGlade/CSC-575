"""Source-selection invariants without audio access or model execution."""
import importlib.util
import json
from pathlib import Path

import pytest


PATH = Path(__file__).resolve().parents[1] / "docs/research/whole_change_2026-12-06/third_state_confirmation_selection.py"
SPEC = importlib.util.spec_from_file_location("confirmation_selection", PATH)
selection = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(selection)


def test_saved_selection_is_reproducible_and_complete():
    saved = json.loads(selection.OUTPUT.read_text())
    assert selection.build() == saved
    rows = saved["records"]
    assert len(rows) == 210
    assert saved["counts"]["cohorts"] == {
        "klangio_primary": 80, "klangio_constant_control": 2, "idmt_ibanez": 128}
    assert not any("1009" in row["id"] for row in rows)
    assert all(row["duration_seconds"] is None and row["audio_sha256"] is None for row in rows)


def test_every_pair_is_retained_without_reference_support_filter():
    rows = selection.build()["records"]
    ibanez = [r for r in rows if r["cohort"] == "idmt_ibanez"]
    groups = {r["piece_id"] for r in ibanez}
    assert len(groups) == 64
    assert all(sorted(r["tempo"] for r in ibanez if r["piece_id"] == p) == ["fast", "slow"] for p in groups)
    assert all(r["id"] == f"idmt_ibanez_{r['tempo']}_{r['piece_id']}" for r in ibanez)
    assert sum(r["source"]["compressed_size"] for r in ibanez) == 205071285
    assert all("scoreable" not in r for r in rows)


def test_directory_reader_cannot_read_an_audio_payload():
    directory = selection.CachedDirectory()
    directory.seek(0)
    with pytest.raises(ValueError, match="outside saved directory"):
        directory.read(30)


def test_changed_annotation_is_rejected_without_mutating_files(monkeypatch):
    row = next(r for r in json.loads(selection.OUTPUT.read_text())["records"] if r["dataset"] == "idmt")
    target = selection.ROOT / row["annotation"]
    original = Path.read_bytes

    def changed(path):
        raw = original(path)
        return raw + b" " if path == target else raw

    monkeypatch.setattr(Path, "read_bytes", changed)
    with pytest.raises(ValueError, match="Ibanez annotation mismatch"):
        selection.build()
