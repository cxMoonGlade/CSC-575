from io import BytesIO
import json

import numpy as np
import pytest
import soundfile as sf

from chordrec.strum_data import (
    COMMIT, DATASET_PATH, REPOSITORY, StrumEvent, alignment_diagnostic,
    annotation_summary, download_audio, fetch_metadata, git_blob_sha,
    normalize_label, read_strums, reference_intervals, sha256,
)


@pytest.mark.parametrize("source, expected", [
    ("C-major", "C:maj"), ("Eb-minor", "D#:min"), ("B#-major", "C:maj"),
    ("Cb-minor", "B:min"), ("C7", None), ("N", None), ("unknown", None),
])
def test_label_mapping(source, expected):
    assert normalize_label(source) == expected


def test_reading_preserves_events_and_source_labels(tmp_path):
    path = tmp_path / "events.strums"
    path.write_text("0.2\tD\tDb-major\n\n0.7 U C#-major\n1.1 D G-minor\n")
    events = read_strums(path)
    assert events[0] == StrumEvent(0.2, "D", "C#:maj", "Db-major")
    assert events[1].time == 0.7
    assert reference_intervals(events, duration=2) == [(0.2, 1.1, "C#:maj")]


@pytest.mark.parametrize("text", [
    "0.2 D C-major\n0.2 U G-major\n", "1 D C-major\n0.2 U G-major\n",
    "nan D C-major\n1 U G-major\n", "-1 D C-major\n1 U G-major\n",
    "0.2 D C-major\n1 Y G-major\n", "0.2 D C-major extra\n1 U G-major\n",
    "0.2 D C-major\n",
])
def test_invalid_annotation_fails(tmp_path, text):
    path = tmp_path / "invalid.strums"
    path.write_text(text)
    with pytest.raises(ValueError):
        read_strums(path)


def test_reference_boundaries_use_event_times_not_midpoints():
    events = [StrumEvent(t, "D", c, c) for t, c in [
        (0.3, "C:maj"), (0.9, "C:maj"), (1.4, "G:maj"), (2.1, "G:maj"),
    ]]
    assert reference_intervals(events, 3) == [(0.3, 1.4, "C:maj"), (1.4, 2.1, "G:maj")]
    assert reference_intervals(events, 1.7) == [(0.3, 1.4, "C:maj"), (1.4, 1.7, "G:maj")]


def test_long_and_unsupported_spans_remain_gaps():
    events = [StrumEvent(t, "D", c, str(c)) for t, c in [
        (0, "C:maj"), (1, None), (2, "C:maj"), (3, "C:maj"),
        (6, "C:maj"), (7, "C:maj"),
    ]]
    assert reference_intervals(events) == [(0, 1, "C:maj"), (2, 3, "C:maj"), (6, 7, "C:maj")]


@pytest.mark.parametrize("gap", [0, -1, float("nan"), float("inf")])
def test_invalid_gap_threshold(gap):
    with pytest.raises(ValueError):
        reference_intervals([], max_gap=gap)


def test_summary_separates_repeated_strums_from_chord_changes(tmp_path):
    path = tmp_path / "events.strums"
    path.write_text("0 D C-major\n0.4 U C-major\n0.9 D A-minor\n1.2 U A-minor\n")
    summary = annotation_summary(path)
    assert summary["events"] == 4
    assert summary["chord_changes"] == 1
    assert summary["repeated_strums"] == 2
    assert summary["minor_events"] == 2
    assert summary["direction_group"] == "mixed"


def test_download_verifies_source_and_rejects_corruption(tmp_path, monkeypatch):
    buffer = BytesIO()
    sf.write(buffer, np.zeros(100), 1000, format="WAV")
    audio = buffer.getvalue()
    source = {"url": "https://example.invalid/audio.wav", "bytes": len(audio), "git_blob": git_blob_sha(audio)}
    paths = {channel: tmp_path / f"test_{channel}.wav" for channel in ("phone", "line")}
    record = {"recording": "test", "split": "development", "last_onset": 0.09,
              **{f"{channel}_audio": str(path) for channel, path in paths.items()},
              "source_audio": {channel: source for channel in paths}}
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **kw: BytesIO(audio))
    rows = download_audio({"records": [record]}, "development", workers=1)
    assert len(rows) == 2
    assert all(row["duration"] == pytest.approx(0.1) and row["annotation_overrun"] == 0 for row in rows)
    paths["phone"].write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="Existing WAV"):
        download_audio({"records": [record]}, "development", workers=1)
    assert paths["phone"].read_bytes() == b"corrupted"


def test_alignment_lag_sign_and_confirmation_exclusion(tmp_path):
    line = np.zeros(1000)
    line[100:110] = 0.3
    line[340:350] = 0.7
    line[600:610] = 0.5
    phone = np.roll(line, 20)
    paths = {channel: tmp_path / f"{channel}.wav" for channel in ("phone", "line")}
    sf.write(paths["phone"], phone, 1000)
    sf.write(paths["line"], line, 1000)
    annotation = tmp_path / "events.strums"
    annotation.write_text("0.1 D C-major\n0.34 D G-major\n0.6 D G-major\n")
    record = {"recording": "development_example", "split": "development", "annotation": str(annotation),
              **{f"{channel}_audio": str(path) for channel, path in paths.items()}}
    result = alignment_diagnostic({"records": [record, {"split": "confirmation"}]})
    assert len(result["records"]) == 1
    assert result["records"][0]["whole_recording"]["phone_lag_seconds"] == pytest.approx(0.02)


@pytest.fixture
def metadata_server(monkeypatch):
    bodies = {f"recording_{1000 + i}.strums": b"0 D C-major\n1 U G-major\n" for i in range(82)}
    tree = {"sha": COMMIT, "truncated": False, "tree": [
        {"path": f"{DATASET_PATH}/{name}", "type": "blob", "sha": git_blob_sha(data), "size": len(data)}
        for name, data in bodies.items()
    ]}
    calls = []

    def fetch(request, **kwargs):
        url = request if isinstance(request, str) else request.full_url
        calls.append(url)
        if url.startswith("https://api.github.com/"):
            assert url == f"https://api.github.com/repos/{REPOSITORY}/git/trees/{COMMIT}?recursive=1"
            return BytesIO(json.dumps(tree).encode("utf-8"))
        prefix = f"https://raw.githubusercontent.com/{REPOSITORY}/{COMMIT}/{DATASET_PATH}/"
        assert url.startswith(prefix)
        return BytesIO(bodies[url[len(prefix):]])

    monkeypatch.setattr("urllib.request.urlopen", fetch)
    return tree, bodies, calls


def test_metadata_download_preserves_original_bytes_and_reuses_files(tmp_path, metadata_server):
    tree, bodies, calls = metadata_server
    first = fetch_metadata(tmp_path, workers=1)
    assert first["downloaded"] == 82
    assert first["reused"] == 0
    assert len(calls) == 83
    for name, data in bodies.items():
        assert (tmp_path / "annotations" / name).read_bytes() == data
    original_tree = (tmp_path / "source_tree.json").read_bytes()
    calls.clear()
    second = fetch_metadata(tmp_path, workers=1)
    assert second["downloaded"] == 0
    assert second["reused"] == 82
    assert len(calls) == 1
    assert (tmp_path / "source_tree.json").read_bytes() == original_tree


@pytest.mark.parametrize("problem", ["wrong_commit", "truncated", "unsafe_path"])
def test_metadata_rejects_wrong_or_incomplete_tree(tmp_path, metadata_server, problem):
    tree, _, _ = metadata_server
    if problem == "wrong_commit":
        tree["sha"] = "0" * 40
    elif problem == "truncated":
        tree["truncated"] = True
    else:
        tree["tree"][0]["path"] = f"{DATASET_PATH}/../recording_1000.strums"
    with pytest.raises(ValueError):
        fetch_metadata(tmp_path, workers=1)
    assert not (tmp_path / "source_tree.json").exists()
    assert not (tmp_path / "annotations").exists()


@pytest.mark.parametrize("problem", ["hash", "utf8"])
def test_metadata_rejects_bad_annotation_before_writing(tmp_path, metadata_server, problem):
    tree, bodies, _ = metadata_server
    bodies["recording_1000.strums"] = b"\xff\xfe"
    if problem == "utf8":
        tree["tree"][0].update(sha=git_blob_sha(b"\xff\xfe"), size=2)
    with pytest.raises(ValueError, match="not UTF-8" if problem == "utf8" else "differs from"):
        fetch_metadata(tmp_path, workers=1)
    assert not (tmp_path / "source_tree.json").exists()
    assert not (tmp_path / "annotations").exists()


def test_metadata_does_not_replace_corrupt_local_file(tmp_path, metadata_server):
    _, _, calls = metadata_server
    path = tmp_path / "annotations" / "recording_1000.strums"
    path.parent.mkdir()
    path.write_bytes(b"local edit")
    with pytest.raises(ValueError, match="differs from"):
        fetch_metadata(tmp_path, workers=1)
    assert path.read_bytes() == b"local edit"
    assert len(calls) == 1
    assert not (tmp_path / "source_tree.json").exists()


def test_metadata_preserves_frozen_manifest(tmp_path, metadata_server):
    fetch_metadata(tmp_path, workers=1)
    path = tmp_path / "manifest.json"
    manifest = {"source_commit": COMMIT, "source_tree_sha256": sha256(tmp_path / "source_tree.json")}
    path.write_text(json.dumps(manifest) + "\n")
    original = path.read_bytes()
    fetch_metadata(tmp_path, workers=1)
    assert path.read_bytes() == original
    manifest["source_tree_sha256"] = "0" * 64
    path.write_text(json.dumps(manifest) + "\n")
    corrupted = path.read_bytes()
    with pytest.raises(ValueError, match="existing manifest"):
        fetch_metadata(tmp_path, workers=1)
    assert path.read_bytes() == corrupted


def test_metadata_rejects_non_utf8_tree(tmp_path, monkeypatch):
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **kw: BytesIO(b"\xff"))
    with pytest.raises(ValueError, match="UTF-8 JSON"):
        fetch_metadata(tmp_path)
    assert not (tmp_path / "source_tree.json").exists()
