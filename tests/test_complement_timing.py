import importlib.util
from pathlib import Path

import numpy as np
import pytest


def timing_module():
    path = Path(__file__).resolve().parents[1] / "docs/research/complementary_evidence_2026-12-04/time_methods.py"
    spec = importlib.util.spec_from_file_location("complement_timing", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_joint_call_does_not_extract_projection(monkeypatch):
    from chordrec import projection
    module = timing_module()
    calls = []

    class Worker:
        def predict(self, audio, include_scores):
            calls.append((audio, include_scores))
            return {"intervals": [(0, 1, "C:maj")], "timing": {"neural_compute_seconds": 0.01}}

    def reject(*args):
        raise AssertionError("Joint prediction must not extract projection")

    monkeypatch.setattr(projection, "extract_projected_features", reject)
    intervals, timing = module.run_method("joint_model", "audio.wav", {}, Worker())
    assert intervals == [(0, 1, "C:maj")]
    assert calls == [("audio.wav", False)]
    assert timing["projection_audio_features_seconds"] == 0


def test_relative_call_recomputes_both_branches(monkeypatch):
    from chordrec import projection
    module = timing_module()
    calls = []
    chroma = np.zeros((12, 2))
    chroma[[0, 4, 7], :] = 1 / np.sqrt(3)

    class Worker:
        def predict(self, audio, include_scores):
            calls.append("neural")
            scores = np.zeros((2, 24))
            scores[:, 0] = 1
            assert include_scores
            return {"times": [0, 0.5], "scores": scores.tolist(), "timing": {}}

    def extract(audio, config):
        calls.append("projection")
        return {"times": np.array([0.25, 0.75]), "harmonic": chroma, "duration": 1.0}

    monkeypatch.setattr(projection, "extract_projected_features", extract)
    for _ in range(2):
        intervals, timing = module.run_method("relative", "audio.wav", {}, Worker())
        assert intervals == [(0.0, 1.0, "C:maj")]
        assert timing["wall_seconds"] >= timing["constrained_path_seconds"] >= 0
    assert calls == ["neural", "projection", "neural", "projection"]


def test_timing_rejects_a_different_confirmation_manifest(monkeypatch, tmp_path):
    from chordrec import complement_study
    module = timing_module()
    manifest = tmp_path / "manifest.json"
    manifest.write_text("different")
    monkeypatch.setattr(complement_study, "check_freeze", lambda output: {"confirmation_manifest_sha256": "0" * 64})
    with pytest.raises(ValueError, match="Timing manifest differs"):
        module.verify_freeze(tmp_path / "freeze.json", manifest)
