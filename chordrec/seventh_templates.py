"""Pool triad and seventh scores before major/minor sequence decoding."""

import numpy as np

from .audio import normalize_chroma
from .model import LABELS, chord_templates


def expanded_templates() -> np.ndarray:
    """Return 48 unit-length, equal-weight pitch-class templates.

    Rows 0:24 are the existing major/minor triads in LABELS order. Rows
    24:36 contain dominant sevenths; rows 36:48 contain minor sevenths.
    Each group of twelve follows the existing C-first root order.
    """
    templates = np.zeros((48, 12), dtype=np.float64)
    templates[:24] = chord_templates()
    for quality_index, third in enumerate((4, 3)):
        for root in range(12):
            pitches = [(root + interval) % 12 for interval in (0, third, 7, 10)]
            templates[24 + quality_index * 12 + root, pitches] = 0.5
    return templates


def pooled_scores(chroma: np.ndarray, mode: str = "pooled") -> np.ndarray:
    """Return 24 by frames cosine emissions in major/minor LABELS order.

    In pooled mode, each label receives the maximum of its triad and seventh
    scores. Dominant sevenths map to major; minor sevenths map to minor.
    Triad mode supplies the original 24-template baseline.
    """
    if mode not in ("pooled", "triad"):
        raise ValueError("Template mode must be 'pooled' or 'triad'")
    chroma = np.asarray(chroma, dtype=np.float64)
    if chroma.ndim != 2 or chroma.shape[0] != 12:
        raise ValueError("Expected chroma shape (12, frames)")
    if not np.all(np.isfinite(chroma)):
        raise ValueError("Chroma must be finite")
    chroma = normalize_chroma(chroma)
    if mode == "triad":
        return chord_templates() @ chroma
    scores = expanded_templates() @ chroma
    return np.maximum(scores[:24], scores[24:])


def _decode_scores(
    scores: np.ndarray, rms: np.ndarray, config: dict, smooth: bool = True
) -> np.ndarray:
    """Decode 24 emissions with the original RMS gate and 25-state recurrence."""
    scores = np.asarray(scores, dtype=np.float64)
    rms = np.asarray(rms, dtype=np.float64)
    if scores.ndim != 2 or scores.shape[0] != 24 or rms.shape != (scores.shape[1],):
        raise ValueError("Expected scores shape (24, frames) and one RMS value per frame")
    if not np.all(np.isfinite(scores)) or not np.all(np.isfinite(rms)) or np.any(rms < 0):
        raise ValueError("Scores and RMS must be finite; RMS must be nonnegative")
    frames = scores.shape[1]
    if not frames:
        return np.empty(0, dtype=np.int64)
    silence_db = float(config.get("silence_db", -45.0))
    silence_level = float(np.max(rms)) * 10 ** (silence_db / 20)
    silence = (rms <= silence_level) | (rms <= 1e-12)
    emissions = np.full((len(LABELS), frames), -np.inf)
    emissions[:24] = scores
    emissions[:24, silence] = -np.inf
    emissions[24, silence] = 0.0
    if not smooth:
        return np.argmax(emissions, axis=0).astype(np.int64)
    penalty = float(config.get("switch_penalty", 0.1))
    if penalty < 0 or not np.isfinite(penalty):
        raise ValueError("Switch penalty must be finite and nonnegative")
    previous = emissions[:, 0].copy()
    predecessors = np.zeros((frames, len(LABELS)), dtype=np.int64)
    states = np.arange(len(LABELS))
    for frame in range(1, frames):
        best = int(np.argmax(previous))
        switching = previous[best] - penalty
        stay = previous >= switching
        predecessors[frame] = np.where(stay, states, best)
        previous = emissions[:, frame] + np.maximum(previous, switching)
    result = np.empty(frames, dtype=np.int64)
    result[-1] = np.argmax(previous)
    for frame in range(frames - 1, 0, -1):
        result[frame - 1] = predecessors[frame, result[frame]]
    return result


def decode(
    chroma: np.ndarray,
    rms: np.ndarray,
    config: dict,
    smooth: bool = True,
    mode: str = "pooled",
) -> np.ndarray:
    """Return existing LABELS indices from pooled or triad-only emissions.

    Pooling occurs before decoding. Changing between a label's triad and
    seventh template has no switching cost; changing output labels does.
    Frames at or below the original relative RMS threshold are forced to N.
    """
    return _decode_scores(pooled_scores(chroma, mode=mode), rms, config, smooth=smooth)
