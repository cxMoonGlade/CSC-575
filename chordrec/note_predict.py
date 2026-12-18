import numpy as np
import soundfile as sf

from .neural import neural_events
from .structured_sequence import change_ranks, predict
from .templates import LABELS, decode, features


def _read_mono(audio):
    samples, rate = sf.read(audio, dtype="float32", always_2d=True)
    if not len(samples) or not np.isfinite(samples).all():
        raise ValueError("Expected nonempty audio with finite samples")
    return samples.mean(axis=1), rate


def recognize(audio, *, network=None, fit=None):
    samples, rate = _read_mono(audio)
    duration = len(samples) / rate

    if network is None:
        # Stage 1 picks a chord per frame.
        edges, chroma = features(samples, rate)
        return intervals(edges[:-1], decode(chroma), duration)

    if fit is not None and fit.get("feature") != "chroma_stft_fmp":
        raise ValueError(
            "Use a Stage 3 fit trained on Stage 1 chroma. "
            "For older projection fits, use commit a5a1550f."
        )

    starts, scores = neural_events(samples, rate, network)
    if fit is None:
        # Stage 2 picks a chord per strum.
        return intervals(starts, scores.argmax(axis=1), duration)

    # Stage 3 decodes the strums together.
    edges, chroma = features(samples, rate)
    ranks = change_ranks(edges, chroma, starts)
    path = predict(scores, ranks, fit["theta"], fit["center"]["mean"])
    return intervals(starts, path, duration)


def intervals(starts, path, duration):
    # N until the first strum.
    result = []
    start, label = 0.0, "N"
    for time, index in zip(starts, path, strict=True):
        next_label = LABELS[index]
        if next_label == label:
            continue
        time = float(time)
        if time > start:
            result.append((start, time, label))
        start, label = time, next_label
    result.append((start, duration, label))
    return result
