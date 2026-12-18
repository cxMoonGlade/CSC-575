# Recognize chords in a guitar recording and merge consecutive labels.

import numpy as np
import soundfile as sf

from .neural import neural_events
from .structured_sequence import change_ranks, predict
from .templates import LABELS, decode, features


def recognize(audio, *, network=None, fit=None):
    # Average the input channels to obtain mono audio.
    samples, rate = sf.read(audio, dtype="float32", always_2d=True)
    if not len(samples) or not np.isfinite(samples).all():
        raise ValueError("Expected nonempty audio with finite samples")
    samples = samples.mean(axis=1)
    duration = len(samples) / rate

    # Stage 1 labels each frame independently.
    if network is None:
        edges, chroma = features(samples, rate)
        path = decode(chroma)
        return intervals(edges[:-1], path, duration)

    if fit is not None and fit.get("feature") != "chroma_stft_fmp":
        raise ValueError("Use a Stage 3 fit trained on Stage 1 chroma. For old fits use commit d7b557e.")
    starts, scores = neural_events(samples, rate, network)
    if fit is None:
        path = scores.argmax(axis=1)
    else:
        edges, chroma = features(samples, rate)
        ranks = change_ranks(edges, chroma, starts)
        path = predict(scores, ranks, fit["theta"], fit["center"]["mean"])
    return intervals(starts, path, duration)


def intervals(starts, path, duration):
    # Use N before the first strum or throughout a recording with no strums.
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
