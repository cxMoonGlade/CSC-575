"""Framewise triad recognition following the STFT example in FMP §5.2."""

import librosa
import numpy as np

SR, FFT, HOP = 22050, 4096, 2048
ROOTS = "C C# D D# E F F# G G# A A# B".split()
LABELS = [f"{root}:{quality}" for quality in ("maj", "min") for root in ROOTS] + ["N"]


def frame_edges(spectrum, hop, duration):
    """Place boundaries halfway between frame centers in the original recording."""
    times = librosa.times_like(spectrum, sr=SR, hop_length=hop)
    times = times[times <= duration]
    return np.r_[0, (times[:-1] + times[1:]) / 2, duration]


def features(samples, rate):
    """Compute one L2-normalized chroma vector per audio frame."""
    y = librosa.resample(samples, orig_sr=rate, target_sr=SR)
    spectrum = librosa.stft(y, n_fft=FFT, hop_length=HOP, window="hann")
    power = np.abs(spectrum) ** 2
    chroma = librosa.feature.chroma_stft(
        S=np.log1p(0.1 * power), sr=SR, n_fft=FFT, hop_length=HOP, tuning=0, norm=None
    )
    edges = frame_edges(spectrum, HOP, len(samples) / rate)
    frames = chroma[:, :len(edges) - 1].T
    return edges, librosa.util.normalize(frames, norm=2, axis=1, threshold=1e-4, fill=False)


def decode(chroma):
    """Choose the closest major or minor triad independently in each frame."""
    triads = np.zeros((24, 12))
    for root in range(12):
        fifth = (root + 7) % 12
        triads[root, [root, (root + 4) % 12, fifth]] = 1
        triads[root + 12, [root, (root + 3) % 12, fifth]] = 1

    scores = chroma @ (triads / np.sqrt(3)).T
    path = scores.argmax(axis=1)
    # A zero vector has no pitch evidence. Avoid assigning the first tied chord.
    path[~chroma.any(axis=1)] = LABELS.index("N")
    return path
