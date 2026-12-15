"""Use changes in projected chroma to score chord changes between strums."""

from itertools import pairwise

import librosa
import numpy as np
from scipy.spatial.distance import cosine
from scipy.stats import rankdata

from .templates import SR, frame_edges

# The saved sequence weights use projected chroma on this frame grid.
FFT, HOP = 8192, 512


def projected_features(samples, rate):
    """Recreate the note projection used to fit the sequence model."""
    duration = len(samples) / rate
    y = librosa.resample(samples, orig_sr=rate, target_sr=SR)
    tuning = 0.0
    if np.max(np.abs(y)) > 1e-12:
        tuning = librosa.estimate_tuning(
            y=y, sr=SR, n_fft=FFT, hop_length=HOP,
            fmin=librosa.midi_to_hz(36), fmax=librosa.midi_to_hz(95),
        )

    spectrum = np.abs(librosa.stft(y, n_fft=FFT, hop_length=HOP))
    edges = frame_edges(spectrum, HOP, duration)
    return edges, project_chroma(spectrum[:, :len(edges) - 1], tuning)


def project_chroma(spectrum, tuning):
    """Combine the same pitch class across five octaves, from C2 through B6."""
    hz = librosa.fft_frequencies(sr=SR, n_fft=FFT)
    low, high = librosa.midi_to_hz(np.array([35.5, 95.5]) + tuning)
    bins = (hz >= low) & (hz < high)
    profiles = note_profiles(bins, tuning)
    notes = (spectrum[bins].T @ profiles) / (profiles ** 2).sum(axis=0)
    chroma = notes.reshape(-1, 5, 12).sum(axis=1)
    return librosa.util.normalize(chroma, norm=2, axis=1, threshold=1e-12, fill=False)


def note_profiles(bins, tuning):
    """Use the same Hann window and FFT for pure notes and recorded audio."""
    frequencies = librosa.midi_to_hz(np.arange(36, 96) + tuning)
    time = np.arange(FFT) / SR
    tones = np.sin(2 * np.pi * time[:, None] * frequencies)
    window = librosa.filters.get_window("hann", FFT)
    spectrum = np.fft.rfft(tones * window[:, None], axis=0)
    return np.abs(spectrum[bins]) * 2 / window.sum()


def projection_ranks(edges, chroma, starts):
    """Average chroma over each strum interval, then rank adjacent distances."""
    means = []
    for start, end in pairwise(np.r_[starts, edges[-1]]):
        first = np.searchsorted(edges, start, side="right") - 1
        stop = np.searchsorted(edges, end)
        overlap = np.diff(np.clip(edges[first:stop + 1], start, end))
        means.append(np.average(chroma[first:stop], axis=0, weights=overlap))

    distances = np.array([
        cosine(a, b) if a.any() and b.any() else np.nan
        for a, b in pairwise(means)
    ])
    ranks = rankdata(distances, nan_policy="omit")
    return (ranks - 0.5) / max(1, np.isfinite(distances).sum())


def predict(neural, rank, theta, center):
    """Weight chord scores, the base change score and the chroma change cue."""
    alpha, beta, gamma = theta
    scores = alpha * np.asarray(neural, float)
    cue = np.nan_to_num(np.asarray(rank, float) - center, nan=0.0)
    if cue.shape != (max(0, len(scores) - 1),):
        raise ValueError("Expected one rank per adjacent pair of strums")
    if not len(scores):
        return np.empty(0, dtype=int)

    # Each column considers every possible previous chord.
    changed = ~np.eye(scores.shape[1], dtype=bool)
    back = np.empty_like(scores, dtype=int)
    for i, change in enumerate(beta + gamma * cue, 1):
        candidates = scores[i - 1, :, None] + changed * change
        back[i] = candidates.argmax(axis=0)
        scores[i] += candidates.max(axis=0)
        scores[i] -= scores[i].max()
    return backtrack(back, scores[-1].argmax())


def backtrack(back, last):
    """Follow the Viterbi predecessors from the final chord to the first."""
    path = np.empty(len(back), dtype=int)
    path[-1] = last
    for i in range(len(back) - 1, 0, -1):
        path[i - 1] = back[i, path[i]]
    return path
