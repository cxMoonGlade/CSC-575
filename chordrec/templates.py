"""Project each audio frame onto notes, then match major and minor triads."""

import librosa
import numpy as np

from .structured_sequence import backtrack

SR, HOP, FFT = 22050, 512, 8192
ROOTS = "C C# D D# E F F# G G# A A# B".split()
LABELS = [f"{root}:{quality}" for quality in ("maj", "min") for root in ROOTS] + ["N"]


def features(samples, rate):
    """Return frame boundaries in seconds, 12 pitch-class strengths per frame and RMS."""
    duration = len(samples) / rate
    y = librosa.resample(samples, orig_sr=rate, target_sr=SR)
    tuning = 0.0
    if np.max(np.abs(y)) > 1e-12:
        tuning = librosa.estimate_tuning(
            y=y, sr=SR, n_fft=FFT, hop_length=HOP,
            fmin=librosa.midi_to_hz(36), fmax=librosa.midi_to_hz(95),
        )

    spectrum = np.abs(librosa.stft(y, n_fft=FFT, hop_length=HOP))
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=HOP)[0]
    times = librosa.times_like(rms, sr=SR, hop_length=HOP)
    times = times[times <= duration]
    edges = np.r_[0, (times[:-1] + times[1:]) / 2, duration]
    chroma = project_chroma(spectrum[:, :len(times)], tuning)
    return edges, chroma, rms[:len(times)].astype(float)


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


def decode(chroma, rms):
    """Match triads by cosine similarity and charge four points per change."""
    triads = np.zeros((24, 12))
    for root in range(12):
        fifth = (root + 7) % 12
        triads[root, [root, (root + 4) % 12, fifth]] = 1
        triads[root + 12, [root, (root + 3) % 12, fifth]] = 1

    scores = np.full((len(rms), 25), -np.inf)
    # Normalizing again here preserves the original rounding for tied triads.
    unit = librosa.util.normalize(chroma, norm=2, axis=1)
    scores[:, :24] = unit @ (triads / np.sqrt(3)).T
    silent = rms <= max(1e-12, rms.max() * 10 ** (-45 / 20))
    scores[silent, :24] = -np.inf
    scores[silent, 24] = 0

    # With a fixed penalty we need only compare staying with the best switch.
    best = scores[0]
    back = np.empty_like(scores, dtype=int)
    for i in range(1, len(scores)):
        previous = best.argmax()
        switch = best[previous] - 4.0
        back[i] = np.where(best >= switch, np.arange(25), previous)
        best = scores[i] + np.maximum(best, switch)
    return backtrack(back, best.argmax())
