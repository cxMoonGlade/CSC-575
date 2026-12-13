"""Estimate chord scores from a long-window spectrum or fitted note strengths."""

import librosa
import numpy as np
import soundfile as sf
from scipy.optimize import nnls

SR, HOP, FFT = 22050, 512, 8192
ROOTS = "C C# D D# E F F# G G# A A# B".split()
LABELS = [f"{root}:{quality}" for quality in ("maj", "min") for root in ROOTS] + ["N"]


def normalize(chroma):
    norm = np.linalg.norm(chroma, axis=0)
    return np.divide(chroma, norm, out=np.zeros_like(chroma), where=norm > 1e-12)


def note_profiles(bins, tuning):
    """Magnitude spectra of 60 Hann-windowed sinusoids, MIDI 36 through 95."""
    def rect(x):
        phase = np.exp(-1j * np.pi * (FFT - 1) * x / FFT)
        return FFT * np.sinc(x) / np.sinc(x / FFT) * phase

    def hann(x):
        return .5 * rect(x) - .25 * rect(x - 1) - .25 * rect(x + 1)

    hz = np.array([440 * 2 ** ((m + tuning - 69) / 12) for m in range(36, 96)])
    centers = hz * FFT / SR
    return np.abs(hann(bins[:, None] - centers) - hann(bins[:, None] + centers)) / (FFT / 2)


def features(audio, method="projection"):
    samples, rate = sf.read(audio, dtype="float32", always_2d=True)
    if not len(samples) or not np.isfinite(samples).all():
        raise ValueError("Expected nonempty audio with finite samples")
    duration = len(samples) / rate
    y = samples.mean(axis=1)
    if rate != SR:
        y = librosa.resample(y, orig_sr=rate, target_sr=SR)
    tuning = 0.0
    if np.max(np.abs(y)) > 1e-12:
        tuning = float(librosa.estimate_tuning(
            y=y, sr=SR, n_fft=FFT, hop_length=HOP,
            fmin=librosa.midi_to_hz(36), fmax=librosa.midi_to_hz(95)))

    spectrum = np.abs(librosa.stft(y, n_fft=FFT, hop_length=HOP))
    times = np.arange(spectrum.shape[1]) * HOP / SR
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=HOP)[0].astype(float)
    hz = np.arange(FFT // 2 + 1) * SR / FFT
    low, high = librosa.midi_to_hz(np.array([35.5, 95.5]) + tuning)
    bins = np.flatnonzero((hz >= low) & (hz < high))
    if method == "long":
        basis = librosa.filters.chroma(sr=SR, n_fft=FFT, tuning=tuning, octwidth=None, base_c=True)
        basis[:, (hz < low) | (hz >= high)] = 0
        chroma = basis @ spectrum
    else:
        profiles = note_profiles(bins, tuning)
        observed = spectrum[bins].astype(float)
        if method == "nnls":
            notes = np.column_stack([nnls(profiles, frame, maxiter=600)[0] for frame in observed.T])
        else:
            notes = (profiles.T @ observed) / (profiles ** 2).sum(axis=0)[:, None]
        chroma = notes.reshape(5, 12, -1).sum(axis=0)
    # Resampling can add a terminal frame just beyond the original recording.
    keep = times <= duration
    return times[keep], normalize(chroma.astype(float))[:, keep], rms[keep], duration


def template_scores(chroma, sevenths=False):
    """Score each major/minor triad, optionally pooling its seventh variant."""
    templates = np.zeros((24, 12))
    for i in range(24):
        third = 4 if i < 12 else 3
        templates[i, (i + np.array([0, third, 7])) % 12] = 1
    chroma = normalize(chroma)
    scores = (templates / np.sqrt(3)) @ chroma
    if sevenths:
        templates[np.arange(24), (np.arange(24) + 10) % 12] = 1
        scores = np.maximum(scores, (templates / 2) @ chroma)
    return scores


def decode(chroma, rms, sevenths=False):
    """Viterbi decoding with forced silence and a fixed cost per chord change."""
    silent = rms <= max(1e-12, rms.max() * 10 ** (-45 / 20))
    scores = np.full((25, len(rms)), -np.inf)
    scores[:24] = template_scores(chroma, sevenths)
    scores[:24, silent] = -np.inf
    scores[24, silent] = 0
    penalty = 2.0 if sevenths else 4.0
    best = scores[:, 0]
    back = np.empty((len(rms), 25), dtype=int)
    for i in range(1, len(rms)):
        previous = best.argmax()
        switch = best[previous] - penalty
        back[i] = np.where(best >= switch, np.arange(25), previous)
        best = scores[:, i] + np.maximum(best, switch)
    path = np.empty(len(rms), dtype=int)
    path[-1] = best.argmax()
    for i in range(len(rms) - 1, 0, -1):
        path[i - 1] = back[i, path[i]]
    return path
