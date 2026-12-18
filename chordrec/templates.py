import librosa
import numpy as np

SR, FFT, HOP = 22050, 4096, 2048
ROOTS = "C C# D D# E F F# G G# A A# B".split()


def _build_templates():
    labels = []
    templates = []
    # Shift C major and C minor to all 12 roots.
    for quality, third in (("maj", 4), ("min", 3)):
        triad = np.zeros(12)
        triad[[0, third, 7]] = 1
        for shift, root in enumerate(ROOTS):
            labels.append(f"{root}:{quality}")
            templates.append(np.roll(triad, shift))
    return labels + ["N"], np.array(templates) / np.sqrt(3)


LABELS, TEMPLATES = _build_templates()


def frame_edges(spectrum, hop, duration):
    times = librosa.times_like(spectrum, sr=SR, hop_length=hop)
    times = times[times <= duration]
    midpoints = (times[:-1] + times[1:]) / 2
    return np.r_[0, midpoints, duration]


def features(samples, rate):
    y = librosa.resample(samples, orig_sr=rate, target_sr=SR)
    spectrum = librosa.stft(y, n_fft=FFT, hop_length=HOP, window="hann")
    # Log power keeps loud notes from dominating (FMP §5.2).
    power = np.abs(spectrum) ** 2
    chroma = librosa.feature.chroma_stft(
        S=np.log1p(0.1 * power), sr=SR, n_fft=FFT, hop_length=HOP, tuning=0, norm=None
    )
    edges = frame_edges(spectrum, HOP, len(samples) / rate)
    frames = chroma.T[:len(edges) - 1]
    frames = librosa.util.normalize(frames, norm=2, axis=1, threshold=1e-4, fill=False)
    return edges, frames


def decode(chroma):
    scores = chroma @ TEMPLATES.T
    path = scores.argmax(axis=1)
    # argmax would call silence C major.
    path[~chroma.any(axis=1)] = LABELS.index("N")
    return path
