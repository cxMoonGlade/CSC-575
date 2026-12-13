"""Frozen inference for the released Klangio strumming and chord model."""

import hashlib
import os
from pathlib import Path
import sys

import librosa
import numpy as np
import soundfile as sf


def neural_events(audio, source, device="cuda"):
    """Return strum times and the 24 independent chord scores at each strum."""
    source = Path(source).resolve()
    sys.path.insert(0, str(source))
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    from klangio.modules.strumming_crnn.infer_utils import deframe, enframe, forward
    from klangio.modules.strumming_crnn.lit import (
        LitRegressionWithChordsCRNN, get_binarized_output_from_regression, strum_detection_wc,
    )

    torch.set_num_threads(1)
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    checkpoint = source / "checkpoints/wc/step=19000-f1=0.8225.ckpt"
    with checkpoint.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != "80297850d7d2150093d5ae2bcb090466566ad24fa835a5c1e67f16ca38a3ea44":
        raise ValueError("Expected the released Klangio checkpoint")
    model = LitRegressionWithChordsCRNN.load_from_checkpoint(
        str(checkpoint), map_location="cpu", weights_only=True
    ).to(device).eval()

    sr = int(model.hparams.sample_rate)
    fps = float(model.hparams.frames_per_second)
    width = int(sr * model.hparams.segment_seconds)
    samples, _ = librosa.load(audio, sr=sr, mono=True)
    padded = np.concatenate((samples, np.zeros(-len(samples) % width)))
    with torch.inference_mode():
        output = forward(model, enframe(padded[None, :], width), batch_size=1)
    chords = deframe(output["chords_output"])[:len(samples)]
    strums = deframe(output["reg_strums_output"])[:len(samples)]
    onset, shift = get_binarized_output_from_regression(strums, threshold=0.3, neighbour=2)
    times, _, _ = strum_detection_wc(onset, shift, chords, fps)
    duration = sf.info(audio).duration
    times = np.unique(np.asarray(times, dtype=float))
    times = times[(times >= 0) & (times < duration)]
    return times, chords[np.rint(times * fps).astype(int)]
