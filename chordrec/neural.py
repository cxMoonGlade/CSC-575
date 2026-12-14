"""Read strum times and 24 chord scores per strum from the frozen Klangio model."""

import hashlib
import os
import sys
from pathlib import Path

import librosa
import numpy as np


def neural_events(samples, rate, source):
    model = load_model(Path(source).resolve())
    from klangio.modules.strumming_crnn.infer_utils import deframe, enframe, forward
    from klangio.modules.strumming_crnn.lit import (
        get_binarized_output_from_regression, strum_detection_wc,
    )

    sr = int(model.hparams.sample_rate)
    fps = float(model.hparams.frames_per_second)
    width = int(sr * model.hparams.segment_seconds)
    y = librosa.resample(samples, orig_sr=rate, target_sr=sr)
    padded = np.pad(y, (0, -len(y) % width))
    segments = enframe(padded[None, :], width)
    output = forward(model, segments, batch_size=1)

    chords = deframe(output["chords_output"])
    strums = deframe(output["reg_strums_output"])
    onset, shift = get_binarized_output_from_regression(strums, threshold=0.3, neighbour=2)
    times, _, _ = strum_detection_wc(onset, shift, chords, fps)
    times = np.unique(np.asarray(times, dtype=float))
    times = times[(times >= 0) & (times < len(samples) / rate)]
    frames = np.rint(times * fps).astype(int)
    return times, chords[frames]


def load_model(source):
    """Load the released checkpoint with the CUDA settings used in the study."""
    sys.path.insert(0, str(source))
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    from klangio.modules.strumming_crnn.lit import LitRegressionWithChordsCRNN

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
    )
    return model.cuda().eval()
