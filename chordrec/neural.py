import hashlib
import os
import sys
from pathlib import Path

import librosa
import numpy as np

CHECKPOINT = "checkpoints/wc/step=19000-f1=0.8225.ckpt"
CHECKPOINT_SHA256 = "80297850d7d2150093d5ae2bcb090466566ad24fa835a5c1e67f16ca38a3ea44"


def neural_events(samples, rate, source):
    # load_model puts Klangio on the import path.
    model = load_model(Path(source).resolve())
    from klangio.modules.strumming_crnn.infer_utils import deframe, enframe, forward
    from klangio.modules.strumming_crnn.lit import (
        get_binarized_output_from_regression,
        strum_detection_wc,
    )

    params = model.hparams
    sample_rate = int(params.sample_rate)
    fps = float(params.frames_per_second)
    width = int(sample_rate * params.segment_seconds)
    audio = librosa.resample(samples, orig_sr=rate, target_sr=sample_rate)
    padded = np.pad(audio, (0, -len(audio) % width))
    segments = enframe(padded[None, :], width)
    output = forward(model, segments, batch_size=1)

    chords = deframe(output["chords_output"])
    strums = deframe(output["reg_strums_output"])
    onset, shift = get_binarized_output_from_regression(
        strums, threshold=0.3, neighbour=2
    )
    times, _, _ = strum_detection_wc(onset, shift, chords, fps)

    # Ignore strums in the padding.
    times = np.unique(np.asarray(times, dtype=float))
    times = times[(times >= 0) & (times < len(samples) / rate)]
    frames = np.rint(times * fps).astype(int)
    return times, chords[frames]


def load_model(source):
    if not sys.path or sys.path[0] != str(source):
        sys.path.insert(0, str(source))
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import torch
    from klangio.modules.strumming_crnn.lit import LitRegressionWithChordsCRNN

    torch.set_num_threads(1)
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False

    checkpoint = source / CHECKPOINT
    with checkpoint.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != CHECKPOINT_SHA256:
        raise ValueError("Expected the released Klangio checkpoint")

    model = LitRegressionWithChordsCRNN.load_from_checkpoint(
        str(checkpoint), map_location="cpu", weights_only=True
    )
    return model.cuda().eval()
