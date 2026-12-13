# system imports
from typing import List
from dataclasses import dataclass

# additional imports
import numpy as np
import torch
import librosa

# internal imports
from .lit import LitRegressionWithChordsCRNN, chord_detection
from .data import StrummingDatasetWithChords


@dataclass
class StrummingChord:
    time: float
    action: str
    chord: str


class HighResStrummingTracking:
    """High-Resolution Strumming Tracking Module.

  Args:
    fn_checkpoint: Path to a checkpoint file.
    onset_threshold: Threshold for onset detection.
    offset_threshod: Threshold for offset detection.
    frame_threshold: Threshold for frame detection.
    device: 'cpu' or 'cuda'
  """

    def __init__(
        self,
        fn_checkpoint: str,
        onset_threshold: float = 0.3,
        device: str = 'cpu',
    ):
        self.onset_threshold = onset_threshold
        self.device = device

        self.model = LitRegressionWithChordsCRNN.load_from_checkpoint(
            fn_checkpoint,
            map_location=torch.device(self.device),
        ).eval()

    def process(self, x: np.ndarray, sr: int) -> List[StrummingChord]:
        x = librosa.resample(x, orig_sr=sr, target_sr=self.model.hparams.sample_rate)

        with torch.no_grad():
            est_strum_times, est_strum_actions, est_strum_chords = self.model.predict(
                x,
                onset_threshold=self.onset_threshold,
            )

        strumming_result = []
        for time, action, chord in zip(est_strum_times, est_strum_actions, est_strum_chords):
            strumming_result.append(StrummingChord(time, action, chord))
        return strumming_result

    def process_file(self, fn: str) -> List[StrummingChord]:
        x, sr = librosa.load(fn, sr=self.model.hparams.sample_rate)
        return self.process(x, sr)
