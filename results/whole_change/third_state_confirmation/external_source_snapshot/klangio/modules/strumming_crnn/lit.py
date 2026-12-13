# Copyright 2024 Klangio GmbH.
# Author: Sebastian Murgul
"""Pytorch lightning module."""

# system packages
from typing import Dict, Tuple, List

# additional packages
import numpy as np
import torch
from torch.optim.lr_scheduler import StepLR
import pytorch_lightning as pl
import mir_eval

# internal packages
from .config import HParams
from .constants import ACTION_TO_IDX, IDX_TO_CHORD
from .model import RegressionCRNN, RegressionWithChordsCRNN
from .infer_utils import enframe, forward, deframe


class LitRegressionWithChordsCRNN(pl.LightningModule):
  """Pytorch lightning module of note tracking model."""
  hparams: HParams
  model: RegressionCRNN

  def __init__(self, **_kwargs: HParams):
    super().__init__()
    self.save_hyperparameters()

    self.model = RegressionWithChordsCRNN(
        self.hparams.frames_per_second,
        self.hparams.classes_num,
        self.hparams.classes_num_chords,
    )

  def inference(self, x: torch.Tensor, onset_threshold: float = 0.3):
    x = x[None, :]  # (1, audio_samples)
    audio_len = x.shape[1]

    segment_samples = int(self.hparams.sample_rate * self.hparams.segment_seconds)

    # Pad audio to be evenly divided by segment_samples
    pad_len = int(np.ceil(audio_len / segment_samples)) * segment_samples - audio_len

    x = np.concatenate((x, np.zeros((1, pad_len))), axis=1)

    # Enframe to segments
    segments = enframe(x, segment_samples)
    # (N, segment_samples)

    # Forward
    output_dict = forward(self, segments, batch_size=1)
    # {'reg_onset_output': (N, segment_frames, classes_num), ...}

    # Deframe to original length
    for key in output_dict:
      output_dict[key] = deframe(output_dict[key])[0:audio_len]

    # Post processor
    (onset_output, onset_shift_output) = get_binarized_output_from_regression(
        reg_output=output_dict['reg_strums_output'], threshold=onset_threshold, neighbour=2)
    times_est_strums, times_est_down, times_est_up = strum_detection(
        onset_output,
        onset_shift_output,
        self.hparams.frames_per_second,
    )

    return times_est_strums, times_est_down, times_est_up, output_dict

  def predict(self,
              x: torch.Tensor,
              onset_threshold: float = 0.3) -> Tuple[List[float], List[str], List[str]]:
    x = x[None, :]  # (1, audio_samples)
    audio_len = x.shape[1]

    segment_samples = int(self.hparams.sample_rate * self.hparams.segment_seconds)

    # Pad audio to be evenly divided by segment_samples
    pad_len = int(np.ceil(audio_len / segment_samples)) * segment_samples - audio_len

    x = np.concatenate((x, np.zeros((1, pad_len))), axis=1)

    # Enframe to segments
    segments = enframe(x, segment_samples)
    # (N, segment_samples)

    # Forward
    output_dict = forward(self, segments, batch_size=1)
    # {'reg_onset_output': (N, segment_frames, classes_num), ...}

    # Deframe to original length
    for key in output_dict:
      output_dict[key] = deframe(output_dict[key])[0:audio_len]

    # Post processor
    (onset_output, onset_shift_output) = get_binarized_output_from_regression(
        reg_output=output_dict['reg_strums_output'], threshold=onset_threshold, neighbour=2)
    est_strum_times, est_strum_actions, est_strum_chords = strum_detection_wc(
        onset_output,
        onset_shift_output,
        output_dict['chords_output'],
        self.hparams.frames_per_second,
    )

    return est_strum_times, est_strum_actions, est_strum_chords

  def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
    return self.model.forward(x)

  def training_step(self, batch, _batch_idx):
    inputs = batch['waveform']

    # forward step
    output_dict = self.forward(inputs)

    # calculate loss
    strums_loss = bce(output_dict['reg_strums_output'], batch['reg_strums_roll'],
                      batch['mask_roll'])
    chords_loss = bce(output_dict['chords_output'], batch['chords_roll'], None)
    loss = strums_loss + chords_loss
    self.log('val/strums_loss', strums_loss)
    self.log('val/chords_loss', chords_loss)
    self.log('val/loss', loss)

    return loss

  def validation_step(self, batch, _batch_idx):
    inputs = batch['waveform']

    # forward step
    output_dict = self.forward(inputs)

    # calculate loss
    strums_loss = bce(output_dict['reg_strums_output'], batch['reg_strums_roll'],
                      batch['mask_roll'])
    chords_loss = bce(output_dict['chords_output'], batch['chords_roll'], None)
    loss = strums_loss + chords_loss
    self.log('val/strums_loss', strums_loss)
    self.log('val/chords_loss', chords_loss)
    self.log('val/loss', loss)

    # Post processor
    (onset_output, onset_shift_output) = get_binarized_output_from_regression(
        reg_output=output_dict['reg_strums_output'][0].detach().cpu().numpy(),
        threshold=0.3,
        neighbour=2)
    times_est_strums, times_est_down, times_est_up = strum_detection(
        onset_output,
        onset_shift_output,
        self.hparams.frames_per_second,
    )

    (onset_output, onset_shift_output) = get_binarized_output_from_regression(
        reg_output=batch['reg_strums_roll'][0].detach().cpu().numpy(), threshold=0.3, neighbour=2)
    times_ref_strums, times_ref_down, times_ref_up = strum_detection(
        onset_output,
        onset_shift_output,
        self.hparams.frames_per_second,
    )

    est_chords = chord_detection(
        output_dict['chords_output'][0].detach().cpu().numpy(),
        times_ref_strums,
        self.hparams.frames_per_second,
    )
    ref_chords = chord_detection(
        batch['chords_roll'][0].detach().cpu().numpy(),
        times_ref_strums,
        self.hparams.frames_per_second,
    )

    f1_any, p_any, r_any = mir_eval.onset.f_measure(times_ref_strums, times_est_strums)
    f1_down, p_down, r_down = mir_eval.onset.f_measure(times_ref_down, times_est_down)
    f1_up, p_up, r_up = mir_eval.onset.f_measure(times_ref_up, times_est_up)

    self.log('val/any/precision', p_any, on_epoch=True)
    self.log('val/any/recall', r_any, on_epoch=True)
    self.log('val/any/f1', f1_any, on_epoch=True)

    self.log('val/down/precision', p_down, on_epoch=True)
    self.log('val/down/recall', r_down, on_epoch=True)
    self.log('val/down/f1', f1_down, on_epoch=True)

    self.log('val/up/precision', p_up, on_epoch=True)
    self.log('val/up/recall', r_up, on_epoch=True)
    self.log('val/up/f1', f1_up, on_epoch=True)

    self.log('strums/any/f1', f1_any, on_epoch=True, prog_bar=True)
    self.log('strums/down/f1', f1_down, on_epoch=True, prog_bar=True)
    self.log('strums/up/f1', f1_up, on_epoch=True, prog_bar=True)
    self.log('strums/avg/f1', (f1_down + f1_up) / 2, on_epoch=True)

    chord_mirex = np.mean(mir_eval.chord.mirex(ref_chords, est_chords))
    chord_majmin = np.mean(mir_eval.chord.majmin(ref_chords, est_chords))

    self.log('chords/mirex', chord_mirex, on_epoch=True)
    self.log('chords/majmin', chord_majmin, on_epoch=True)

    return loss

  def configure_optimizers(self):
    if self.hparams.optimizer == 'Adafactor':
      return torch.optim.Adafactor(self.model.parameters(), self.hparams.learning_rate)
    elif self.hparams.optimizer == 'AdamW':
      optimizer = torch.optim.AdamW(self.model.parameters(), self.hparams.learning_rate)

      scheduler = StepLR(
          optimizer,
          step_size=self.hparams.learning_rate_decay_steps,
          gamma=self.hparams.learning_rate_decay_rate,
      )
      return [optimizer], [scheduler]
    else:
      optimizer = torch.optim.Adam(self.model.parameters(), self.hparams.learning_rate)

      scheduler = StepLR(
          optimizer,
          step_size=self.hparams.learning_rate_decay_steps,
          gamma=self.hparams.learning_rate_decay_rate,
      )
      return [optimizer], [scheduler]


def bce(output, target, mask=None):
  """Binary crossentropy (BCE) with mask. The positions where mask=0 will be 
    deactivated when calculation BCE.
    """
  eps = 1e-7
  output = torch.clamp(output, eps, 1. - eps)
  matrix = -target * torch.log(output) - (1. - target) * torch.log(1. - output)
  if mask is None:
    return torch.mean(matrix)
  return torch.sum(matrix * mask) / torch.sum(mask)


def get_binarized_output_from_regression(reg_output, threshold, neighbour):
  """Calculate binarized output and shifts of onsets or offsets from the
      regression results.

      Args:
        reg_output: (frames_num, classes_num)
        threshold: float
        neighbour: int

      Returns:
        binary_output: (frames_num, classes_num)
        shift_output: (frames_num, classes_num)
      """
  binary_output = np.zeros_like(reg_output)
  shift_output = np.zeros_like(reg_output)
  (frames_num, classes_num) = reg_output.shape

  for k in range(classes_num):
    x = reg_output[:, k]
    for n in range(neighbour, frames_num - neighbour):
      if x[n] > threshold and is_monotonic_neighbour(x, n, neighbour):
        binary_output[n, k] = 1
        # See Section III-D in [1] for deduction.
        if x[n - 1] > x[n + 1]:
          shift = (x[n + 1] - x[n - 1]) / (x[n] - x[n + 1]) / 2
        else:
          shift = (x[n + 1] - x[n - 1]) / (x[n] - x[n - 1]) / 2
        shift_output[n, k] = shift

  return binary_output, shift_output


def is_monotonic_neighbour(x, n, neighbour):
  """Detect if values are monotonic in both side of x[n].

      Args:
        x: (frames_num,)
        n: int
        neighbour: int

      Returns:
        monotonic: bool
      """
  monotonic = True
  for i in range(neighbour):
    if x[n - i] < x[n - i - 1]:
      monotonic = False
    if x[n + i] < x[n + i + 1]:
      monotonic = False

  return monotonic


def strum_detection(onset_output, onset_shift_output, frames_per_second):
  times_est_strums_down = []
  times_est_strums_up = []

  for i in range(onset_output.shape[0]):

    if onset_output[i, ACTION_TO_IDX['D']] == 1 and (i == 0 or
                                                     onset_output[i - 1, ACTION_TO_IDX['D']] == 0):
      times_est_strums_down.append(
          (i + onset_shift_output[i, ACTION_TO_IDX['D']]) / frames_per_second)

    if onset_output[i, ACTION_TO_IDX['U']] == 1 and (i == 0 or
                                                     onset_output[i - 1, ACTION_TO_IDX['U']] == 0):
      times_est_strums_up.append(
          (i + onset_shift_output[i, ACTION_TO_IDX['U']]) / frames_per_second)

  times_est_strums = sorted(times_est_strums_down + times_est_strums_up)

  return np.array(times_est_strums), np.array(times_est_strums_down), np.array(times_est_strums_up)


def strum_detection_wc(onset_output, onset_shift_output, chords_output, frames_per_second):
  est_strum_times = []
  est_strum_actions = []
  est_strum_chords = []

  for i in range(onset_output.shape[0]):

    for action in ['D', 'U', 'X']:
      if onset_output[i, ACTION_TO_IDX[action]] == 1 and (
          i == 0 or onset_output[i - 1, ACTION_TO_IDX[action]] == 0):
        t = (i + onset_shift_output[i, ACTION_TO_IDX[action]]) / frames_per_second
        idx = int(np.round(t * frames_per_second))

        est_strum_times.append(t)
        est_strum_actions.append(action)

        chord_idx = np.argmax(chords_output[idx, :])
        est_strum_chords.append(IDX_TO_CHORD[chord_idx].replace('-major',
                                                                ':maj').replace('-minor', ':min'))

  return est_strum_times, est_strum_actions, est_strum_chords


def chord_detection(chords_output, times_est_strums, frames_per_second):
  chord_labels = []

  for t in times_est_strums:
    idx = int(np.round(t * frames_per_second))
    chord_idx = np.argmax(chords_output[idx, :])
    chord_labels.append(IDX_TO_CHORD[chord_idx].replace('-major', ':maj').replace('-minor', ':min'))

  return chord_labels
