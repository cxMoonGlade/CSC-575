# Copyright 2024 Klangio GmbH.
# Author: Sebastian Murgul
"""Hyperparameters for Model."""

# system imports
from typing import Any, Sequence, Literal
from dataclasses import dataclass, field

# additional packages
import torch


@dataclass
class HParams:
  """Dataclass for model hyper parameters."""
  # preprocessing
  sample_rate: int = 16000
  classes_num: int = 3  # Number of notes of piano
  classes_num_chords: int = 24
  begin_note: int = 60  # MIDI note of A0, the lowest note of a piano.
  segment_seconds: float = 10.  # Training segment duration
  hop_seconds: float = 1.
  frames_per_second: int = 100
  mel_length: int = 512

  # augmentation
  max_note_shift: int = 0
  use_augmentor: bool = False

  # training
  learning_rate: float = 1e-5
  learning_rate_decay_steps: int = 10000
  learning_rate_decay_rate: float = 0.9
  batch_size: int = 4
  max_steps: int = 200000
  val_steps: int = 5000
  epochs: int = 10
  optimizer: Literal['Adam', 'AdamW', 'Adafactor'] = 'Adam'

  # architecture
  second_gru: bool = False
  gru_hidden_size: int = 64
  fc_size: int = 128
