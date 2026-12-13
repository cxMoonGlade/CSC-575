# system imports
import h5py
import logging

# additional imports
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset
import librosa

# internal imports
from .utilities import traverse_folder
from .config import HParams
from .constants import ACTION_TO_IDX, CHORD_TO_IDX


class StrummingDatasetWithChords(Dataset):

  def __init__(self,
               hdf5s_dir,
               hparams: HParams,
               split: str,
               max_note_shift=0,
               augmentor=None,
               random_seed: int = 1234,
               label_offset=0):
    self.hdf5s_dir = hdf5s_dir
    self.segment_seconds = hparams.segment_seconds
    self.frames_per_second = hparams.frames_per_second
    self.sample_rate = hparams.sample_rate
    self.hop_seconds = hparams.hop_seconds
    self.max_note_shift = max_note_shift
    self.classes_num = hparams.classes_num
    self.classes_num_chords = hparams.classes_num_chords
    self.segment_samples = int(self.sample_rate * self.segment_seconds)
    self.augmentor = augmentor
    self.label_offset = label_offset

    self.random_state = np.random.RandomState(random_seed)

    self.target_processor = TargetProcessorWithChords(self.segment_seconds, self.frames_per_second,
                                                      self.classes_num, self.classes_num_chords)

    (_, hdf5_paths) = traverse_folder(hdf5s_dir)
    self.segment_list = []

    for hdf5_path in hdf5_paths:
      with h5py.File(hdf5_path, 'r') as hf:
        if hf.attrs['split'].decode() == split:
          start_time = 0
          while (start_time + self.segment_seconds < hf.attrs['duration']):
            self.segment_list.append([hdf5_path, start_time])
            if split == 'train':
              start_time += self.hop_seconds
            else:
              start_time += self.segment_seconds
              if start_time >= 60:
                break

    logging.info('{} segments: {}'.format(split, len(self.segment_list)))

    self.pointer = 0
    self.segment_indexes = np.arange(len(self.segment_list))

  def __len__(self):
    return len(self.segment_list)

  def __getitem__(self, idx):
    [hdf5_path, start_time] = self.segment_list[idx]

    note_shift = self.random_state.randint(low=-self.max_note_shift, high=self.max_note_shift + 1)

    # Load hdf5
    with h5py.File(hdf5_path, 'r') as hf:
      start_sample = int(start_time * self.sample_rate)
      end_sample = start_sample + self.segment_samples

      if end_sample >= hf['waveform'].shape[0]:
        start_sample -= self.segment_samples
        end_sample -= self.segment_samples

      waveform = int16_to_float32(hf['waveform'][start_sample:end_sample])

      if self.augmentor:
        waveform = self.augmentor.augment(waveform)

      if note_shift != 0:
        # Augment pitch
        waveform = librosa.effects.pitch_shift(
            waveform,
            sr=self.sample_rate,
            n_steps=note_shift,
            bins_per_octave=12,
        )

      strumm_event_action = [e.decode() for e in hf['strumm_event_action'][:]]
      strumm_event_chord = [e.decode() for e in hf['strumm_event_chord'][:]]
      strumm_event_time = hf['strumm_event_time'][:] + self.label_offset

      # Process MIDI events to target
      target_dict = self.target_processor.process(
          start_time,
          strumm_event_time,
          strumm_event_action,
          strumm_event_chord,
          note_shift=note_shift,
      )

    return {
        'waveform': torch.from_numpy(waveform).float(),
        'reg_strums_roll': torch.from_numpy(target_dict['reg_strums_roll']).float(),
        'mask_roll': torch.from_numpy(target_dict['mask_roll']).float(),
        'chords_roll': torch.from_numpy(target_dict['chords_roll']).float(),
    }


class TargetProcessorWithChords(object):

  def __init__(self,
               segment_seconds,
               frames_per_second,
               classes_num_strums: int = 3,
               class_num_chords: int = 24):
    self.segment_seconds = segment_seconds
    self.frames_per_second = frames_per_second
    self.classes_num_strums = classes_num_strums
    self.class_num_chords = class_num_chords

  def process(self,
              start_time,
              strumm_event_time,
              strumm_event_action,
              strumm_event_chord,
              note_shift=0):

    # ------ 1. Parse MIDI events ------
    # Search the begin index of a segment
    for bgn_idx, event_time in enumerate(strumm_event_time):
      if event_time > start_time:
        break
    # E.g., start_time: 709.0, bgn_idx: 18003, event_time: 709.0146

    # Search the end index of a segment
    for fin_idx, event_time in enumerate(strumm_event_time):
      if event_time > start_time + self.segment_seconds:
        break
    # E.g., start_time: 709.0, bgn_idx: 18196, event_time: 719.0115

    strum_events = []
    buffer_dict = {}  # Used to store onset of notes to be paired with offsets

    # Backtrack bgn_idx to earlier indexes: ex_bgn_idx, which is used for
    # searching cross segment pedal and note events. E.g.: bgn_idx: 1149,
    # ex_bgn_idx: 981
    _delta = int((fin_idx - bgn_idx) * 1.)
    ex_bgn_idx = max(bgn_idx - _delta, 0)

    for i in range(ex_bgn_idx, fin_idx):
      buffer_dict[ACTION_TO_IDX[strumm_event_action[i]]] = {
          'time': strumm_event_time[i],
      }
      strum_events.append({
          'action_idx': ACTION_TO_IDX[strumm_event_action[i]],
          'chord_idx': CHORD_TO_IDX[strumm_event_chord[i]],
          'time': strumm_event_time[i],
      })

    # Prepare targets
    frames_num = int(round(self.segment_seconds * self.frames_per_second)) + 1
    reg_onset_roll = np.ones((frames_num, self.classes_num_strums))
    mask_roll = np.ones((frames_num, self.classes_num_strums))
    chord_roll = np.zeros((frames_num, self.class_num_chords))

    # mask_roll is used for masking out cross segment notes

    # ------ 2. Get note targets ------
    # Process note events to target
    for strum_event in strum_events:
      bgn_frame = int(round((strum_event['time'] - start_time) * self.frames_per_second))
      fin_frame = int(round((strum_event['time'] - start_time) * self.frames_per_second))

      if fin_frame >= 0:
        if bgn_frame >= 0:
          # transpose to different keys
          chord_idx = (strum_event['chord_idx'] + note_shift) % 12 + (strum_event['chord_idx'] // 12) * 12
          chord_roll[bgn_frame - 1:bgn_frame + 3, chord_idx] = 1

          # Vector from the center of a frame to ground truth onset
          reg_onset_roll[bgn_frame, strum_event['action_idx']] = (
              strum_event['time'] - start_time) - (bgn_frame / self.frames_per_second)

        # Mask out segment notes
        else:
          mask_roll[:fin_frame + 1, strum_event['action_idx']] = 0

    for k in range(self.classes_num_strums):
      # Get regression targets
      reg_onset_roll[:, k] = self.get_regression(reg_onset_roll[:, k])

    # Process unpaired onsets to target
    for midi_note in buffer_dict.keys():
      bgn_frame = int(round((buffer_dict[midi_note]['time'] - start_time) * self.frames_per_second))
      mask_roll[bgn_frame:, midi_note] = 0

    target_dict = {
        'chords_roll': chord_roll,
        'reg_strums_roll': reg_onset_roll,
        'mask_roll': mask_roll,
    }

    return target_dict

  def get_regression(self, input):
    """Get regression target. See Fig. 2 of [1] for an example.
    [1] Q. Kong, et al., High-resolution Piano Transcription with Pedals by 
    Regressing Onsets and Offsets Times, 2020.

    input:
      input: (frames_num,)

    Returns: (frames_num,), e.g., [0, 0, 0.1, 0.3, 0.5, 0.7, 0.9, 0.9, 0.7, 0.5, 0.3, 0.1, 0, 0, ...]
    """
    step = 1. / self.frames_per_second
    output = np.ones_like(input)

    locts = np.where(input < 0.5)[0]
    if len(locts) > 0:
      for t in range(0, locts[0]):
        output[t] = step * (t - locts[0]) - input[locts[0]]

      for i in range(0, len(locts) - 1):
        for t in range(locts[i], (locts[i] + locts[i + 1]) // 2):
          output[t] = step * (t - locts[i]) - input[locts[i]]

        for t in range((locts[i] + locts[i + 1]) // 2, locts[i + 1]):
          output[t] = step * (t - locts[i + 1]) - input[locts[i]]

      for t in range(locts[-1], len(input)):
        output[t] = step * (t - locts[-1]) - input[locts[-1]]

    output = np.clip(np.abs(output), 0., 0.05) * 20
    output = (1. - output)

    return output


def float32_to_int16(x):
  assert np.max(np.abs(x)) <= 1.
  return (x * 32767.).astype(np.int16)


def int16_to_float32(x):
  return (x / 32767.).astype(np.float32)


def collate_fn(list_data_dict):
  """Collate input and target of segments to a mini-batch.

    Args:
      list_data_dict: e.g. [
        {'waveform': (segment_samples,), 'frame_roll': (segment_frames, classes_num), ...}, 
        {'waveform': (segment_samples,), 'frame_roll': (segment_frames, classes_num), ...}, 
        ...]

    Returns:
      np_data_dict: e.g. {
        'waveform': (batch_size, segment_samples)
        'frame_roll': (batch_size, segment_frames, classes_num), 
        ...}
    """
  batch = {}
  for key in list_data_dict[0].keys():
    batch[key] = pad_sequence([d[key] for d in list_data_dict], batch_first=True)

  return batch
