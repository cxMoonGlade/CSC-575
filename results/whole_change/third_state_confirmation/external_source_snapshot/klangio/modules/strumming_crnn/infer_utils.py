# additional imports
import numpy as np
import torch


def enframe(x, segment_samples):
  """Enframe long sequence to short segments.

        Args:
          x: (1, audio_samples)
          segment_samples: int

        Returns:
          batch: (N, segment_samples)
        """
  assert x.shape[1] % segment_samples == 0
  batch = []

  pointer = 0
  while pointer + segment_samples <= x.shape[1]:
    batch.append(x[:, pointer:pointer + segment_samples])
    pointer += segment_samples // 2

  batch = np.concatenate(batch, axis=0)
  return batch


def deframe(x):
  """Deframe predicted segments to original sequence.

      Args:
        x: (N, segment_frames, classes_num)

      Returns:
        y: (audio_frames, classes_num)
      """
  if x.shape[0] == 1:
    return x[0]

  else:
    x = x[:, 0:-1, :]
    # Remove an extra frame in the end of each segment caused by the 'center=True' argument when calculating spectrogram.
    (N, segment_samples, _) = x.shape
    assert segment_samples % 4 == 0

    y = []
    y.append(x[0, 0:int(segment_samples * 0.75)])
    for i in range(1, N - 1):
      y.append(x[i, int(segment_samples * 0.25):int(segment_samples * 0.75)])
    y.append(x[-1, int(segment_samples * 0.25):])
    y = np.concatenate(y, axis=0)
    return y


def move_data_to_device(x, device):
  if 'float' in str(x.dtype):
    x = torch.Tensor(x)
  elif 'int' in str(x.dtype):
    x = torch.LongTensor(x)
  else:
    return x

  return x.to(device)


def append_to_dict(dict, key, value):
  if key in dict.keys():
    dict[key].append(value)
  else:
    dict[key] = [value]


def forward(model, x, batch_size, debug=False):
  """Forward data to model in mini-batch. 
    
  Args: 
    model: object
    x: (N, segment_samples)
    batch_size: int

  Returns:
    output_dict: dict, e.g. {
      'frame_output': (segments_num, frames_num, classes_num),
      'onset_output': (segments_num, frames_num, classes_num),
      ...}
  """

  output_dict = {}
  device = next(model.parameters()).device

  pointer = 0
  total_segments = int(np.ceil(len(x) / batch_size))

  while True:
    if debug:
      print('Segment {} / {}'.format(pointer, total_segments))
    if pointer >= len(x):
      break

    batch_waveform = move_data_to_device(x[pointer:pointer + batch_size], device)
    pointer += batch_size

    with torch.no_grad():
      model.eval()
      batch_output_dict = model(batch_waveform)

    for key in batch_output_dict:
      append_to_dict(output_dict, key, batch_output_dict[key].data.cpu().numpy())

  for key in output_dict:
    output_dict[key] = np.concatenate(output_dict[key], axis=0)

  return output_dict
