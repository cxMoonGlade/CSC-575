# system imports
import logging

# additional imports
import numpy as np

# internal imports
from .config import HParams


class Augmentor(object):

  def __init__(self, hparams: HParams):
    """Data augmentor."""

    self.sample_rate = hparams.sample_rate
    self.random_state = np.random.RandomState(1234)

  def augment(self, x):
    import sox
    clip_samples = len(x)

    logger = logging.getLogger('sox')
    logger.propagate = False

    tfm = sox.Transformer()
    tfm.set_globals(verbosity=0)

    tfm.pitch(self.random_state.uniform(-0.1, 0.1, 1)[0])
    tfm.contrast(self.random_state.uniform(0, 100, 1)[0])

    tfm.equalizer(frequency=self.loguniform(32, 4096, 1)[0],
                  width_q=self.random_state.uniform(1, 2, 1)[0],
                  gain_db=self.random_state.uniform(-30, 10, 1)[0])

    tfm.equalizer(frequency=self.loguniform(32, 4096, 1)[0],
                  width_q=self.random_state.uniform(1, 2, 1)[0],
                  gain_db=self.random_state.uniform(-30, 10, 1)[0])

    tfm.reverb(reverberance=self.random_state.uniform(0, 70, 1)[0])

    aug_x = tfm.build_array(input_array=x, sample_rate_in=self.sample_rate)
    aug_x = pad_truncate_sequence(aug_x, clip_samples)

    return np.copy(aug_x)

  def loguniform(self, low, high, size):
    return np.exp(self.random_state.uniform(np.log(low), np.log(high), size))


def pad_truncate_sequence(x, max_len):
  if len(x) < max_len:
    return np.concatenate((x, np.zeros(max_len - len(x))))
  else:
    return x[0:max_len]
