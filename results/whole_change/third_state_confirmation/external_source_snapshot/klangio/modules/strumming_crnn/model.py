# system imports
import math

# additional imports
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchlibrosa.stft import Spectrogram, LogmelFilterBank


def init_layer(layer):
  """Initialize a Linear or Convolutional layer. """
  nn.init.xavier_uniform_(layer.weight)

  if hasattr(layer, 'bias'):
    if layer.bias is not None:
      layer.bias.data.fill_(0.)


def init_bn(bn):
  """Initialize a Batchnorm layer. """
  bn.bias.data.fill_(0.)
  bn.weight.data.fill_(1.)


def init_gru(rnn):
  """Initialize a GRU layer. """

  def _concat_init(tensor, init_funcs):
    (length, fan_out) = tensor.shape
    fan_in = length // len(init_funcs)

    for (i, init_func) in enumerate(init_funcs):
      init_func(tensor[i * fan_in:(i + 1) * fan_in, :])

  def _inner_uniform(tensor):
    fan_in = nn.init._calculate_correct_fan(tensor, 'fan_in')
    nn.init.uniform_(tensor, -math.sqrt(3 / fan_in), math.sqrt(3 / fan_in))

  for i in range(rnn.num_layers):
    _concat_init(getattr(rnn, 'weight_ih_l{}'.format(i)),
                 [_inner_uniform, _inner_uniform, _inner_uniform])
    torch.nn.init.constant_(getattr(rnn, 'bias_ih_l{}'.format(i)), 0)

    _concat_init(getattr(rnn, 'weight_hh_l{}'.format(i)),
                 [_inner_uniform, _inner_uniform, nn.init.orthogonal_])
    torch.nn.init.constant_(getattr(rnn, 'bias_hh_l{}'.format(i)), 0)


class ConvBlock(nn.Module):

  def __init__(self, in_channels, out_channels, momentum):
    super().__init__()

    self.conv1 = nn.Conv2d(
        in_channels=in_channels,
        out_channels=out_channels,
        kernel_size=(3, 3),
        stride=(1, 1),
        padding=(1, 1),
        bias=False,
    )

    self.conv2 = nn.Conv2d(
        in_channels=out_channels,
        out_channels=out_channels,
        kernel_size=(3, 3),
        stride=(1, 1),
        padding=(1, 1),
        bias=False,
    )

    self.bn1 = nn.BatchNorm2d(out_channels, momentum)
    self.bn2 = nn.BatchNorm2d(out_channels, momentum)

    self.init_weight()

  def init_weight(self):
    init_layer(self.conv1)
    init_layer(self.conv2)
    init_bn(self.bn1)
    init_bn(self.bn2)

  def forward(self, input, pool_size=(2, 2), pool_type='avg'):
    """
        Args:
          input: (batch_size, in_channels, time_steps, freq_bins)
        Outputs:
          output: (batch_size, out_channels, classes_num)
        """

    x = F.relu(self.bn1(self.conv1(input)))
    x = F.relu(self.bn2(self.conv2(x)))

    if pool_type == 'avg':
      x = F.avg_pool2d(x, kernel_size=pool_size)

    return x


class AcousticModelCRnn8Dropout(nn.Module):

  def __init__(self, classes_num, midfeat, momentum):
    super().__init__()

    self.conv_block1 = ConvBlock(in_channels=1, out_channels=48, momentum=momentum)
    self.conv_block2 = ConvBlock(in_channels=48, out_channels=64, momentum=momentum)
    self.conv_block3 = ConvBlock(in_channels=64, out_channels=96, momentum=momentum)
    self.conv_block4 = ConvBlock(in_channels=96, out_channels=128, momentum=momentum)

    self.fc5 = nn.Linear(midfeat, 768, bias=False)
    self.bn5 = nn.BatchNorm1d(768, momentum=momentum)

    self.gru = nn.GRU(input_size=768,
                      hidden_size=256,
                      num_layers=2,
                      bias=True,
                      batch_first=True,
                      dropout=0.,
                      bidirectional=True)

    self.fc = nn.Linear(512, classes_num, bias=True)

    self.init_weight()

  def init_weight(self):
    init_layer(self.fc5)
    init_bn(self.bn5)
    init_gru(self.gru)
    init_layer(self.fc)

  def forward(self, input):
    """
    Args:
      input: (batch_size, channels_num, time_steps, freq_bins)
    Outputs:
      output: (batch_size, time_steps, classes_num)
    """

    x = self.conv_block1(input, pool_size=(1, 2), pool_type='avg')
    x = F.dropout(x, p=0.2, training=self.training)
    x = self.conv_block2(x, pool_size=(1, 2), pool_type='avg')
    x = F.dropout(x, p=0.2, training=self.training)
    x = self.conv_block3(x, pool_size=(1, 2), pool_type='avg')
    x = F.dropout(x, p=0.2, training=self.training)
    x = self.conv_block4(x, pool_size=(1, 2), pool_type='avg')
    x = F.dropout(x, p=0.2, training=self.training)

    x = x.transpose(1, 2).flatten(2)
    x = F.relu(self.bn5(self.fc5(x).transpose(1, 2)).transpose(1, 2))
    x = F.dropout(x, p=0.5, training=self.training)

    (x, _) = self.gru(x)
    x = F.dropout(x, p=0.5, training=self.training)
    output = torch.sigmoid(self.fc(x))
    return output


class RegressionCRNN(nn.Module):

  def __init__(self,
               frames_per_second,
               classes_num: int = 3,
               gru_hidden_size: int = 64,
               fc_size: int = 128,
               second_gru: bool = True):
    super().__init__()

    self.second_gru = second_gru
    sample_rate = 16000
    window_size = 2048
    hop_size = sample_rate // frames_per_second
    mel_bins = 229
    fmin = 30
    fmax = sample_rate // 2

    window = 'hann'
    center = True
    pad_mode = 'reflect'
    ref = 1.0
    amin = 1e-10
    top_db = None

    midfeat = 1792
    momentum = 0.01

    # Spectrogram extractor
    self.spectrogram_extractor = Spectrogram(
        n_fft=window_size,
        hop_length=hop_size,
        win_length=window_size,
        window=window,
        center=center,
        pad_mode=pad_mode,
        freeze_parameters=True,
    )

    # Logmel feature extractor
    self.logmel_extractor = LogmelFilterBank(
        sr=sample_rate,
        n_fft=window_size,
        n_mels=mel_bins,
        fmin=fmin,
        fmax=fmax,
        ref=ref,
        amin=amin,
        top_db=top_db,
        freeze_parameters=True,
    )

    self.bn0 = nn.BatchNorm2d(mel_bins, momentum)

    self.reg_onset_model = AcousticModelCRnn8Dropout(classes_num, midfeat, momentum)

    if self.second_gru:
      self.reg_onset_gru = nn.GRU(input_size=classes_num,
                                  hidden_size=gru_hidden_size,
                                  num_layers=1,
                                  bias=True,
                                  batch_first=True,
                                  dropout=0.,
                                  bidirectional=True)
      self.reg_onset_fc = nn.Linear(fc_size, classes_num, bias=True)

    self.init_weight()

  def init_weight(self):
    init_bn(self.bn0)

    if self.second_gru:
      init_gru(self.reg_onset_gru)
      init_layer(self.reg_onset_fc)

  def forward(self, input):
    """
    Args:
      input: (batch_size, data_length)
    Outputs:
      output_dict: dict, {
        'reg_onset_output': (batch_size, time_steps, classes_num),
        'reg_offset_output': (batch_size, time_steps, classes_num),
        'frame_output': (batch_size, time_steps, classes_num)
      }
    """

    x = self.spectrogram_extractor(input)  # (batch_size, 1, time_steps, freq_bins)
    x = self.logmel_extractor(x)  # (batch_size, 1, time_steps, mel_bins)

    x = x.transpose(1, 3)
    x = self.bn0(x)
    x = x.transpose(1, 3)

    reg_onset_output = self.reg_onset_model(x)  # (batch_size, time_steps, classes_num)

    # Use velocities to condition onset regression

    if self.second_gru:
      (x, _) = self.reg_onset_gru(reg_onset_output)
      # x = torch.cat((reg_onset_output, (reg_onset_output**0.5)), dim=2)
      # (x, _) = self.reg_onset_gru(x)
      x = F.dropout(x, p=0.5, training=self.training)
      reg_onset_output = torch.sigmoid(self.reg_onset_fc(x))
      # shape: (batch_size, time_steps, classes_num)

    output_dict = {
        'reg_onset_output': reg_onset_output,
    }

    return output_dict


class RegressionWithChordsCRNN(nn.Module):

  def __init__(
      self,
      frames_per_second,
      classes_num_strums: int = 3,
      classes_num_chords: int = 24,
  ):
    super().__init__()

    sample_rate = 16000
    window_size = 2048
    hop_size = sample_rate // frames_per_second
    mel_bins = 229
    fmin = 30
    fmax = sample_rate // 2

    window = 'hann'
    center = True
    pad_mode = 'reflect'
    ref = 1.0
    amin = 1e-10
    top_db = None

    midfeat = 1792
    momentum = 0.01

    # Spectrogram extractor
    self.spectrogram_extractor = Spectrogram(
        n_fft=window_size,
        hop_length=hop_size,
        win_length=window_size,
        window=window,
        center=center,
        pad_mode=pad_mode,
        freeze_parameters=True,
    )

    # Logmel feature extractor
    self.logmel_extractor = LogmelFilterBank(
        sr=sample_rate,
        n_fft=window_size,
        n_mels=mel_bins,
        fmin=fmin,
        fmax=fmax,
        ref=ref,
        amin=amin,
        top_db=top_db,
        freeze_parameters=True,
    )

    self.bn0 = nn.BatchNorm2d(mel_bins, momentum)

    self.reg_strums_model = AcousticModelCRnn8Dropout(classes_num_strums, midfeat, momentum)
    self.chords_model = AcousticModelCRnn8Dropout(classes_num_chords, midfeat, momentum)

    self.chords_gru = nn.GRU(input_size=classes_num_strums + classes_num_chords,
                             hidden_size=256,
                             num_layers=1,
                             bias=True,
                             batch_first=True,
                             dropout=0.,
                             bidirectional=True)
    self.chords_fc = nn.Linear(512, classes_num_chords, bias=True)

    self.init_weight()

  def init_weight(self):
    init_bn(self.bn0)
    init_gru(self.chords_gru)
    init_layer(self.chords_fc)

  def forward(self, input):
    x = self.spectrogram_extractor(input)  # (batch_size, 1, time_steps, freq_bins)
    x = self.logmel_extractor(x)  # (batch_size, 1, time_steps, mel_bins)

    x = x.transpose(1, 3)
    x = self.bn0(x)
    x = x.transpose(1, 3)

    reg_strums_output = self.reg_strums_model(x)  # (batch_size, time_steps, classes_num_strums)
    chords_output = self.chords_model(x)  # (batch_size, time_steps, classes_num_chords)

    x = torch.cat((chords_output, reg_strums_output),
                  dim=2)  # shape: (batch_size, time_steps, classes_num_chords + classes_num_strums)
    (x, _) = self.chords_gru(x)
    x = F.dropout(x, p=0.5, training=self.training)
    chords_output = torch.sigmoid(
        self.chords_fc(x))  # shape: (batch_size, time_steps, classes_num_chords)

    output_dict = {
        'reg_strums_output': reg_strums_output,
        'chords_output': chords_output,
    }

    return output_dict
