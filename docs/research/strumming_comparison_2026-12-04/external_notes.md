# Released strumming model: saved inference

The released Klangio model ran on 16 development and 16 confirmation audio files. Each split contains eight performances, each recorded through a phone and a pickup. Outputs are in [`external/development`](../../../results/strumming_comparison/external/development) and [`external/confirmation`](../../../results/strumming_comparison/external/confirmation). Confirmation inference began at 03:04:40 UTC on 4 December 2026, after the comparison choices were frozen at 03:04:08 UTC. Source, adapter and checkpoint hashes matched the freeze record before and after inference.

## Source and environment

The [official implementation](https://github.com/Klangio/guitar-strumming-transcription) is pinned to commit `929e403f3256b055c1eea27064ae39f36905359e`. All nine Python files match their Git blob hashes. The checkpoint contains 134,344,202 bytes and matches its published LFS SHA256, `80297850d7d2150093d5ae2bcb090466566ad24fa835a5c1e67f16ca38a3ea44`. It was loaded with `weights_only=True`.

The separate environment is `/home/cx/Documents/csc475/.venv-strumming`, using Python 3.12, PyTorch 2.11.0+cu128, librosa 0.10.1 and PyTorch Lightning 2.6.6. The existing project environment was preserved. [Setup instructions](external_setup.md), source hashes, the dependency lock and both run scripts are included in this directory; model weights remain outside the repository.

The repository describes this checkpoint as synthetic pretraining followed by phone/pickup fine-tuning. It differs from the paper's best joint-training configuration. The public training script uses the named test split for validation and checkpoint selection. Results on this corpus therefore describe the released model on previously used material; reserving labels from our own method development does not establish an independent test of the pretrained model. [Paper, §§4–5](https://arxiv.org/html/2508.07973v1); [training recipe](https://github.com/Klangio/guitar-strumming-transcription/blob/929e403f3256b055c1eea27064ae39f36905359e/scripts/train_phone.py).

## Saved predictions

The [adapter](../../../chordrec/strum_external.py) retains the official 16-kHz loading, 10-second windows with 50% overlap, deframing and onset threshold 0.3. The bidirectional network uses future context. Its internal spectrogram has 229 Mel bands and a 100-Hz frame rate. Chord scores are independent sigmoid outputs, not normalized categorical probabilities.

Each audio directory contains:

| File | Content |
| --- | --- |
| `raw_outputs.npz` | Official deframed chord/strum scores and event output, including padding |
| `frames.npz` | Frame centres before the true audio end, 24 chord scores and three strum scores |
| `events.npz`, `events.csv` | Automatic event times, directions, chord labels, frame indices and event chord scores |
| `prediction.csv` | Held event labels, merged when repeated; `N` before the first event |
| `metadata.json` | Source/audio hashes, frame counts, duration, settings and phase timings |

Chord order is C through B major, then C through B minor, matching the project's first 24 labels. Event scores are sampled at rounded event indices, as in the source. Event intervals start at event times rather than frame midpoints. The final event label is held to the audio end; scoring uses the shared reference mask. The source slices frame output using an audio-sample count, so padding usually remains. The adapter preserves that raw output and separately crops exported frames and events to the real duration.

## Runtime and checks

The RTX 5090 runs took **7.435 seconds** for development and **8.053 seconds** for confirmation, including audio loading/resampling, framing, network execution and interval construction. Model loading took 0.951 and 0.943 seconds, respectively; zero-audio warm-up took 0.246 seconds for each run. Hashing, scoring and file writing are excluded. GPU work was synchronized. Torch CPU threads were set to one; BLAS threads were not separately limited. Hardware differs from that used for the traditional recognizer, so these timings describe the two implementations without isolating an algorithmic speed difference.

Ten adapter tests passed. A separate call to the unmodified official `predict()` on `recording_2007_phone` reproduced all 181 raw event times, directions and labels exactly. The check is saved as `official_predict_check.json` in the external source directory.

## Reproduction

From the project root, use the separate environment and a new output directory:

```bash
../.venv-strumming/bin/python -m chordrec.strum_external \
  --source ../external/strumming-model \
  --checkpoint ../external/strumming-model/checkpoints/wc/step=19000-f1=0.8225.ckpt \
  --audio docs/datasets/klangio_gst/audio/recording_2007_phone.wav \
  --output results/strumming_comparison/external/repeat_example \
  --device cuda --threads 1
```

`--audio` accepts several files and reuses the model. The external `run_development.py` and `run_confirmation.py` scripts select both channels of their respective manifest records. The latter verifies the saved freeze before and after inference and requires a new output directory.
