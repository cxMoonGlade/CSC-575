# Full-system runtime

The five frozen systems were timed on all 16 confirmation files, covering 1,026.302 seconds of audio. Each call read the audio and computed its own features, automatic onsets and final chord intervals. All 80 outputs exactly reproduced the saved predictions, including every interval endpoint and label.

| System | Total runtime (s) | Runtime / audio duration |
| --- | ---: | ---: |
| Frame Projection + Viterbi | 6.297 | 0.00614 |
| Projection + librosa onsets, raw | 6.940 | 0.00676 |
| Released joint model | 8.042 | 0.00784 |
| Projection + joint onsets + Viterbi | 14.341 | 0.01397 |
| Projection + librosa onsets + Viterbi | 6.937 | 0.00676 |

The joint-onset combination took 2.07 times as long as the librosa-onset version. Its measured cost includes both Projection and a full pass through the released joint model. The two branches run sequentially; the neural chord head is computed even though the combination uses only onset times. The 0.003-second difference between the two librosa systems is too small to interpret from one round.

## Measurement conditions

The host had an Intel Core Ultra 9 285K and an RTX 5090. Projection and librosa ran on the CPU; the released model ran on CUDA. BLAS, OpenMP and Torch CPU threads were limited to one, including Torch interoperation. The main and external environments remained separate, with librosa 0.11.0 and 0.10.1 respectively.

Each file–method pair ran once, in an order shuffled with seed `20261204`. The external worker kept the model loaded. Joint and combined timings include JSON communication with that worker; no prediction files were written inside the timer. Hashing, scoring, output checks and disk exports were also outside the timer. No saved features or onset arrays were used for prediction. Numerical kernels, the filesystem cache and Projection's in-memory note dictionary could remain warm.

External process startup took 2.737 seconds, including model loading (0.928 seconds) and zero-audio warm-up (0.246 seconds). Before measurement, each complete path also ran once on the first selected recording. Those five path warm-ups took 0.764, 0.461, 0.584, 1.017 and 0.528 seconds, in table order. Startup and warm-up are recorded separately and are not included in the table.

These are descriptive runtimes for the current implementations on one host. Runtime divided by audio duration measures offline processing throughput. It does not measure streaming latency: the neural model uses future context, and both Viterbi methods decode complete sequences.

## Reproduction and checks

The [timing module](../../../chordrec/strum_timing.py) verifies the frozen settings, input hashes and saved interval outputs. It stops on a prediction mismatch. The confirmation run also verified frozen source hashes before and after measurement. The development check used both channels of `recording_2007`; all ten calls matched their saved outputs.

From the project root, use a new output directory:

```bash
.venv/bin/python -m chordrec.strum_timing run \
  --split confirmation \
  --freeze results/strumming_comparison/confirmation_freeze.json \
  --output results/strumming_comparison/timing_confirmation_repeat
```

The default external environment is `../.venv-strumming`, with source and checkpoint under `../external/strumming-model`. The [saved run](../../../results/strumming_comparison/timing_confirmation) contains per-call timings, summary totals, recomputed predictions and a settings file with hardware, package versions, thread limits, job order, source hashes and input hashes. Six focused tests check prediction mismatch detection and rejection of a changed frozen source.
