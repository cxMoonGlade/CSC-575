# Guitar Chord Recognition: Templates and Learned Sequences

Start at [`recognize()`](chordrec/note_predict.py). Each run takes one guitar recording and writes `prediction.csv` with `start` and `end` in seconds and a chord `label`. Consecutive identical labels form one interval. `N` means no chord.

| Stage | Code to open | How the recognizer chooses a chord |
| --- | --- | --- |
| 1. Templates | [templates.py](chordrec/templates.py) | Compute 12 pitch classes from the STFT. Pick the major or minor triad with the highest cosine similarity in each frame. |
| 2. Frozen network | [neural.py](chordrec/neural.py) | The [Klangio model](https://github.com/Klangio/guitar-strumming-transcription/tree/929e403f3256b055c1eea27064ae39f36905359e) detects strums and scores 24 chords. Pick the highest score at each strum. |
| 3. Learned sequence | [structured_sequence.py](chordrec/structured_sequence.py) | Keep Stage 2 strum times and scores. Recompute projected chroma from the WAV using the 60 note profiles used in training. Viterbi decoding combines the network scores and the ranks of changes in projected chroma. |

Stage 1 follows the [FMP §5.2 STFT example](https://www.audiolabs-erlangen.de/resources/MIR/FMP/C5/C5S2_ChordRec_Templates.html). At 22,050 Hz a 4,096-sample Hann window advances by 2,048 samples. The recognizer applies log compression to the power spectrum and computes L2-normalized chroma at fixed tuning. It assigns `N` when the chroma norm before normalization falls below 0.0001. Each frame is classified independently.

Stage 1 is a teaching baseline. The report on `dev` evaluated a separate projection baseline with a four-point switch penalty. See commit `f2a563d` for the earlier walkthrough implementation. Stage 3 still uses an 8,192-sample window and a 512-sample hop for its own features.

## Run a recording

Choose a new output directory for each run. Stage 1 needs only the packages in `requirements.txt`.

```bash
python -m pip install -r requirements.txt
python -m chordrec --audio guitar.wav --output runs/templates
```

Stages 2 and 3 use the separate CUDA environment described in section 2 of `git show dev:docs/REPRODUCE.md`. The example uses the weights from fold 4, which held out `recording_1003_line.wav`.

```bash
audio=docs/datasets/klangio_gst/audio/recording_1003_line.wav
network=../external/strumming-model
python_gpu=../.venv-strumming/bin/python
"$python_gpu" -m chordrec --audio "$audio" --network "$network" --output runs/neural

git show dev:results/whole_change/structured_sequence/predictions/fold_4_E_P_sequence.json > runs/neural/fit.json
"$python_gpu" -m chordrec --audio "$audio" --network "$network" --fit runs/neural/fit.json --output runs/sequence
```

The `dev` branch contains the training code (`fit_fold` in `chordrec/structured_sequence.py`), comparison experiments, tests and final report.
