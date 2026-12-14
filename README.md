# Guitar Chord Recognition: Templates and Learned Sequences

Start at [`recognize()`](chordrec/note_predict.py). Each run takes one guitar recording and writes `prediction.csv` with `start` and `end` in seconds and a chord `label`. Consecutive identical labels form one interval. `N` means no chord.

| Stage | Code to open | How the recognizer chooses a chord |
| --- | --- | --- |
| 1. Templates | [templates.py](chordrec/templates.py) | Project each frame onto 60 notes. Fold the notes into 12 pitch classes (chroma) and score 24 triads. Viterbi decoding penalizes each change by four points. |
| 2. Frozen network | [neural.py](chordrec/neural.py) | The [Klangio model](https://github.com/Klangio/guitar-strumming-transcription/tree/929e403f3256b055c1eea27064ae39f36905359e) detects strums and scores 24 chords. Pick the highest score at each strum. |
| 3. Learned sequence | [structured_sequence.py](chordrec/structured_sequence.py) | Keep Stage 2 strum times and scores. Rank the changes in average chroma between adjacent strums. Viterbi decoding uses these ranks and the learned weights to choose a chord sequence. |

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
