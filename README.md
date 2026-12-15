# Guitar Chord Recognition: Templates and Learned Sequences

Start at [`recognize()`](chordrec/note_predict.py). Each run takes one guitar recording and writes `prediction.csv` with `start` and `end` in seconds and a chord `label`. Consecutive identical labels form one interval. `N` means no chord.

| Stage | Code to open | How the recognizer chooses a chord |
| --- | --- | --- |
| 1. Templates | [templates.py](chordrec/templates.py) | Compute 12 pitch classes from the STFT. Pick the major or minor triad with the highest cosine similarity in each frame. |
| 2. Frozen network | [neural.py](chordrec/neural.py) | The [Klangio model](https://github.com/Klangio/guitar-strumming-transcription/tree/929e403f3256b055c1eea27064ae39f36905359e) detects strums and scores 24 chords. Pick the highest score at each strum. |
| 3. Learned sequence | [structured_sequence.py](chordrec/structured_sequence.py) | Use Stage 1 chroma and Stage 2 strum times and scores. Rank the chroma changes between strums. Viterbi decoding chooses the highest-scoring chord sequence. |

Stage 1 follows the [FMP §5.2 STFT example](https://www.audiolabs-erlangen.de/resources/MIR/FMP/C5/C5S2_ChordRec_Templates.html). At 22,050 Hz a 4,096-sample Hann window advances by 2,048 samples. The recognizer applies log compression to the power spectrum and computes L2-normalized chroma at fixed tuning. It assigns `N` when the chroma norm before normalization falls below 0.0001. Each frame is classified independently.

Stage 3 calls the same `features()` as Stage 1. It averages the 12 chroma values over each strum interval, weighting frames by their overlap with that interval. The rank of the cosine distance between adjacent averages tells the decoder how much the sound changed. The decoder also uses the 24 network scores at each strum. It never reads the Stage 1 chord labels.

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

git show dev:results/standard_chroma/stage3/predictions/fold_4_E_P_sequence.json > runs/neural/fit.json
"$python_gpu" -m chordrec --audio "$audio" --network "$network" --fit runs/neural/fit.json --output runs/sequence
```

## Which results belong to this code?

The five-fold rerun on 418 previously examined recordings used the same folds and frozen network scores as the original study. On both datasets the new Stage 3 slightly improved duration accuracy over the sequence model without chroma. The frozen network alone had the highest accuracy. See `git show dev:experiments/standard_chroma/README.md` for the comparison and rerun commands.

The original report and weights on `dev` use a different chroma representation. To replay the older Stage 3, use commit `d7b557e` with the fits in `dev:results/whole_change/structured_sequence/predictions/`. Commit `f2a563d` also contains the earlier Stage 1 projection baseline.
