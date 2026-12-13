# Guitar chord recognition

```bash
python -m pip install -r requirements.txt
python -m chordrec --audio guitar.wav --output runs/guitar
```

The default uses note projection and Viterbi decoding. Each run writes `prediction.csv` with start time, end time and chord label. Choose a new output directory. Other template options are `--method long`, `--method nnls` and `--method seventh`.

For the frozen [Klangio model](https://github.com/Klangio/guitar-strumming-transcription/tree/929e403f3256b055c1eea27064ae39f36905359e), use the separate CUDA environment and pass `--network ../external/strumming-model`. Add `--fit PATH` to decode with saved sequence coefficients.

The `dev` branch holds the model setup, fitted coefficients, experiments, tests and report. See `git show dev:docs/REPRODUCE.md` for the full workflow.
