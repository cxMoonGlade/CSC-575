# Guitar chord recognition

CSC475/575 · Christopher Xu · Solo final project · December 2026

[Final report](report/final_report.pdf) · [LaTeX source](report/final_report.tex) · [Reproduction guide](docs/REPRODUCE.md) · [Report build](report/BUILD.md)

The recognizer converts guitar audio to timed major and minor chords. The project asks how template scores, detected strum times and sequence decoding affect the final labels.

## Recognize a recording

Use Python 3.13 and a new output directory.

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
.venv/bin/python -m chordrec.note_predict --audio path/to/guitar.wav --output runs/guitar
```

Open `runs/guitar/prediction.csv` for start times, end times and labels. The default uses note projection and Viterbi decoding. Add `--config configs/note_nnls.json` to fit note strengths jointly by nonnegative least squares.

Each saved player embeds its audio. Open the HTML file locally to listen and seek through the labels.

| Example | What to compare |
| --- | --- |
| [GuitarSet player](results/root_optimization/demo_projection/playback.html) · [CSV](results/root_optimization/demo_projection/prediction.csv) | Long-window spectral features and note projection |
| [Synthetic pairs](results/controlled_study/demo/playback.html) | The same notes with and without a seventh, under three decoding settings |
| [Strumming comparison](results/strumming_comparison/presentation/confirmation_2_recording_1003_line.html) | Template labels, simple and neural onsets, and the complete neural model |

## What changed the predictions?

**Template scores.** On [119 GuitarSet development recordings](results/decoder_calibration/development/summary.csv), note projection improved duration accuracy from 71.97% to 78.02% over the long-window baseline. On [fast IDMT](results/decoder_calibration/idmt_fast/summary.csv), it improved overall accuracy, but the time spent on same-root major/minor errors rose from 19.07 to 27.41 seconds. A seventh-chord example motivated a controlled test of third strength.

Across [1,728 synthetic sequences in matched pairs](results/controlled_study/confirmation_summary.csv), a seventh weakened the correct major/minor margin without reversing it inside events. Other roots could still win. On a [separate synthetic comparison](results/seventh_extension/summary.csv), adding seventh templates raised accuracy from 79.91% to 96.21%. Accuracy fell to zero on major-sixth inputs and from 67.80% to 66.78% on [fast IDMT](results/seventh_guitar/idmt_fast/summary.csv). The default keeps the triad templates.

**Strum timing.** The project adapted a [released neural model](https://github.com/Klangio/guitar-strumming-transcription/tree/929e403f3256b055c1eea27064ae39f36905359e) with frozen weights. On [eight performances recorded on two channels](results/strumming_comparison/confirmation/summary.csv), learned onsets raised projection accuracy from 87.70% to [89.09%](results/strumming_comparison/confirmation/hybrid_summary.csv). The complete network reached 91.23% and took [8.04 seconds versus 14.34 seconds](results/strumming_comparison/timing_confirmation/summary.csv) for the hybrid across 16 files, excluding model loading and warm-up. The network had prior exposure to this corpus.

**Sequence learning.** A [separate model](chordrec/structured_sequence.py) learned two coefficients for neural scores and switching, plus a third for projection changes in the combined model. Five folds kept 145 source groups intact. Projection lowered [conditional loss](results/whole_change/structured_sequence/evaluation/summary.json) on both datasets. Both sequence models still lost accuracy and previously matched chord changes against the original network.

| Duration accuracy on previously examined audio | Original network | Neural sequence | Neural + projection sequence |
| --- | ---: | ---: | ---: |
| Klangio, 162 files | 93.02% | 91.99% | 92.11% |
| IDMT, 256 files | 65.10% | 54.81% | 55.01% |

The [full comparison](results/whole_change/structured_sequence/full_output/summary.json) includes the earlier 16 files. These results describe exposed recordings.

## Repository

`main` contains the recognizer, the three comparisons, focused tests and the final report. `dev` retains the exploratory methods, historical runners, full test suites, progress report and additional examples. Datasets, checkpoints and large intermediate caches stay local.
