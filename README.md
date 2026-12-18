# Guitar chord recognition from frames and strums

[Open the notebook](notebooks/Guitar-Chord-Recognition.ipynb) to see why the sequence model removes an extra G major in one recording and misses a real B minor in another. It also reconstructs Table 3 from saved results.

The program reads one guitar recording and writes `prediction.csv`. Each row gives a chord label and its start and end times in seconds. The program merges consecutive identical labels. `N` means no chord.

The [main history](https://github.com/cxMoonGlade/CSC-575/commits/main/) follows the recognizer from the proposal to the three stages below. The [dev history](https://github.com/cxMoonGlade/CSC-575/commits/dev/) includes the experiments, training code and saved results. Use the [December comparison](https://github.com/cxMoonGlade/CSC-575/tree/dev/experiments/standard_chroma) and the tables below for the submitted report.

## How the three stages work

Start with [recognize()](chordrec/note_predict.py). Each stage can produce a timeline for the same recording.

| Stage | How it chooses the chord |
| --- | --- |
| [1. Templates](chordrec/templates.py) | Group notes across octaves into twelve pitch classes. In each frame, choose the closest of 24 major and minor chords. |
| [2. Frozen network](chordrec/neural.py) | Use the [Klangio model](https://github.com/Klangio/guitar-strumming-transcription/tree/929e403f3256b055c1eea27064ae39f36905359e) to detect each strum. Keep the chord with the highest score until the next strum. The released weights stay fixed. |
| [3. Learned sequence](chordrec/structured_sequence.py) | Combine the network scores with changes in note strengths from Stage 1. The Viterbi algorithm chooses the sequence with the highest total score after subtracting the cost of each change. |

Stage 1 follows the [FMP example](https://www.audiolabs-erlangen.de/resources/MIR/FMP/C5/C5S2_ChordRec_Templates.html). At 22,050 Hz a Hann window covers 4,096 samples and advances by 2,048. The program compresses the power spectrum and computes chroma with a fixed tuning offset of zero. It assigns `N` if the chroma vector has length below 0.0001 before normalization.

Stage 3 averages the twelve chroma values over each strum interval, weighting each frame by time overlap. It ranks the cosine distances between adjacent averages within the recording. Larger changes in the notes make a chord change less costly. For each fold I fitted three weights on the other four folds. All versions of a piece or performance stayed together.

## Find the results in the report

I compared the three stages on 418 recordings I had examined during development. Of these, 392 contributed scored audio. The frozen network led the three stages in duration accuracy. On IDMT, Stage 3 reduced changes within sustained chords from 2,103 to 227 but lost 257 of the network's 467 correct changes. These results cannot establish accuracy on new music.

| Table 3 method | Implementation on dev | Saved results on dev |
| --- | --- | --- |
| Three stages and fixed cost | [Fit the sequence weights](https://github.com/cxMoonGlade/CSC-575/blob/dev/experiments/standard_chroma/refit.py) | [Stage comparison](https://github.com/cxMoonGlade/CSC-575/blob/dev/results/standard_chroma/stage3/summary.csv) |
| Selective | [Correct isolated labels](https://github.com/cxMoonGlade/CSC-575/blob/dev/experiments/standard_chroma/error_analysis.py) | [Selective and Rescore](https://github.com/cxMoonGlade/CSC-575/blob/dev/results/standard_chroma/rescore/summary.csv) |
| Rescore | [Score all 24 chords](https://github.com/cxMoonGlade/CSC-575/blob/dev/experiments/standard_chroma/rescore.py) | [Results by recording](https://github.com/cxMoonGlade/CSC-575/blob/dev/results/standard_chroma/rescore/per_recording.csv) |
| Local and Adaptive | [Choose between two proposed chords](https://github.com/cxMoonGlade/CSC-575/blob/dev/experiments/standard_chroma/adaptive.py) | [Results by dataset](https://github.com/cxMoonGlade/CSC-575/blob/dev/results/standard_chroma/adaptive/summary.csv) |

For the first four rows of Table 3 use `stage1`, `joint_model`, `E_sequence` and `stage3_fmp` in that order. The `E_P_sequence` row in the summary uses the earlier projection features. For Sections 3 and 4 see the [paired chords](https://github.com/cxMoonGlade/CSC-575/blob/dev/results/controlled_study/confirmation_summary.csv), [seventh chord templates](https://github.com/cxMoonGlade/CSC-575/blob/dev/results/seventh_extension/summary.csv) and [strum timing comparison](https://github.com/cxMoonGlade/CSC-575/tree/dev/results/strumming_comparison/confirmation).

## Read the CSV files after cloning

Run these commands from a normal clone on `main`. A clone made with `--single-branch` needs `git fetch origin dev:refs/remotes/origin/dev` first. Reading the tables requires no Python environment or recordings.

```bash
git log --oneline --graph main origin/dev
git show origin/dev:results/standard_chroma/stage3/summary.csv
git show origin/dev:results/standard_chroma/rescore/summary.csv
git show origin/dev:results/standard_chroma/adaptive/summary.csv
```

## Run the notebook

From the same clone on `main`, run the following in a Python environment with Git available. Open the notebook in JupyterLab and run all cells. The examples use saved scores and a few chroma vectors from the original run. You can check the calculations without a GPU or the audio files.

```bash
python -m pip install -r requirements.txt
python -m pip install jupyterlab matplotlib
python -m jupyter lab notebooks/Guitar-Chord-Recognition.ipynb
```

## Run the recognizer

Use a guitar recording named `guitar.wav` or substitute your own file. Choose a new output directory for each run. For Stage 1 use Python 3.10 or later.

```bash
python -m pip install -r requirements.txt
python -m chordrec --audio guitar.wav --output runs/templates
```

Stages 2 and 3 use the released network. The following commands use Linux, Python 3.12 and a CUDA GPU. Run them from `main`. The first command checks out the experiment files beside the current clone. The restore script downloads the model source and checkpoint and checks their hashes.

```bash
git worktree add --detach ../CSC-575-dev origin/dev
python3.12 -m venv ../.venv-strumming
python_gpu=../.venv-strumming/bin/python
"$python_gpu" -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 -r ../CSC-575-dev/neural/requirements-inference-lock.txt
"$python_gpu" ../CSC-575-dev/neural/restore.py
network=../external/strumming-model
fit=../CSC-575-dev/results/standard_chroma/stage3/predictions/fold_4_E_P_sequence.json
"$python_gpu" -m chordrec --audio guitar.wav --network "$network" --output runs/neural
"$python_gpu" -m chordrec --audio guitar.wav --network "$network" --fit "$fit" --output runs/sequence
```

The example uses fold 4. Its JSON file specifies `chroma_stft_fmp` and lists the recordings held out of that fit. The reported comparison used a separate fit for each fold. Repeating the full study also requires the audio, annotations and intermediate files described in the [experiment notes](https://github.com/cxMoonGlade/CSC-575/blob/dev/experiments/standard_chroma/README.md). Replace the paths in those notes with your local paths.
