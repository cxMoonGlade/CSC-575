# Reproducing the final project

Run commands from the repository root. Start with the [Python 3.13 setup](../README.md#recognize-a-recording). The tests, saved players and report tables work without datasets, model weights or a GPU.

```bash
.venv/bin/python -m pytest -q
.venv/bin/python report/make_ml_tables.py --check
```

The tests cover the recognizer, metrics, frozen source hashes and sequence decoding. The table check reads [saved inputs](course_completion_2026-12-09/core_evidence.json) from the 16-file and 418-file comparisons. See [BUILD.md](../report/BUILD.md) to rebuild the PDF.

## 1. Templates and controlled tones

For batch recognition, unpack the [GuitarSet v1.1.0](https://zenodo.org/records/3371780) archives `annotation.zip` and `audio_mono-mic.zip` into `docs/datasets/GuitarSet/annotations/` and `docs/datasets/GuitarSet/audio_mono-mic/`, respectively. Keep the [original split](../configs/guitarset_split.json). Progression 3 has already been evaluated.

```bash
.venv/bin/python -m chordrec run --config configs/frozen.json --split development \
  --limit 1 --output runs/windows
.venv/bin/python -m chordrec.note_predict --player --output runs/projection \
  --audio docs/datasets/GuitarSet/audio_mono-mic/01_Funk1-97-C_comp_mic.wav
```

The first command compares the spectral front ends. The second produces a player with performed labels and a prediction CSV. The [IDMT-SMT-Guitar](https://zenodo.org/records/7544110) comparison used the 64 recordings in `dataset4/acoustic_mic/fast`. Its [results](../results/root_optimization/fast/summary.csv) are exploratory because they share pieces with the slow recordings. The acquisition and calibration runners are on `dev`.

The synthetic studies generate their own audio. Inspect the [controlled summary](../results/controlled_study/confirmation_summary.csv) and the [seventh-template summary](../results/seventh_extension/summary.csv), or replay the original design in new directories. The second study reads the original development design from `results/controlled_study`.

```bash
for stage in prepare development confirmation; do
  .venv/bin/python -m chordrec.controlled "$stage" --output runs/controlled \
    --cache runs/controlled_cache || break
done
for stage in prepare development confirmation; do
  .venv/bin/python -m chordrec.seventh_study "$stage" --output runs/sevenths \
    --development-cache runs/controlled_cache --confirmation-cache runs/seventh_cache || break
done
```

## 2. Frozen neural comparison

The original run used Linux, Python 3.12 and a CUDA GPU. Use a separate environment for the [released network](https://github.com/Klangio/guitar-strumming-transcription/tree/929e403f3256b055c1eea27064ae39f36905359e). The restore script checks the [pinned revision and checkpoint](../neural/source.json) and writes to `../external/strumming-model`. Add `--verify-only` to check an existing copy offline.

```bash
python3.12 -m venv --without-pip ../.venv-strumming
.venv/bin/python -m pip --python ../.venv-strumming/bin/python install pip
../.venv-strumming/bin/python -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 \
  -r neural/requirements-inference-lock.txt
.venv/bin/python neural/restore.py
.venv/bin/python -m chordrec.strum_data fetch-metadata
.venv/bin/python -m chordrec.strum_data prepare
.venv/bin/python -m chordrec.strum_data download --split confirmation
```

The following Bash commands reuse the frozen penalties. The adapter verifies the source and manifest hashes before loading the network. Use a new output directory.

```bash
out=$(mktemp -d)
cp results/strumming_comparison/{baseline_selection,hybrid_selection}.json "$out/"
args=(--manifest docs/datasets/klangio_gst/manifest.json --split confirmation --output "$out" --cache "$out/features")
../.venv-strumming/bin/python neural/run_confirmation.py --output "$out/external"
.venv/bin/python -m chordrec.strum_study baseline "${args[@]}" --external "$out/external"
.venv/bin/python -m chordrec.strum_hybrid "${args[@]}" --external "$out/external"
```

Compare `$out/confirmation/{summary,hybrid_summary}.csv` with the [saved comparison](../results/strumming_comparison/confirmation/). The original comparison measured the [end-to-end times](../results/strumming_comparison/timing_confirmation/summary.csv) separately with warm-up and model loading excluded.

## 3. Learned sequences

The [sequence model](../chordrec/structured_sequence.py) uses neural event scores and within-recording ranks of projection changes. Its [ten fitted models](../results/whole_change/structured_sequence/predictions/) cover five source-group folds. The following example decodes the pickup recording in the neural player with its held-out fold. It uses no reference labels.

```bash
.venv/bin/python - <<'PY'
import json
from pathlib import Path
import numpy as np
from chordrec.model import LABELS
from chordrec.structured_sequence import predict

study = Path("results/whole_change/structured_sequence")
fit = json.loads((study / "predictions/fold_4_E_P_sequence.json").read_text())
with np.load(study / "observations/recording_1003_line.npz") as events:
    path = predict(events["neural"], events["rank"], fit)
    for t, label in zip(events["times"], path):
        print(f"{t:.3f}", LABELS[label])
PY
```

For other audio, `chordrec.strum_external` writes event times and 24 chord scores to `events.npz`. Pass the output of `chordrec.projection.extract_projected_features` and the event times to `projection_ranks`. Supply the resulting ranks and the unchanged event scores to `predict`.

The original fitting workflow depended on earlier observations, references and audit records. The local `dev` branch includes the prepared arrays for all 418 files. To use them with `main` without switching branches, extract just these inputs.

```bash
study=results/whole_change/structured_sequence
inputs=$(mktemp -d)
git archive dev "$study/manifest.json" "$study/observations" "$study/targets" | tar -x -C "$inputs"
```

In the Python 3.12 environment, `chordrec.structured_sequence.fit_fold(study_directory, fold)` takes the extracted directory `$inputs/$study` and a fold number from 0 to 4. It fits both models using only training targets and returns their coefficients and held-out paths. The [conditional loss](../results/whole_change/structured_sequence/evaluation/summary.json) and [full-output scores](../results/whole_change/structured_sequence/full_output/summary.json) come from the original evaluation. All 418 files had been examined previously.

The full workflow, original checks and writing audits remain on `dev` under `docs/research/whole_change_2026-12-08/` and `docs/course_completion_2026-12-09/`. The historical checks also need local caches. Replaying the saved design supplies no new independent test data.
