# Reproducing the earlier experiments

For the final comparison, use the [notebook on main](https://github.com/cxMoonGlade/CSC-575/blob/main/notebooks/Guitar-Chord-Recognition.ipynb) and the [experiments on dev](../../experiments/standard_chroma/README.md). The notebook reads the saved scores without any local audio.

Run the commands below from the root of a `dev` checkout. They cover the template study, the frozen neural comparison and the sequence model with note projection.

## Checks from the original run

The [check script](check_reproduction.py) and [record](reproduction_checks.json) document the original local environments, caches and players. The public copy omits the private submission files and embedded Klangio recordings. A fresh clone cannot repeat all of these checks.

## Environments and inputs

| Path | Environment used here | Required inputs |
| --- | --- | --- |
| Template recognition and controlled study | `.venv/bin/python`, Python 3.13.13; NumPy 2.5.4, librosa 0.11.0 | Synthetic study generates its audio; recorded-guitar runs require GuitarSet or IDMT. |
| Frozen neural comparison | Traditional branches use `.venv`; released neural model uses `../.venv-strumming/bin/python`, Python 3.12.3 | Klangio annotations/audio and the pinned source/checkpoint. |
| Learned sequence combination, n24 | `../.venv-strumming/bin/python`; NumPy 2.5.5, SciPy 1.18.1, Numba 0.68.1, llvmlite 0.50.0, mir_eval 0.8.2 | Existing E/P observations, cell targets, references and audited upstream caches. |

Both installed environments passed `pip check`. For a new main environment, use Python 3.13 and [requirements-lock.txt](../../requirements-lock.txt). The [neural setup guide](../research/strumming_comparison_2026-12-04/external_setup.md) gives the separate Python 3.12 installation and pinned inference lock. The environments have different NumPy versions; n24 checks its saved versions before use. A clean installation was not repeated for this delivery.

[Data resources](../resources.md) provide GuitarSet and IDMT acquisition instructions. The [Klangio data guide](../research/strumming_comparison_2026-12-04/data_notes.md) records the frozen catalog, selection and downloads. No datasets or models were downloaded during this delivery.

## 1. Template baseline and controlled experiment

Inspect the completed [controlled results](../../results/controlled_study/README.md), [confirmation table](../../results/controlled_study/confirmation_summary.csv) and [independent validation](../research/finalization_2026-12-03/controlled_validation.json). The check verifies the completion hashes and the recorded 1,728 confirmation sequences.

The original reproducible flow is:

```bash
.venv/bin/python -m chordrec.controlled prepare --output results/controlled_repeat
.venv/bin/python -m chordrec.controlled development --output results/controlled_repeat --cache /tmp/chord-repeat-cache
.venv/bin/python -m chordrec.controlled confirmation --output results/controlled_repeat --cache /tmp/chord-repeat-cache
```

These commands generate and evaluate the full synthetic design; they were not rerun during delivery. Choose unused output/cache directories. To recognize a separate audio file, the existing entry point is:

```bash
.venv/bin/python -m chordrec.note_predict --audio path/to/audio.wav \
  --config configs/note_projection.json --output results/my_audio
```

Only `--help` was exercised here; the saved predictions remain unchanged.

## 2. Frozen neural comparison

The [comparison guide](../../results/strumming_comparison/REPRODUCE.md) gives the complete replay command and data preparation stages. Its manifest is `docs/datasets/klangio_gst/manifest.json`, with audio under `docs/datasets/klangio_gst/audio/`. The local check verifies 16 annotation hashes, the presence of all 32 audio files and the frozen comparison sources. It reads both pooled CSV tables and the earlier successful full-reproduction record.

The model lives at `../external/strumming-model`; its checkpoint is `checkpoints/wc/step=19000-f1=0.8225.ckpt`. Verify existing bytes without downloading:

```bash
.venv/bin/python docs/research/strumming_comparison_2026-12-04/external/restore.py --verify-only
```

The checkpoint SHA-256 is `80297850d7d2150093d5ae2bcb090466566ad24fa835a5c1e67f16ca38a3ea44`. The setup guide documents restoration from the pinned public revision. Audio, weights and environments must be supplied separately; the comparison's reserved recordings are not an independent test of the released pretrained weights.

## 3. Learned sequence combination: inspect the completed run

The [protocol](../research/whole_change_2026-12-08/structured_sequence_protocol.md) defines five source-group folds and ten fits across 418 recordings. Each fit estimates two or three global coefficients; the pretrained neural network remains fixed. Its original stages were `prepare → observe → attach → fit → evaluate`, followed by gated complete-output scoring. The two branches are `E_sequence` and `E_P_sequence`.

The original check covered the [freeze](../../results/whole_change/structured_sequence/freeze.json), 1,738 bound inputs and all five completion markers. Read the [conditional-loss summary](../../results/whole_change/structured_sequence/evaluation/summary.json), [full-output summary](../../results/whole_change/structured_sequence/full_output/summary.json) and their [conditional](../../results/whole_change/structured_sequence_audit/run.json) and [complete-output](../../results/whole_change/structured_sequence_output_audit/run.json) audits. Projection improves the fixed sequence control, but the combination fails the original full-output preservation criterion; both outcomes are retained.

This workflow reads original observations from `anchor_temporal` and `identity_pair`, and targets/references from `grouped_identity`, through `edge_reliability` provenance. Their paths and hashes are recorded in the manifest and freeze. Restoring audio and weights alone does not restore this cache chain. The current delivery supports inspection and integrity checks of the saved run, not a standalone training package from a clean checkout. No new fit was performed.

## Existing demonstrations

Serve the project locally:

```bash
python3 -m http.server 8000 --bind 127.0.0.1
```

Open these paths below `http://127.0.0.1:8000/`:

- `results/root_optimization/demo_projection/playback.html`: guitar timeline, interval playback and accompanying `prediction.csv`.
- `results/controlled_study/demo/playback.html`: paired synthetic examples with raw, shared and calibrated decoding.
- `results/strumming_comparison/presentation/index.html`: eight saved neural/template comparison examples.

For the third player, obtain the recordings from the [Klangio dataset](https://github.com/Klangio/guitar-strumming-transcription) and copy each WAV beside its HTML page. For example, a page ending in `recording_1004_line.html` reads `recording_1004_line.wav`. The plots work without the recordings.
