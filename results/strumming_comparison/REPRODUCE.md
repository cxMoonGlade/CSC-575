# Reproducing the strumming comparison

Run from the project root. The original results are retained in this directory; repeat runs use a new destination and stop if it already exists.

## Environments and data

The main environment uses [requirements-lock.txt](../../requirements-lock.txt). The neural model requires the separate Python environment, fixed source revision and checkpoint described in [external_setup.md](../../docs/research/strumming_comparison_2026-12-04/external_setup.md). The setup script verifies the published source hashes and checkpoint bytes. It does not retrain the model.

```bash
.venv/bin/python -m chordrec.strum_data fetch-metadata
.venv/bin/python -m chordrec.strum_data prepare
.venv/bin/python -m chordrec.strum_data download --split development
.venv/bin/python -m chordrec.strum_data download --split confirmation
```

The manifest selects the same 16 performances from the fixed annotation catalog. Existing data are verified and reused. [Data notes](../../docs/research/strumming_comparison_2026-12-04/data_notes.md) give recording IDs, reference construction and audio checks. The downloaded audio and model weights are separate from the source files.

## Complete comparison

```bash
.venv/bin/python docs/research/strumming_comparison_2026-12-04/reproduce.py \
  --output results/strumming_comparison_repeat
```

The runner verifies the saved freeze, extracts fresh features, runs the released model and repeats the development grids before processing confirmation. It checks the selected penalties against the original choices and compares the resulting predictions and summaries. Its output contains both splits, raw and decoded ablations, paired analyses and regenerated figures and players. This replays an already evaluated design; it does not create another independent confirmation set.

The modules can also run separately. Their `--help` output lists paths and stages:

| Module | Function |
| --- | --- |
| `chordrec.strum_study` | Frame baseline, simple segmentation and shared evaluation |
| `chordrec.strum_external` | Official model adaptation and retained frame/event outputs |
| `chordrec.strum_hybrid` | Two onset sources crossed with raw or decoded segment labels |
| `chordrec.strum_analysis` | Paired differences, common matched changes and label complementarity |
| `chordrec.strum_presentation` | Figures and local audio players |

## Timing and verification

```bash
.venv/bin/python -m chordrec.strum_timing run \
  --split confirmation \
  --freeze results/strumming_comparison/confirmation_freeze.json \
  --output results/strumming_comparison/timing_confirmation_repeat
.venv/bin/python -m pytest -q
```

Timing recomputes every prediction and rejects disagreement with the saved intervals. All branches of the combination are included; loading and warm-up are separate. [Timing notes](../../docs/research/strumming_comparison_2026-12-04/timing_notes.md) specify hardware, thread limits, caches and the measurement boundary.

The [independent numerical check](confirmation/verification.json) recomputes confirmation metrics and reconstructs the segment decoder. The [full reproduction check](reproduction_check.json) records agreement from a separate output directory and feature cache. These are implementation checks, not additional samples of performance.

Open [presentation/index.html](presentation/index.html) for eight examples selected by full-recording accuracy differences. Each player embeds its audio and shows the reference and all five displayed methods. Audio bytes and valid playback ranges have been checked; browser playback and manual chord annotation review have not been performed. The figures were visually inspected, and both numerical and language checks are retained with the [research notes](../../docs/research/strumming_comparison_2026-12-04).
