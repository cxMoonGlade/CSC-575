# Reproducing the boundary and evidence study

Run from the project root. Repeat outputs use new directories; the saved comparison is read only.

## Data and environments

Use the project's `.venv` and the separate `../.venv-strumming` environment. The existing [model setup](../../docs/research/strumming_comparison_2026-12-04/external_setup.md) restores fixed source files and the verified checkpoint. The main environment is recorded in [requirements-lock.txt](../../requirements-lock.txt).

After the original Klangio metadata and development audio are available, prepare the additional recordings:

```bash
.venv/bin/python -m chordrec.onset_data prepare
.venv/bin/python -m chordrec.onset_data download
```

[Data notes](../../docs/research/onset_mechanisms_2026-12-04/data_notes.md) document the selection, exclusions, hashes and reference policy. No external-model prediction is needed for data selection.

## Full replay

```bash
.venv/bin/python docs/research/onset_mechanisms_2026-12-04/reproduce.py \
  --output results/onset_mechanisms_repeat
```

The runner checks the 24 frozen files, source snapshots and neural checkpoint, then runs both environments with fixed thread limits. It recomputes all 40 feature archives and reruns external inference, the development grid and the frozen confirmation comparison. Selected settings must match the original choices before confirmation proceeds. Analysis, plots and players are generated in the new directory, and numerical outputs are compared with the saved study.

The completed [reproduction check](reproduction_check.json) compared 1,256 files with a maximum numerical difference of zero. These include 1,120 method-prediction CSVs and 40 reference CSVs. [Command records](reproduction_commands.json) retain arguments and log paths. Existing output directories are rejected. This is computational reproduction of the same experiment, not another independent sample.

## Individual stages

The method module reads one manifest split and automatic model outputs:

```bash
.venv/bin/python -m chordrec.onset_mechanisms \
  --manifest docs/datasets/klangio_gst/manifest.json \
  --external results/strumming_comparison/external/development \
  --split development --output results/onset_development_repeat
```

Confirmation requires the saved selection and freeze. The full runner supplies them in the correct order. It uses the separate confirmation manifest under `docs/datasets/klangio_onset_mechanisms/` and the outputs under this study's `external/confirmation` directory. After the full replay, rerun analysis or presentation against that repeat directory:

```bash
.venv/bin/python -m chordrec.onset_analysis \
  --study results/onset_mechanisms_repeat --splits development confirmation
.venv/bin/python -m chordrec.onset_presentation \
  --study results/onset_mechanisms_repeat \
  --output results/onset_mechanisms_repeat/presentation_repeat
.venv/bin/python -m pytest -q
```

The analysis reconstructs metrics from prediction CSVs, checks boundary-label invariants and summarizes paired contrasts. Its `verification.json` files and [independent calculation check](independent_analysis_check.json) retain the checks. The separate [root-error diagnosis](root_diagnostic/README.md) reconstructs the saved Viterbi path and evaluates reference-guided alternatives only as diagnostics.

The [players](presentation/index.html) embed their audio and show the method timelines. Example selection uses whole-recording accuracy differences, including negative cases. Embedded WAV bytes, focus ranges and JavaScript syntax were checked. The figures were visually inspected; actual browser playback and manual listening verification of chord annotations were not performed.

## Interpretation and cost

All methods are offline. A +0.1-s timestamp correction does not measure or imply streaming latency. Boundary correction reuses the frame recognizer's labels and features; learned correction additionally runs the complete external model to obtain onset times. Feature caches accelerate the parameter grid, but are recomputed in the complete replay. No new full-system timing benchmark is claimed for this study; the [preceding runtime study](../../docs/research/strumming_comparison_2026-12-04/timing_notes.md) measures the related implementations on its own recordings.

The data, learned-model exposure and scoring coverage are described in the [research record](README.md). New method selection must not reuse this confirmation result as untouched evaluation data. All earlier study outputs remain in their original locations.
