# Reproducing the onset comparison

The [runner](reproduce.py) repeats the frozen comparison in a new directory. It requires the existing project environment, the [separate neural-model environment](../strumming_comparison_2026-12-04/external_setup.md), both manifests and their downloaded audio.

From the project root:

```bash
.venv/bin/python docs/research/onset_mechanisms_2026-12-04/reproduce.py \
  --output results/onset_mechanisms_repeat
```

The command recomputes the neural predictions and all 40 feature archives. It repeats the development grids, checks the selected settings, copies the original freeze record and then processes the twelve confirmation performances. Both channels remain paired. Analysis, figures and local players are regenerated after prediction.

Every final prediction/reference CSV, development grid, summary and retained numerical analysis is compared with the saved study. Numeric differences must be at most `1e-9`; text labels and file inventories must agree exactly. The 24 frozen files and their source snapshots, external model source and checkpoint are checked before and after execution. Existing output, report or command-log paths are refused.

The output contains `reproduction_check.json`, `commands.json`, per-stage logs and comparison details. Optional `--report` and `--command-log` arguments place the two small records elsewhere. These checks use the same recordings again; they establish computational reproduction, not another independent confirmation sample. Runtime fields from the original cached-feature workflow are not comparison criteria, and this runner does not perform the separate runtime benchmark.

The completed run passed all six stages. It recomputed 40 feature archives and compared 1,256 numerical files, including 1,120 method-prediction CSVs and 40 reference CSVs. The maximum numeric difference was zero; all selected settings and frozen hashes matched. The [summary](../../../results/onset_mechanisms/reproduction_check.json) and [command log](../../../results/onset_mechanisms/reproduction_commands.json) record this run. Reusing its existing output path was separately rejected with exit code 2.
