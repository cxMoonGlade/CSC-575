# Reproducing the relative-evidence comparison

Run from the project root. The commands below replay this local checkout with its existing datasets and two Python environments. Use the [earlier model setup](../../docs/research/strumming_comparison_2026-12-04/external_setup.md) to restore the pinned source and checkpoint. The project `.venv` supplies recognition and evaluation; `../.venv-strumming` supplies the released neural model. No network upload is needed.

## Data and checks

After restoring the original Klangio metadata and two prior manifests, the new data preparation verifies source hashes and preserves the fixed selection:

```bash
.venv/bin/python -m chordrec.complement_data prepare
.venv/bin/python -m chordrec.complement_data download
.venv/bin/python -m pytest -q
.venv/bin/python -m chordrec.complement_study check
```

The new manifest is `docs/datasets/klangio_complementarity/manifest.json`. It excludes 28 exposed performances and selects four eligible performances per filename group with seed 20261204. Both channels stay together. The [protocol](../../docs/research/complementary_evidence_2026-12-04/protocol.md) defines the reference, fixed methods and success criterion. The saved [command record](confirmation_commands.json) establishes the freeze/inference order.

## Confirmation replay

Keep the saved experiment intact and copy its freeze into a new output directory:

```bash
mkdir results/complement_repeat
cp results/complementary_evidence/freeze.json results/complement_repeat/freeze.json
.venv/bin/python docs/research/complementary_evidence_2026-12-04/run_confirmation.py \
  --study results/complement_repeat
```

The runner verifies the frozen code, protocol, original design records, manifest, checkpoint and model source. It reruns neural inference, applies every fixed method, saves predictions and recomputes the paired analyses. Existing confirmation output directories are rejected. The local freeze records the installed model path; relocating the installation requires restoring that path or explicitly documenting a relocated replay. Existing feature caches are hash-checked. Cached replay time is not an inference benchmark.

For fresh full-pipeline timing against the replayed predictions:

```bash
.venv/bin/python docs/research/complementary_evidence_2026-12-04/time_methods.py run \
  --freeze results/complement_repeat/freeze.json \
  --study results/complement_repeat --output results/complement_repeat/timing
```

Both neural and projection branches are recomputed for each relative-method call. The run alternates method order, limits CPU threads to one and uses the saved GPU model. File-system caches, numerical kernels and the projection dictionary may remain warm. Settings record loading, warm-up, software and hardware. All timed intervals must match the saved predictions exactly.

## Diagnostic and analysis records

The original three strata have already been evaluated. They remain exposed design evidence:

```bash
.venv/bin/python docs/research/complementary_evidence_2026-12-04/evidence_diagnostic.py \
  --output results/complement_diagnostic_repeat
.venv/bin/python -m chordrec.complement_study exposed --output results/complement_exposed_repeat
```

`complement_analysis.py` independently integrates interval accuracy, reconstructs all metrics and checks that corrected minus introduced error seconds equals the change in correctly labelled duration. It counts lost/gained real changes separately from removed/added prediction transitions. Bootstrap draws keep paired channels together. Re-running analysis replaces derived analysis files, so use a replay directory to preserve the originals.

The independent decoder tests compare small problems with exhaustive path enumeration and check cell integration, input rejection, identity controls and cases where a constraint creates extra switches. The recorded complete suite passed 436 tests. Neither these checks nor a replay create new independent evaluation data.
