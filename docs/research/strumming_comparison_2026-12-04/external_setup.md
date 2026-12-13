# Reproducing the released model

These files record the inference environment used on 4 December 2026. The model runs in a separate Python 3.12 environment; the project environment supplies the traditional methods and figures. Run the commands below from the project root.

## Source and checkpoint

```bash
python docs/research/strumming_comparison_2026-12-04/external/restore.py
```

The script downloads nine Python files and the software license from commit `929e403f3256b055c1eea27064ae39f36905359e` of the [official repository](https://github.com/Klangio/guitar-strumming-transcription/tree/929e403f3256b055c1eea27064ae39f36905359e). It checks every Git blob hash, then downloads the [published checkpoint](https://media.githubusercontent.com/media/Klangio/guitar-strumming-transcription/929e403f3256b055c1eea27064ae39f36905359e/checkpoints/wc/step%3D19000-f1%3D0.8225.ckpt) and verifies its size and SHA256:

```text
134344202 bytes
80297850d7d2150093d5ae2bcb090466566ad24fa835a5c1e67f16ca38a3ea44
```

Files are written to `../external/strumming-model`. Existing matching files are reused; a mismatch stops the script. The source URLs and hashes are saved in [source.json](external/source.json) and [source-files.json](external/source-files.json). To check an existing copy without downloading or writing files, add `--verify-only`.

## Python environment

The measured run used Linux, an RTX 5090, NVIDIA driver 610.43.02 and PyTorch 2.11.0+cu128. The [version lock](external/requirements-inference-lock.txt) includes the CUDA packages installed for that run.

```bash
/usr/bin/python3.12 -m venv --without-pip ../.venv-strumming
python3 -m pip --python ../.venv-strumming/bin/python install pip
../.venv-strumming/bin/python -m pip install \
  --extra-index-url https://download.pytorch.org/whl/cu128 \
  -r docs/research/strumming_comparison_2026-12-04/external/requirements-inference-lock.txt
../.venv-strumming/bin/python -m pip check
```

The first two commands use an existing system `pip` to populate the new environment. This avoids the missing `ensurepip` module encountered on this machine. The installed environment passed `pip check`; the lock was checked against it. A second clean installation was not performed.

## Inference

Prepare the audio and manifest with the project's data workflow, then use a new output directory:

```bash
../.venv-strumming/bin/python ../external/strumming-model/run_development.py \
  --output results/strumming_comparison/external/development_repeat
```

The helper reads only development records, processes both audio channels and reuses one loaded model. The checkpoint is loaded with `weights_only=True`. Per-file output retains the official arrays, cropped frame scores, automatic events, chord intervals and phase timings; [external_notes.md](external_notes.md) defines these files and the timing boundary.

After the study choices have been frozen, the corresponding helper can reproduce confirmation inference:

```bash
../.venv-strumming/bin/python ../external/strumming-model/run_confirmation.py \
  --output results/strumming_comparison/external/confirmation_repeat
```

This checks `confirmation_freeze.json` before and after inference. It requires the same source hashes, checkpoint and onset threshold used by the original run. The copied [development](external/run_development.py) and [confirmation](external/run_confirmation.py) helpers are included here so the external directory can be rebuilt from the repository.

Source/license hashes and checkpoint bytes were verified with `restore.py --verify-only`. Adapter tests and the saved comparison with the official predictor are described in [external_notes.md](external_notes.md). Audio, model weights and Python environments remain outside the tracked source files.
