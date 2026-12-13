# Klangio annotation source check

6 December 2026. The public files establish how the stored labels reach evaluation, but do not resolve the acoustic disagreement reported for 4028. No references were changed. This note supplements the [resource audit](resource_audit.md); its machine-readable evidence is in [source_check.json](source_check.json).

## Source and reading depth

The inspected repository is `Klangio/guitar-strumming-transcription`, pinned at `929e403f3256b055c1eea27064ae39f36905359e`. The current `main` branch still points there. We inspected its complete 358-entry tree, read the full README and the source cells of all three published notebooks, and read the training script. Relevant label and augmentation code was checked in the local copy against the pinned blob hashes. Notebook outputs were not rerun. The four exposed annotation files below were parsed in full; only the first five lines of the 4013 and 4028 CSV files were requested. Exact retrieved files and responses are preserved in [source_evidence](source_evidence/).

The README discrepancy noted in the earlier audit is resolved: the local copy is exactly the official 3,796-byte file plus one trailing newline. There is no text revision. The official README identifies CSV files as movement data and `.strums` files as strumming annotations. The two CSV samples contain four numeric columns without a header or chord names; their complete schema and units were not established. [Pinned README, lines 49–54](https://github.com/Klangio/guitar-strumming-transcription/blob/929e403f3256b055c1eea27064ae39f36905359e/README.md#L49-L54)

## Label assignment in the published code

The published tree contains four files under `scripts/`: preparation, evaluation and inference notebooks, and `train_phone.py`. No recording-plan file or annotation-generation script is identifiable in this tree. The preparation notebook begins with existing `.strums` files. In both audio-channel loops, it reads three tab-separated columns and copies the chord strings and times directly into HDF5. It contains no per-recording chord assignment, capo adjustment or transposition. Thus the upstream step that turns a recording plan into these annotations cannot be reconstructed from this notebook. [Preparation notebook](https://github.com/Klangio/guitar-strumming-transcription/blob/929e403f3256b055c1eea27064ae39f36905359e/scripts/prepare_data_for_training.ipynb)

The inspected annotation files match the pinned Git blobs. All rows have the expected three fields and supported major-chord labels. The official class dictionary and our loader agree on their pitch classes; the only spelling change below is the enharmonic `Bb` to `A#`.

| Exposed recording | Events | Stored labels | Project labels |
| --- | ---: | --- | --- |
| 4005 | 171 | C-major, D-major, G-major | C:maj, D:maj, G:maj |
| 4013 | 145 | A-major, D-major, E-major | A:maj, D:maj, E:maj |
| 4025 | 141 | A-major, D-major, E-major | A:maj, D:maj, E:maj |
| 4028 | 121 | Bb-major, C-major, F-major | A#:maj, C:maj, F:maj |

This rules out a malformed row or pitch-class remapping in the inspected loading path for these files. It does not verify that each stored chord was performed. [Official class dictionary](https://github.com/Klangio/guitar-strumming-transcription/blob/929e403f3256b055c1eea27064ae39f36905359e/klangio/modules/strumming_crnn/constants.py), [project label loader](../../../chordrec/strum_data.py)

Training augmentation shifts audio and chord indices together; validation sets the shift range to zero. This mechanism does not correct individual source annotations. The evaluation notebook uses `SHIFT = 0.0`, reads chord strings directly, and converts suffixes for event-time chord scoring. The public preprocessing recipe assigns filename group 1 to `test` and all other groups to `train`, including these four group-4 recordings. This describes the released recipe, not a verified record of every file used to produce the checkpoint. [Training script](https://github.com/Klangio/guitar-strumming-transcription/blob/929e403f3256b055c1eea27064ae39f36905359e/scripts/train_phone.py), [augmentation and target construction](https://github.com/Klangio/guitar-strumming-transcription/blob/929e403f3256b055c1eea27064ae39f36905359e/klangio/modules/strumming_crnn/data.py), [evaluation notebook](https://github.com/Klangio/guitar-strumming-transcription/blob/929e403f3256b055c1eea27064ae39f36905359e/scripts/evaluate.ipynb)

## Public corrections and unresolved semantics

The bounded repository check returned two commits, one branch, no releases and no tags. The file histories for 4013 and 4028 each contain only the initial data commit. The all-state issues request returned two issues, both about licensing or commercial use, with no comments. No annotation correction or capo/transposition explanation appeared in these responses. This check does not establish that no unpublished correction exists. [Repository history](https://github.com/Klangio/guitar-strumming-transcription/commits/main/), [issue 1](https://github.com/Klangio/guitar-strumming-transcription/issues/1), [issue 2](https://github.com/Klangio/guitar-strumming-transcription/issues/2)

The earlier direct reading of Murgul et al., printed §2.3, p.479, found that chord labels came from the recording plan; the final validation description specifies adjustment of onset times and strumming directions. The [resource audit](resource_audit.md#murgul-et-al-source-scope-and-applicability) records the exact local paper, reading depth and six-field method assessment. This statement is inherited here without expanding the paper review. It leaves acoustic checking of each chord identity unresolved.

The reported spectral disagreement for 4028 motivated this source check; it was not recomputed here. Neither the source text nor the inspected code establishes whether a discrepancy arose from the plan, its assignment to a recording, the performance, or an unreported playing condition. Capo use, tuning, instrument and whether labels denote chord shapes or sounding pitches remain unknown for the four files. The available evidence supports retaining the original references and marking the acoustic-label question unresolved. No audio was downloaded, rendered or manually assessed, and no model was run.
