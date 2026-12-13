# Reserved recordings for the onset study

The new confirmation set contains 12 previously unused Klangio performances, each with phone and pickup audio. Selection used annotations alone and was saved before any recognition on these files. The 24 WAV files contain 1,464.58 seconds of audio, of which 1,419.25 seconds are covered by the shared event-derived reference. The two channels provide 400 scored chord changes and remain paired in analysis.

The earlier comparison used 16 of the 82 source performances. Of the remaining 66, one has no chord changes and is ineligible. Only one eligible recording contains minor chords. It is included, but minor reference time is just 30.05 seconds across both channels, about 2.12% of scored time. This sample mainly tests major-chord changes; its pooled accuracy should not be read as a balanced major/minor result.

## Selection and files

Four recordings were selected from each filename group, `1`, `2` and `4`. These groups do not establish performer independence. The procedure first includes the remaining minor-containing recording and the first eligible down-only recording. It then cycles through groups, selecting the recording farthest from those already chosen in two min–max normalized annotation rates: changes per minute and strums per second. Ties use recording ID order. This gives coverage of the annotated rate range without consulting predictions; it is not a random prevalence sample.

| Group | Recording IDs, omitting `recording_` |
| --- | --- |
| 1 | 1001, 1004, 1008, 1026 |
| 2 | 2001, 2010, 2018, 2026 |
| 4 | 4005, 4008, 4009, 4025 |

The selected rates span 6.26–25.00 annotated changes per minute and 0.83–5.00 strums per second. These rates summarize annotations and are not estimates of physical tempo. All 12 recordings are absent from the prior manifest and recording-specific result folders.

The [preparation module](../../../chordrec/onset_data.py) uses the original repository commit and source hashes. Files are stored separately in `docs/datasets/klangio_onset_mechanisms/`. The manifest retains the previous reference policy: hold each annotated label until the next onset, merge repeated labels, and exclude leading audio, unbounded final events and gaps over two seconds. No actual rest annotations or manually verified continuous chord labels are added.

Manifest SHA256:

```text
6ac6d6c80f842fae88ff673166c82724128c5db4a2fd388d0b04b1ef75c32ed2
```

The download record verifies 129,176,832 audio bytes against the fixed source Git blobs. Paired channels have equal durations and all annotated events are within the files. `preinference_summary.json` records these checks before recognition. The prior study's 17 frozen files remain unchanged.

## Scope of confirmation

These recordings were reserved from the new processing choices, but the released neural model trained or validated on this corpus. Its reported training sources are the authors' recorded and synthesized strumming datasets; the public script uses its nominal test group for validation. This new selection therefore tests frozen post-processing on additional recordings, without establishing independent performance of the learned weights. [Model paper, §§2–3](https://arxiv.org/html/2508.07973v1); [training recipe](https://github.com/Klangio/guitar-strumming-transcription/blob/929e403f3256b055c1eea27064ae39f36905359e/scripts/train_phone.py).

A bounded source check did not identify another immediately usable, untouched set of continuous strumming chord references. [GuitarSet v1.1.0](https://zenodo.org/records/3371780) provides audio and chord annotations, but its accompaniment recordings have already been used in this project. The [official IDMT description](https://www.idmt.fraunhofer.de/en/publications/datasets/guitar.html) distinguishes note-event subsets 1–3 from subset 4's chord/rhythm annotations. Subset 4 reuses the same 64 pieces across tempi and instruments, so another instrument version would not supply new pieces. These sources remain useful for labelled transfer checks, with their overlap stated. No new corpus was downloaded during this check.

The source check read the official dataset descriptions and the model paper's data sections, alongside existing project manifests and source audits. It did not establish that no suitable external dataset exists. Candidate search hits offering tablatures or note events were not treated as ready continuous chord ground truth.

## Reproduction

From the project root, after preparing the original Klangio metadata:

```bash
.venv/bin/python -m chordrec.onset_data prepare
.venv/bin/python -m chordrec.onset_data download
.venv/bin/python -m pytest tests/test_onset_data.py -q
```

The eight tests cover selection exclusions, group coverage, deterministic selection, rate definitions, source mismatch and preservation of existing files. The new manifest can be read by the existing `strum_study.load_records(..., "confirmation")`. This note records preparation only; model inference awaits the new method freeze.
