# Strumming data preparation

Prepared 4 December 2026. No recognizer outputs were used to select recordings.

## Source and selection

The source is [Klangio's guitar-strumming repository](https://github.com/Klangio/guitar-strumming-transcription/tree/929e403f3256b055c1eea27064ae39f36905359e), commit `929e403f3256b055c1eea27064ae39f36905359e`. The complete tree and 82 `.strums` files were read through the GitHub connector. WAV downloads used the corresponding fixed-commit raw URLs because the connector does not transfer binary files. Annotation and audio bytes were checked against the source Git blob hashes; local SHA-256 hashes are also saved.

The annotation catalog contains 11,767 strums. Seven recordings include minor chords; `recording_4011` contains only C major and no chord change. Selection required at least two changes and two repeated strums. Each split contains three minor-containing and five major-only recordings; the major-only group includes down-only, up-only and mixed-direction examples. This deliberately increases minor coverage and is not a prevalence sample of the corpus.

Selection used seed `20261204`. Development uses filename groups `2` and `4`; confirmation uses group `1`. The names identify recording groups, not independently verified performer identities. The corpus metadata read here does not supply verified performer names, per-file tempo or playing technique; those fields remain null.

| Split | Recording IDs, with the `recording_` prefix omitted |
| --- | --- |
| Development | 2007, 2009, 2022, 4001, 4003, 4004, 4014, 4023 |
| Confirmation | 1002, 1003, 1011, 1012, 1014, 1016, 1023, 1024 |

Both channels remain in the same split. The released model's public training recipe uses its nominal test subset for validation. The confirmation split therefore reserves recordings from development of our additional processing; it is not an independent test of those pretrained weights. Confirmation annotations were inspected only through the selection metadata, without model predictions. Confirmation audio was subsequently downloaded from the frozen manifest, without recognition or scoring.

## Reference intervals

`read_strums` returns ordered `StrumEvent(time, direction, label, source_label)` values. Labels are converted to the project's sharp-root `maj`/`min` spelling, while the original label is retained. Unsupported labels remain unscored.

`reference_intervals(events, duration=None, max_gap=2.0)` holds each label from its onset to the next annotated onset. Adjacent equal labels are merged only across contiguous supported intervals. Leading audio and everything after the final onset are excluded. If the supplied duration ends earlier, intervals are clipped to it. An onset gap longer than two seconds is excluded in full as an unverified span, rather than labelled as a rest. The largest source gap is 1.9505 seconds, so this threshold removes no interior span in the current catalog.

These are event-derived references. The files provide no explicit rest intervals, and their labels do not prove that every intervening sound remains a sustained chord. Audio review is needed before treating derived intervals as verified continuous annotations. Any later exclusions should be saved separately and applied equally to all methods.

## Local files and checks

Data are stored under the already ignored `docs/datasets/klangio_gst/` directory. No ignore rules were changed.

- `source_tree.json`: fixed repository tree.
- `annotations/`: all 82 original annotation files.
- `manifest.json`: catalog, selection, paths, source hashes and reference policy.
- `audio/`: 16 development WAV files (83,508,644 bytes) and 16 confirmation WAV files (90,520,544 bytes).
- `downloads_development.json` and `downloads_confirmation.json`: verified hashes, sample rates, durations and source sizes.
- `alignment_development.json`: automatic channel and annotation timing diagnostics on development audio only.

Manifest SHA-256: `e0d1d5bd6c8391751061785296740c88924fa6053b36f6715be210eac731057a`.

The development recordings contain 473.401 seconds of audio per channel and 457.085 seconds of derived reference intervals, with 1,022 strums. The raw events contain 140 label changes; 135 remain between scored reference intervals because five final-onset changes have no following scored span. Confirmation annotations similarly contain 152 raw changes and 146 changes between scored intervals. The downloaded development files are mono, 44,100 Hz. Paired recordings have equal durations and no annotation extends past the file end. These checks establish file and timing consistency, not acoustic agreement with the chord labels.

## Automatic timing checks

Positive first differences of 10-ms RMS blocks were correlated between channels over lags of ±100 ms, for each recording and consecutive ten-second windows. Seven of eight full-recording optima were zero or +10 ms. For `recording_4014`, the optimum placed the phone curve 40 ms earlier than pickup (correlation 0.342, versus 0.170 at zero lag); its windows selected −40 or −80 ms. Some windows in other recordings also selected nonzero lags. Different transient shapes and low correlations limit this check: these offsets are alignment candidates, not validated corrections. Audio and reference times were left unchanged.

For each annotated event, a second check found the largest RMS rise within ±100 ms. Recording-level median offsets ranged from 5.6 to 55.4 ms on phone audio and 13.3 to 29.6 ms on pickup audio. The search is constrained around existing annotations, so these values do not independently validate onset timing. No manual listening or chord verification is represented by these diagnostics.

Run from the project root:

```bash
.venv/bin/python -m chordrec.strum_data fetch-metadata
.venv/bin/python -m chordrec.strum_data prepare
.venv/bin/python -m chordrec.strum_data download --split development
.venv/bin/python -m chordrec.strum_data alignment
.venv/bin/python -m pytest -q tests/test_strum_data.py
```

`fetch-metadata` retrieves the complete tree from the official fixed-commit API and all 82 annotations from the corresponding raw URLs. It verifies the revision, file count, UTF-8 encoding and Git blob hashes before writing new files. Existing files are checked and reused; inconsistent content is rejected without replacement. `prepare` then selects the same recordings and rejects a different existing manifest. Audio downloads likewise verify existing files and reject corruption.

The 33 targeted tests passed. They cover label conversion, onset boundaries, missing spans, duration clipping, lag sign, confirmation exclusion, metadata retrieval, incorrect source revisions, invalid UTF-8, hash mismatch and preservation of existing files. A fresh retrieval into an empty temporary directory reproduced the source-tree hash and all 82 annotation hashes. Running both metadata retrieval and preparation against the current directory retained the manifest hash above.

## Writing review

### Overall observation

The code docstrings and this note were reviewed using `nature-writing` and `academic-language-audit`. The note separates measured file properties, selection choices and unverified acoustic labels. It reports a data preparation step, not a recognition result.

### Located checks

| Location and text | Issue type | Evidence and implication | Priority | Normal academic usage? | Action | Final wording |
| --- | --- | --- | --- | --- | --- | --- |
| Reference intervals: “unverified span, rather than labelled as a rest” | Evidence boundary | A time gap alone cannot establish silence. | Medium | Yes; the distinction determines scoring. | Retain | Unverified spans are excluded, without assigning a rest label. |
| Source and selection: “not independently verified performer identities” | Metadata scope | Filename groups are known; identity mapping was not read from a verified source. | Medium | Yes; this prevents an unsupported performer-disjoint claim. | Retain | Recording groups are named explicitly. |
| Local checks: “not acoustic agreement with the chord labels” | Claim scope | Hash and duration checks do not evaluate chord truth. | Low | Yes; one qualification describes the remaining validation step. | Retain | Keep this distinction next to the checks. |
| Metadata retrieval: “Existing files are checked and reused” | Reproduction | The command verifies source hashes and the frozen tree before reuse. | Low | Yes; this describes implemented behaviour, not model validation. | Retain | Keep the command and source-verification scope explicit. |

### Recommendations

Keep future audio-review exclusions separate from this frozen manifest. The present note makes no broad literature claim requiring additional overview citations; the source-specific paper audit is already available in the project. Writing features cannot establish whether text was generated by AI.
