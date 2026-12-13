# Remaining Klangio material: metadata audit

6 December 2026. **Forty eligible performances remain without located project prediction exposure.** The earlier inventory listed 41; `recording_1009` is now conservatively marked potentially exposed because its upstream inference notebook contains saved output. `recording_4011` remains a separate constant-chord control. This inventory selects no confirmation sample and starts no acquisition or inference. [Complete records, source hashes and audit scope](fresh_inventory_audit.json)

The unchanged eligibility requirements are at least two annotated chord changes, two repeated strums and no unsupported labels. All 82 source annotations match their pinned Git blobs and saved catalog summaries. Forty performances already occur in the three project manifests. Of the other 42, only `4011` fails the change requirement. The following IDs omit `recording_`.

| Filename group | Eligible, excluding potentially exposed `1009` | IDs |
| --- | ---: | --- |
| 1 | 10 | 1006, 1007, 1010, 1015, 1018, 1019, 1020, 1025, 1027, 1028 |
| 2 | 17 | 2002, 2003, 2006, 2012, 2013, 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2023, 2024, 2025, 2027, 2028 |
| 4 | 13 | 4002, 4006, 4010, 4012, 4016, 4017, 4018, 4019, 4020, 4021, 4022, 4024, 4027 |

All 40 have major-only annotations. Their paired phone and line files total **429,768,964 bytes** in the saved source tree. The `4011` pair adds **10,487,068 bytes**; its annotation contains 241 C-major strums and no change. None of these WAVs is present locally. Phone and line remain grouped as one performance; filename groups do not identify independent performers.

## Exposure and reading scope

The audit scanned 259,305 current project paths, including ignored files, relevant text identifiers, external model-source text and 6,995 nonempty changed paths across reachable local Git history. The remaining IDs occur only in annotation paths; no corresponding local audio, feature or recording-specific prediction artifact was located. Metadata references and synthetic test fixtures were inspected separately.

The exception is [the saved upstream notebook archive](source_evidence/github_followup.json): `records.inference_notebook.content`, decoded as JSON, contains `cells[1]` with `execution_count=2` and an `execute_result` in `text/plain`. Its source calls the model on `recording_1009_phone.wav`. This audit inspected source cells and output metadata, **not prediction values**. Earlier [reading notes](source_check.md) report source-cell reading; whether the output values were previously examined is not asserted. The conservative exclusion needs no further inspection. The archive also contains group-1 aggregate evaluation output, which does not identify individual recordings' predictions.

These checks cannot establish the absence of deleted untracked or anonymously renamed outputs. They also do not establish checkpoint-training independence: the released model trained or validated on this parent corpus.

## Conditions for later use

The inherited reference policy holds each event label until the next onset, excludes gaps longer than two seconds, and assigns no reference before the first or after the last onset. It remains an annotation-derived policy with unresolved acoustic validity. Any later acquisition would still require pinned blob verification, audio-bound checks and paired-duration checks.

Fresh execution remains paused because the fixed excursion candidate lost timing-only reference matches in development. Its original gates and results remain unchanged. This inventory creates neither a revised selector nor a new confirmation gate.
