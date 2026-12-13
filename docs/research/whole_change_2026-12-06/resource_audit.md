# Available evidence and remaining recordings

6 December 2026. This note inventories existing files. No new recording was selected, downloaded or evaluated. [Input hashes and calculated checks](resource_audit_inputs.json) preserve the sources.

## Remaining Klangio material

The three study manifests and recording-specific result folders contain **40 exposed performances**. Of the 42 remaining source performances, 41 meet the existing requirements of at least two changes, two repeated strums and no unsupported labels. All 41 contain only major chords. The following IDs omit `recording_`; this is an inventory, not a selection.

| Filename group | Count | Remaining eligible IDs |
| --- | ---: | --- |
| 1 | 11 | 1006, 1007, 1009, 1010, 1015, 1018, 1019, 1020, 1025, 1027, 1028 |
| 2 | 17 | 2002, 2003, 2006, 2012, 2013, 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2023, 2024, 2025, 2027, 2028 |
| 4 | 13 | 4002, 4006, 4010, 4012, 4016, 4017, 4018, 4019, 4020, 4021, 4022, 4024, 4027 |

The remaining `4011` contains 241 strums of C major and no chord changes. It could test false changes during repeated strumming, but cannot test change retention. None of these recordings has been assigned to a new experiment. They can reserve material from subsequent method choices; the released network has already trained or validated on the parent corpus. Filename groups do not establish performer independence.

## Reference checks for 4013 and 4028

These two exposed performances contain supported labels throughout their bounded reference spans. Neither has a gap over two seconds.

| Recording | Raw chord labels | Audio duration | Scored span | Scored changes per channel |
| --- | --- | ---: | --- | ---: |
| 4013 | A-major, D-major, E-major | 59.700 s | 0.568481–58.130748 s (96.42%) | 23 |
| 4028 | Bb-major, C-major, F-major | 59.500 s | 0.583628–58.076236 s (96.63%) | 11 |

The label loader changes spelling, including `Bb-major` to `A#:maj`, without transposing pitch classes. Both files end with a new labelled event that has no following onset. The shared reference policy excludes that final unbounded event, explaining the difference from their 24 and 12 raw annotation changes. It also excludes leading and trailing audio. See [reference construction](../../../chordrec/strum_data.py).

Every annotated strum has an existing detected onset within 50 ms in both channels: 145/145 for 4013 and 121/121 for 4028. Median detection-minus-annotation offsets are +2.83/+1.37 ms for 4013 phone/pickup and −0.22/+4.50 ms for 4028. These saved-output checks do not suggest a large overall timing offset. Because the model used the corpus, this agreement does not independently verify acoustic chord identity.

Per-file capo use, physical tuning, instrument model, title and performer identity are **unknown in the materials read**. Both filenames have group `4`; the manifests leave performer, tempo and technique null. The paper lists recording conditions at corpus level, without mapping them to these IDs in the pages read. The source tree also lists recording CSVs, whose contents were not read. A local README calls them movement data, but its bytes differ from the pinned tree; this description remains unverified for that revision. No correction for capo, tuning or annotation error is justified by this inventory. Existing RMS-rise channel correlation and local onset checks in `strum_data.py:315–368` could screen alignment questions; neither establishes chord labels by listening.

## Murgul et al.: source scope and applicability

Source: [*Joint Transcription of Acoustic Guitar Strumming Directions and Chords*](../papers/Murgul_et_al_2025_Guitar_Strumming_ISMIR.pdf), ISMIR 2025. The exact local file is `docs/research/papers/Murgul_et_al_2025_Guitar_Strumming_ISMIR.pdf`, SHA256 `aedd91ee64c00b217a71bdc8120171cded5f4c369a6b0e996e8a40f3ca0019e1`.

**Direct reading in this audit:** extracted text on printed pp.477–479, especially §§2.2–2.3 and §3. Figures were not visually re-examined. Remaining method and evaluation fields below inherit the [15 November full-main-text audit](../recent_chord_literature_2026-11-15/guitar_and_systems.md); §§4–6 and their tables were not reread here. The paper, released checkpoint and project evaluation are kept distinct.

| Field | Evidence and scope |
| --- | --- |
| Input | Authors: microphone audio for recognition; pickup and motion sensors assist annotation. Reported sources are 90 minutes of recordings and four hours of synthetic audio (pp.477–479). |
| Allowed operations | Authors: recording-plan-assisted onset annotation, manual adjustment, tablature synthesis, rendering and augmentation (§§2–3, directly read). Log-Mel and bidirectional recurrent processing are inherited from the prior §4 audit. |
| Output task | Authors: strumming times/directions and 24 major/minor chord labels. Prior §5.4 audit: chord accuracy is sampled at reference strumming times; it does not evaluate our continuous intervals. |
| Error and guarantees | Prior §5 audit: event F1 uses a 50-ms tolerance; chord results are empirical sampled-event accuracies. The prior full-main-text audit found no general recognition guarantee. |
| Total cost | Direct §§2–3: recording, sensors, manual annotation, commercial rendering and augmentation. Prior §4.3 audit: training took about two hours on a V100; complete preparation and inference costs were unreported. Our released-model pipeline costs are measured separately below. |
| Failure conditions | Prior §§5–6 audit: three recorded guitarists; muted strums and seventh/suspended chords remain extensions. The released checkpoint differs from the paper's best training configuration; corpus exposure is documented in the [saved inference audit](../strumming_comparison_2026-12-04/external_notes.md). |

**Author statement, §2.3, p.479:** the recording plan supplies chord labels. The final human-validation description specifies visual inspection and adjustment of onsets and strumming directions. **Our inference:** this passage leaves acoustic verification of every chord identity unresolved. It does not show that the labels in 4013 or 4028 are wrong. Continuous labels between strums are an additional project reference convention.

## Full-frame scores and their cost

**Direct code observation:** the pinned official `data.py:173` initializes all chord targets to zero; line 187 sets only `[onset_frame−1:onset_frame+3]` to one. `lit.py:120` applies binary cross-entropy to the complete chord target without a mask. Away from crop edges, the positive target covers four frames near each onset at 100 Hz.

Both Python files match the Git blob hashes in the saved source tree at commit `929e403f3256b055c1eea27064ae39f36905359e`.

| Local source | SHA256 |
| --- | --- |
| `../external/strumming-model/klangio/modules/strumming_crnn/data.py` | `4d4461fff7963e2f1e08a58803ccba44c7480561fdbc71f9cdfe93c54acb8627` |
| `../external/strumming-model/klangio/modules/strumming_crnn/lit.py` | `9f3ba413b536d25b6ef0bc71ec8acfd46dba1f74364ee0ac325ae14a89529dad` |

**Our interpretation:** full-frame neural scores provide onset-local chord evidence. They are not supervised sustained-chord probabilities. In the four 4013/4028 files, the median of each frame's maximum chord score ranges from 0.00025 to 0.00171. Low values between events therefore cannot alone establish uncertainty about the sustained chord. A sustained-evidence diagnostic must account for this target construction.

Existing `frames.npz` files contain 24 independent sigmoid chord scores, three strum scores and timestamps. The four roots below hold 80 files and 489,934 frames, totalling 51.34 MB compressed and 56.88 MB of arrays. Corresponding `events.npz` files hold 11,213 detected events.

| Root under `results/` | Audio files |
| --- | ---: |
| `strumming_comparison/external/development/recording_*/` | 16 |
| `strumming_comparison/external/confirmation/recording_*/` | 16 |
| `onset_mechanisms/external/confirmation/recording_*/` | 24 |
| `complementary_evidence/external/confirmation/recording_*/` | 24 |

Projection caches cover the same recordings in `docs/datasets/{klangio_gst,klangio_onset_mechanisms,klangio_complementarity}/features/`. Reading and aggregating saved arrays needs no new network inference. The measured full confirmation pipeline still costs 11.139 s for the joint model and 20.196 s for the relative method over 1,461.602 s of audio; projection extraction contributes 8.994 s. These are the [existing one-round CPU/GPU measurements](../../../results/complementary_evidence/timing/summary.csv), with model loading and warm-up separate.

## External-resource limits

| Local resource | What it can establish |
| --- | --- |
| GuitarSet: 178 usable accompaniment recordings | Descriptive transfer to another corpus. All have been used in this project; progression 3 is already evaluated. Boundaries retain score-derived segmentation. |
| GuitarSet: 180 solo recordings | A different-task stress check. They are outside the saved accompaniment split; no solo result files were found. A sampled performed annotation contains suspended and extended harmony, so these recordings do not directly supply the strumming task. |
| IDMT: 64 slow and 64 fast recordings | Descriptive transfer within an already exposed set of 64 pieces. Other instrument versions reuse piece identities. The 88 isolated chords cannot test true continuous changes. |
| CASD, ChoCo, JAAH and Beatles materials | Local annotations or cached features provide context. The inspected local folders contain no corresponding original audio ready for this continuous-guitar comparison. |

The paper's reported training sources do not include GuitarSet or IDMT. Their independence from the released weights is therefore supported by reported provenance, not by a complete training-log audit. Their prior project use still prevents treating them as untouched confirmation. New recordings with independently checked continuous labels could establish a stronger test; no such local set was identified or acquired here.
