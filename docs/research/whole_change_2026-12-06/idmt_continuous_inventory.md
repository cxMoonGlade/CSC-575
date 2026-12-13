# Existing IDMT continuous recordings

The 128 local `dataset4/acoustic_mic` recordings are usable for a **subsequent development comparison** under the current reference policy. They provide continuous recorded guitar outside the disputed Klangio examples, but do not eliminate annotation uncertainty. Both tempo versions of all 64 pieces have already been exposed in this project. This inventory does not authorize or start a new experiment, choose confirmation material, or evaluate a model. [Calculated inventory, file hashes and reproduction source](idmt_continuous_inventory.json)

All 128 WAVs and 128 CSVs match the saved source SHA256 values. Audio remains mono 44.1-kHz PCM16, totalling 65.79 minutes and 348.23 MB. The existing IDMT loader hash matches the fast-set validation record. Its beat intervals and the current `reduce_label`/strum-metric policy were used unchanged: no extrapolation before the first or after the last beat, no bridging unsupported gaps, and reference N excluded from chord scoring. The existing `NC`-to-N mapping is a declared convention; the guide does not define that abbreviation. Standard extensions are retained only when the existing major/minor reduction accepts them. All 24 reduced chord labels occur in each tempo branch.

| Existing branch | Recordings | Chord-scored duration | Audio coverage | Scored label changes | Files with no chord support |
| --- | ---: | ---: | ---: | ---: | ---: |
| Slow | 64 | 1,180.546 s | 54.63% | 372 | 7 |
| Fast | 64 | 936.940 s | 52.46% | 367 | 6 |
| Combined | 128 | 2,117.486 s | 53.65% | 739 | 13 |

Both branches have zero chord support for `country_5`, `jazz_3`, `metal_1`, `metal_2`, `metal_4` and `rock_5`; slow also has `rock_1`. These files remain in the inventory. Each branch has 21 files with no scoreable change. The combined excluded time is 1,016.546 seconds outside annotated beat spans, 278.681 seconds labelled N and 534.423 seconds unsupported. The lower coverage than earlier N-inclusive project tables follows the current strum metric's exclusion of N; the annotations and loader were not changed.

Using the fixed 371.519-ms STFT window as a metadata comparison, no slow supported chord run is shorter than one window. Fast has 11 such runs: six in `jazz_6`, separated from supported neighbours by excluded gaps, and five in `latin_5`, adjacent to eight scoreable changes. Across both branches, the annotations contain 197 contiguous A–B–A triples, with **no middle run shorter than this window**. These are counts of merged reference intervals, not observed acoustic transitions or a feature analysis.

## What the source annotations establish

The local official guide was directly reread at §1.3.4, printed p.5; §2.1, pp.5–7; and §2.2.2, pp.10–11. It describes 64 pieces in eight genres, slow/fast versions, several instruments, and a silence/dead-note control prefix. Chord symbols are attached to beat timestamps, with symbols at the beginning and at changes; the footer records repetition and metre. The pages read do not document an acoustic validation procedure for every chord, guarantee sounding chord identity over every labelled interval, or guarantee 100-ms boundary precision. That tolerance would remain an evaluation choice, not a source accuracy claim. The material also includes differing musical textures, so it should not be described as a verified continuous-strumming corpus. [Local guide](../../datasets/IDMT-SMT-Guitar/IDMT-SMT-GUITAR_V2/SMT_GUITAR_dataset_description.pdf)

This audit read the guide text and all existing selected CSVs; it inspected WAV headers and hashes, without listening or feature extraction. The linked DAFx paper was not evaluated here. The saved source metadata records CC BY-NC-ND 4.0. Reuse would still require complete preprocessing and inference cost reporting. Complete checkpoint-training independence has not been established from training logs.

## Other versions listed in the saved archive inventory

| Stream | Slow WAVs | Fast WAVs | Exact WAV/CSV matches |
| --- | ---: | ---: | --- |
| Acoustic pickup | 64 | 64 | 64 / 64 |
| Ibanez 2820 | 64 | 64 | 64 / 64 |
| Career SG | 63 | 60 | 63 / 59 |

These WAVs are absent from both inspected local IDMT data roots. The existing metadata contains their chord CSVs, but their label contents were not analyzed for this inventory. No inference output naming these streams was identified in the project result metadata; two search hits only describe candidate streams in the old acoustic-microphone selection. Availability refers to the saved archive member list, not a new download check.

Career SG fast has a `rock_1_120BPM.wav` but only a `rock_1_100BPM.csv` name for that piece; no correspondence or repair is assumed. Five piece/tempo WAV versions are also absent from its archive listing, with IDs retained in the JSON. Other streams reuse the same 64 pieces and therefore cannot establish generalization to new compositions. Different guitar versions could support a later same-piece performance comparison; whether microphone/pickup versions are independent performances is unverified. No stream or file has been selected for confirmation.
