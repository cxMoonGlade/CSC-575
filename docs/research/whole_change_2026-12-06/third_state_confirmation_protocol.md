# Prospective test of the fixed third-state method

6 December 2026. The question is whether the same frozen method reduces stable-interior switches on new recordings while preserving chord accuracy and previously matched changes. The test also asks whether assigning a third middle chord improves identity beyond a control with identical boundary times. The [development results](third_state_result_note.md), including three lost Klangio timing matches, remain part of the evidence. This prospective test examines effectiveness and its limits; it cannot cancel those failures.

## Method and comparisons

Use `full_state_relabel` exactly as defined in the [mechanism protocol](third_state_protocol.md), with the reviewed `whole_relabel.py` and unchanged inherited eligibility rule. The primary method is fixed. The `third_state_veto` control has identical change times and isolates the identity action; it will not be selected as a replacement method from the results. Retain four existing comparisons: the released joint model, projection Viterbi with penalty 8, the relative decoder and anchored deletion.

Keep the existing checkpoint, 0.3 onset threshold, 24-class order, projection configuration, duration-weighted run means and 10⁻¹² eligibility epsilon. No training, iteration, new duration or confidence cutoff, reference correction, or parameter selection follows this test. Predictions receive acoustic arrays only. Reference intervals enter scoring after all candidate outputs have been saved; provenance checks may read metadata containing annotations without using it for prediction.

## Materials fixed before acquisition

The selection contains 210 audio files in three separate cohorts:

- **Klangio primary:** all 40 remaining eligible performances in the [exposure inventory](fresh_inventory_audit.md), both phone and line channels, for 80 files. The inherited annotation-only eligibility rule is unchanged. `1009` stays excluded as potentially exposed; no predicted values were inspected to make that decision.
- **Klangio constant control:** both channels of `4011`, whose annotation contains repeated C major and no change. These two files remain separate from the primary comparison.
- **IDMT Ibanez:** all 64 slow and 64 fast `dataset4/Ibanez 2820` recordings, with their exact corresponding chord CSVs. Both tempi of every piece remain included, including any file without supported chord labels. No coverage or outcome filter is applied.

The IDMT pieces have already appeared in the acoustic-microphone development material. The Ibanez RG2820 model also appeared in the isolated construction sources. These are new continuous recordings for this method study, not unseen compositions or a previously unseen instrument. Klangio is reserved from the current method choices, but the released network trained or validated on its parent corpus. Filename groups do not establish independent performers.

Freeze the complete source-member list, annotation hashes, acquisition program, protocol and method sources before requesting new audio. Verify Klangio bytes against pinned Git blobs. Verify IDMT selected ZIP members against the saved directory, sizes and CRC values, then record individual SHA256 hashes; retrieving byte ranges does not verify the full archive MD5. Snapshot and hash the existing small ZIP directory cache as an explicit metadata preparation step.

Acquisition may inspect WAV headers and apply the unchanged reference loaders. Preserve the existing event-to-interval policy for Klangio and beat-associated chord policy for IDMT, including gaps and unsupported/N exclusions. Record duration, coverage and label vocabulary without filtering files. Unexpected source, header, pairing or annotation-bound discrepancies stop processing; do not replace a file, repair a label or silently drop it. Freeze actual audio hashes and the complete evaluation/timing implementation before inference. No listening, acoustic diagnostic or recognizer output from the selected files informs the method.

## Predeclared outcomes

Use the existing chord-duration mask, 100-ms change-matching tolerance and 100-ms stable-region trimming. Labelled matches require the ordered reference chords; timing-only matches ignore labels. For each file, retain the identity of every originally matched reference change under both definitions, recording losses, gains and prediction reassignment separately. A new match cannot offset a lost original identity.

Evaluate each primary cohort separately against the joint model. Its combined descriptive criterion requires strictly fewer stable-interior switches, no reduction in pooled correct duration beyond the inherited 10⁻⁹-second numerical tolerance, and no loss of any original labelled or timing-only identity within its file. Pooled accuracy is total correct duration divided by total supported chord duration. Report individual losses and gains even when pooled accuracy rises. Neither cohort may compensate for the other, and neither may offset a development failure.

For `4011`, require correct-duration preservation separately in each channel and report all switches. No-change annotations cannot test change retention; a joint output with no false switch provides no removal opportunity. Do not pool this control with the primary Klangio results.

Report both new actions' identical time sets and their identity differences. If there is no third-C action overlapping scoreable material in a cohort, identity correction beyond veto is untested there. When that branch occurs, report its complete per-episode duration and labelled-match effects, including errors and neutral outcomes. Report C=A deletions separately. An empty candidate set or absence of target false excursions is uninformative about removal effectiveness, not evidence of reliability.

Preserve phone/line dependence within the 40 Klangio performances and slow/fast dependence within the 64 IDMT pieces. Provide pooled, channel/tempo and per-group results without treating frames, episodes or variants as independent samples. These are descriptive finite-material comparisons, not population noninferiority tests. Annotation validity, including the lack of a verified 100-ms acoustic-boundary guarantee, limits claims about sounding chords.

## Costs, audit and completion

Retain raw neural outputs, original acoustic evidence, every method output, source hashes, exact time-set checks and reference-identity traces. Independently audit both primary cohorts, the constant control, zero-support files and all eligible episodes. Do not select successful examples as substitutes for complete results.

Record acquisition payload bytes, requests/retries, preprocessing, shared experiment costs, output I/O and whole-process wall time. Measure joint-model and primary-method audio-to-interval cost in one separate round over all 210 files. Each timed call recomputes its acoustic branches. Alternate method order across both recording and channel indices; report startup, model loading, warmup, checking and file writing separately from per-call prediction. Other methods' shared extraction and decoder costs are retained without presenting them as independently measured full-method runtimes. This is offline throughput, not streaming latency; global tuning and right-anchor evidence remain required.

After the fixed comparisons, timing and independent audit, report support, failure or insufficient evidence for each cohort and for the third-identity mechanism. Do not tune the method, switch to the control, relabel references or add recordings to rescue an outcome. Any later method would require a separate question and evidence. All work remains local; no GitHub synchronization is part of this study.
