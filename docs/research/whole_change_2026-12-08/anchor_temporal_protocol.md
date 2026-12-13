# Acoustic changes inside predicted anchors

Specification fixed before acoustic execution, 8 December 2026. The result directory records execution status and hashes.

The question is whether event-level acoustic changes reveal unstable content inside neural runs whose averaged projection evidence favours the same chord. The failed third-state confirmation remains unchanged. This diagnostic continues the anchor-reliability analysis: it tests information lost by run averaging before considering another method.

## Material and data flow

Join the 912 records in `results/whole_change/third_state_exposed_r2/manifest.json` with the 210 in `results/whole_change/third_state_confirmation/manifest.json`. Metadata and saved-path inspection found 1,122 unique IDs and audio paths, 21,315.987619 seconds, 43,052 events, 41,930 adjacent event edges, 9,264 original runs and 2,274 original A–B–A triples. Preserve the nine original populations. All material is now exposed.

Resolve older Klangio audio through its three dataset manifests, constructions through `controlled/render_manifest.json`, acoustic IDMT through `anchored_idmt/manifest.json`, and recent audio through the confirmation manifest. Read event times and `path_joint_model` from each saved `evidence.npz`. Original runs merge consecutive equal event labels; an ABA requires three consecutive runs with equal outer labels. Modified candidate intervals do not define windows.

| Record schema | Required contents |
| --- | --- |
| Identity | `id`, population, dataset, source group, channel, piece, tempo, construction source pair |
| Acoustic inputs | Audio path/hash/duration; evidence path/hash; projection archive and metadata paths/hashes |
| Pair | Same-performance counterpart ID; source-grid ID; measured-audio ID |
| Evaluation inputs | Reference path/hash; existing action/identity-trace paths/hashes, read after acoustic completion |
| Dependencies | 81 Klangio performances; 44 construction source pairs, containing 88 directed anchors with eight variants each; 64 IDMT pieces shared across instruments and tempi |
| Input validation | Verify existing freeze/run input and artifact hashes, recording any historical binding gap. Reconstruct original event projection scores from the selected cached chroma and saved times; require `rtol=0`, `atol=1e-12`, retaining the maximum absolute difference and exact-equality flag. This inherited R2 tolerance accommodates documented memory-layout rounding during verification only; it defines no new signal or decision cutoff. Larger discrepancies stop preparation. |

Cached projection archives store `chroma`: the normalized 12-dimensional `harmonic` output of `extract_projected_features`. Resolve by audio hash and frozen configuration. For duplicate caches, require exact equality of times/chroma/rms/duration/tuning, retain all aliases and choose the lexicographically first path. The 16 duplicate Klangio groups inspected satisfy this check. Older Klangio frame-cache hashes were not previously bound: freeze their current arrays here and verify archive metadata, audio/configuration and original event scores. Matching those scores does not verify every historical frame. The controlled cache inventory lacks a run-level inventory digest; retain this provenance boundary too.

## Fixed observables

The raw frequency band comes from the earlier [spectral similarity audit](../whole_change_2026-12-06/spectral_pair_similarity.py); STFT and resampling settings match [spectral_case.py](../whole_change_2026-12-06/spectral_case.py) and [projection.py](../../../chordrec/projection.py). Event-level normalization and comparison below are new diagnostic definitions.

| Object | Exact definition |
| --- | --- |
| Audio/STFT | Float32 read, arithmetic channel mean, `soxr_hq` resampling to 22,050 Hz; 8,192-sample Hann, hop 512, `center=True`, constant padding. Trim a final out-of-duration centre using the existing extractor's rule. |
| Raw vector | Magnitude bins with `65 <= frequency <= 2095`: indices 25–778, 754 values, actual centres 67.291260–2,094.104004 Hz. L2-normalize each frame in float64; an exactly zero frame remains zero. No tuning, pitch folding or template. |
| Frame cells | Edges are zero, adjacent frame-centre midpoints, and original audio duration. Save each event cell's fraction of weight assigned to exactly zero raw frames; zero frames stay in the denominator. |
| Event cells | `[t_i,t_(i+1))`, last ending at audio duration. Exclude the initial pre-event prefix from event cells, as in the original pipeline, and record its duration in the manifest. Pool raw vectors and cached chroma with the exact intersection weights used by `projection_cells`, dividing by complete cell duration, then L2-normalize each nonzero mean. |
| Internal support | Second fixed view retains participating frames whose entire nominal `[t−4096/22050,t+4096/22050)` window is inside the event cell, using 10⁻¹² seconds only for endpoint equality. Divide by the sum of retained intersection weights, including zero frames. Save count, retained/total weight fraction and zero-frame weight fraction. Count crossing-support edges when either cell has a positive-weight frame whose nominal window crosses that cell's boundary under the same geometric rule. |
| Storage/distance | Save raw cell vectors as float32; compute distances from those saved values promoted to float64. Keep projected vectors float64. `d_i=1−clip(cos(q_(i−1),q_i),−1,1)` at every adjacent event edge. |
| Rank/missingness | Within each recording/grid/view and representation, rank finite distances only: `(#finite values smaller + 0.5×#finite values equal)/#finite`. Use exact ties. Undefined or nonfinite values receive null rank and a reason; nonfinite extraction values stop processing. Zero cell means, empty internal support and absent adjacent cells produce null distances. Zero frame coverage alone does not make a nonzero pooled cell undefined. |
| Reference categories, attached later | Use all original adjacent-event times `times[1:]`, including repeated-label edges, in the inherited label-independent `_change_scores` matcher within contiguous supported reference spans. Apply disjoint precedence: matched reference change; otherwise `_inside` the 100-ms-trimmed stable regions; otherwise `_inside` supported spans (`unmatched_nonstable`); otherwise `outside_reference`. Retain the inherited 10⁻⁹-second `_inside` tolerance. Acoustic missingness never changes matching or category. |

Store complete distance sequences, original run/ABA membership, both endpoint distances and every internal edge. Retain short cells and zero reference support. No scalar excursion score, cutoff or new path is constructed.

## Paired channels and reference comparison

All 81 Klangio pairs have equal duration and byte-identical saved references; acoustic delay/drift calibration is unknown. Apply each channel's event grid to both channels at identical file times, without inferring alignment or fitting an offset. This adds 23,477 cells: 66,529 grid cells and 65,245 adjacent edges in total. Compare within-channel distance trajectories at the file clock; they do not supply independent acoustic-boundary truth. IDMT recordings of shared pieces are not time-aligned counterparts. A second channel is a diagnostic comparison, not a prediction requirement.

Save and hash every acoustic row before attaching references. Then use the unchanged 100-ms matching/stable-region definitions and original excursion categories. Report reference changes inside unchanged neural runs, endpoint matches, unmatched reference changes, and prior deletion gains/losses. Retain original labelled/timing identity flags and the matched event's boundary/internal status: geometric placement inside a run alone does not establish a missed change. Preserve all populations and source groups; channels, tempi and constructed variants remain dependent.

For each population, recording and source group, report median and first/third quartiles of finite distances and ranks (`numpy.quantile`, `method="linear"`). These summaries use own grids only; counterpart grids remain in arrays and paired comparisons. Cross-tabulate original run boundaries/internal edges with reference-matched changes/stable interiors; retain unmatched nonstable and unsupported edges separately. Apply the inherited one-to-one timing matcher to all event-grid edges before considering acoustic missingness. Show total, finite, missing and crossing-support counts, including each edge's two cell support fractions. Quartiles describe distributions and do not define cutoffs.

For each Klangio source grid, representation and support view, report Spearman correlation of paired rank trajectories after retaining finite pairs and reranking each trajectory with average ties. Mark it undefined with fewer than two finite pairs or zero variance. Show paired coverage and list both source-grid correlations per performance. Edges and frames are not independent replicates.

Raw changes inside an averaged anchor support investigating temporal aggregation. Similar raw trajectories with different projection behaviour support a recording-condition explanation. Agreement across channels that conflicts with references leaves annotation consistency unresolved. If useful changes lack detected events, this event-grid diagnostic cannot locate them. If helpful and harmful deletions show the same continuity, continuity cannot select the correct chord identity. Effects confined to one recording, support geometry or repeated attacks do not justify a new selector.

Process one recording at a time on one CPU thread; reuse its frames for both grids. Own-grid raw vectors require 129.85 MB before compression; both grids and support views require 401.30 MB. Runtime is unmeasured. Record audio/resampling, STFT, pooling, reference attachment, hashing/I/O, peak memory and external whole-process time separately. No neural inference, fresh audio, parameter search or reference correction is part of this diagnostic.
