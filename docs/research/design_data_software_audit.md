# Data, software, and evaluation audit for finite-field chord-template matching

Prepared 2026-10-23. This supports a six-week design specification (2026-10-23–2026-12-03), not a claim of completed experiments. Design update: the user has switched to a solo project by Christopher Xu. The primary target is now 20 verified Beatles songs: 10 development and 10 held-out test song groups. Notebook playback plus a chord timeline is the core demonstration; Streamlit and additional features are optional. JAAH is an optional source of arithmetic fixtures only. CASD and ChoCo motivate these resource choices; they are not additional required test suites.

The CASD/ChoCo reading is reused from [the existing audit](data_evaluation_audit.md); JAAH, librosa, and mir_eval were additionally read from original papers. Distinguish **author statement**, **finite experimental evidence**, and **design recommendation** below. No audio pipeline or recognition experiment was run for this audit.

## 1. Five reference entries ready for the English README

1. H. V. Koops, W. B. de Haas, J. A. Burgoyne, J. Bransen, A. Kent-Muller, and A. Volk, “Annotator subjectivity in harmony annotations of popular music,” *Journal of New Music Research*, vol. 48, no. 3, pp. 232–252, 2019. DOI: [10.1080/09298215.2019.1613436](https://doi.org/10.1080/09298215.2019.1613436). [Institutional full text](https://research-portal.uu.nl/ws/files/236635069/Annotator_subjectivity_in_harmony_annotations_of_popular_music.pdf).
2. J. de Berardinis, A. Meroño-Peñuela, A. Poltronieri, and V. Presutti, “ChoCo: a Chord Corpus and a Data Transformation Workflow for Musical Harmony Knowledge Graphs,” *Scientific Data*, vol. 10, article 641, 2023. DOI: [10.1038/s41597-023-02410-w](https://doi.org/10.1038/s41597-023-02410-w). [Author PDF](https://albertmeronyo.org/assets/pdf/s41597-023-02410-w.pdf).
3. V. Eremenko, E. Demirel, B. Bozkurt, and X. Serra, “Audio-Aligned Jazz Harmony Dataset for Automatic Chord Transcription and Corpus-based Research,” in *Proceedings of the 19th International Society for Music Information Retrieval Conference (ISMIR)*, pp. 483–490, 2018. [Official proceedings PDF](https://ismir2018.ircam.fr/doc/pdfs/206_Paper.pdf). The authors' paper deposit has DOI [10.5281/zenodo.1291834](https://doi.org/10.5281/zenodo.1291834); the dataset DOI cited by the paper is **10.5281/zenodo.1290736**, a different resource. This audit read the official proceedings PDF; it did not establish byte-level equivalence with the June 2018 deposited manuscript.
4. B. McFee, C. Raffel, D. Liang, D. P. W. Ellis, M. McVicar, E. Battenberg, and O. Nieto, “librosa: Audio and Music Signal Analysis in Python,” in *Proceedings of the 14th Python in Science Conference (SciPy)*, pp. 18–24, 2015. DOI: [10.25080/Majora-7b98e3ed-003](https://doi.org/10.25080/Majora-7b98e3ed-003). [Author PDF](https://brianmcfee.net/papers/scipy2015_librosa.pdf).
5. C. Raffel, B. McFee, E. J. Humphrey, J. Salamon, O. Nieto, D. Liang, and D. P. W. Ellis, “mir_eval: A Transparent Implementation of Common MIR Metrics,” in *Proceedings of the 15th International Society for Music Information Retrieval Conference (ISMIR)*, pp. 367–372, 2014. [Author PDF](https://www.justinsalamon.com/uploads/4/3/9/4/4394963/raffel_mir_eval_ismir2014.pdf). A paper DOI was not verified; omit it rather than inventing one.

The three newly acquired PDFs and extracted text are in `papers/` under `Eremenko_et_al_2018_JAAH`, `McFee_et_al_2015_librosa`, and `Raffel_et_al_2014_mir_eval`. The earlier CASD/ChoCo PDFs remain there under their original names.

## 2. Six-part applicability audit

### D1. CASD — resource-selection context

- **Inputs:** 50 selected popular recordings, four experienced musicians, and a practical instrument-specific accompaniment task.
- **Allowed operations:** Beat-grid listening/annotation, optional synthesized playback, expandable chord labels; retain individual annotations rather than forcing consensus.
- **Outputs:** Per-annotator chord labels, difficulty ratings, annotation times, and agreement statistics.
- **Error/guarantee:** Vocabulary-dependent agreement; Table 3 reports majmin .73. This is finite inter-annotator evidence, not a universal accuracy ceiling or a guarantee that any particular differing label is acceptable.
- **Total cost:** Author-reported mean annotation time 20.25 minutes per song per annotator, plus selection, beat verification, software, and analysis; complete costs not given.
- **Failure/conditions:** Four annotators and one practical task; beat-constrained timing; limited repertoire. No implication that modular arithmetic resolves interpretive ambiguity.
- **Reading/location:** Previously read §§3, 5, 7 and relevant §4/§6 passages; original journal pp.236–250. Full depth log: P2 in `data_evaluation_audit.md`.
- **Use here:** Explain why the project claims arithmetic equivalence/controlled quantization effects, not objectively correct harmonic interpretation. No CASD evaluation commitment.

### D2. ChoCo — resource-selection context

- **Inputs:** 18 pre-existing collections, heterogeneous labels, metadata, audio-related annotations, and symbolic-score annotations.
- **Allowed operations:** Parsing, JAMS conversion, notation conversion, provenance enrichment, and knowledge-graph linking.
- **Outputs:** A reusable annotation corpus and graph; v1.0 contains 20,086 JAMS files, of which 2,283 originate from audio collections and 17,803 from symbolic music.
- **Error/guarantee:** Sample-based conversion checks; 193/196 expert-checked converted chords correct in Table 7. No guarantee that every annotation is acoustically correct or an independent recording.
- **Total cost:** Source-specific conversion and metadata work, human verification, graph construction; unified end-to-end cost unknown.
- **Failure/conditions:** Seconds versus measure/beat time axes; incomplete recording identity; source overlap; key-dependent conversion. Standardized labels do not supply missing audio.
- **Reading/location:** Previously read conversion pp.3–7, Data Records pp.13–16, Technical Validation pp.17–19, and relevant usage guidance. Full depth log: P3 in `data_evaluation_audit.md`.
- **Use here:** Explain why one verified audio/annotation corpus is a cleaner deliverable than combining all downloaded resources. No large-scale ChoCo benchmark commitment.

### D3. JAAH — optional cached-feature arithmetic fixtures

- **Inputs:** 113 recordings from two Smithsonian jazz collections, approximately seven hours, spanning selected earlier jazz styles; metadata, recordings, and existing transcriptions inform annotation.
- **Allowed operations:** Automatic beat tracking with manual correction; musician transcription, syntax checking and sonification; NNLS chroma extraction; comparison of Chordino and CREMA using multiple vocabularies.
- **Outputs:** Beat-aligned lead-sheet-style harmony and structure annotations, precomputed chroma, corpus statistics, and chord-recognition baseline scores.
- **Error/guarantee:** Table 2 separately reports vocabulary coverage and accuracy on covered duration. The custom Jazz5 result is task-specific, not a guarantee for our major/minor templates. No guarantee of label uniqueness or cross-genre robustness.
- **Total cost:** Audio acquisition, beat correction, expert transcription and review, feature extraction, recognition and evaluation. Complete preprocessing/runtime/annotation costs are not reported.
- **Failure/conditions:** §3.2 excludes free/modal jazz and postpones modal/quartal structures. §3.3 sometimes repeats head harmony into a solo if rhythm-section chords are unclear. Lead-sheet labels need not enumerate every sounding pitch; §2.3 and §4.1 explicitly discuss omitted fifths and ignored inversions.
- **Reading/location:** Read §1, §2.3, §§3–6 and Tables 1–2; skimmed contextual §2.1–2.2; references not independently audited. These are proceedings pp.483–488; no appendix.
- **Local verification:** `datasets/JAAH/features/` has 113 `.csv.gz` files. A sampled file contains one timestamp column followed by 12 nonnegative features; successive times differ by about 0.04644 s. This sample check does not establish every file's layout or pitch ordering. Verify column ordering and extraction convention before labeling optional output.
- **Use here:** Take unconditioned framewise chroma as numerical fixtures for integer/FFT/NTT parity. The documentation also describes **reference-root-aligned, beat-smoothed degree features** for corpus plots; those use label information and must not be mistaken for an audio-only recognizer input. No jazz-recognition accuracy or audio-to-label runtime claim is required.

### S1. librosa — audio frontend and timing conventions

- **Inputs:** Audio arrays and sample rate, or existing feature arrays plus explicit transform parameters.
- **Allowed operations:** Loading/resampling, STFT/CQT, chroma, normalization, time conversion, and optional caching; many other functions are outside this project's scope.
- **Outputs:** Spectra, features, and time-indexed analysis results; the paper does not supply a complete chord recognizer.
- **Error/guarantee:** The paper describes regression checks against implementations and data-dependent beat/onset parameter tuning; it supplies no chord-accuracy guarantee or uniform acoustic-feature error bound.
- **Total cost:** Decoding, resampling, spectrum/feature computation and memory; intermediate caching can avoid repeated work, but cache effects must be recorded. The paper is not a complete benchmark for the proposed pipeline.
- **Failure/conditions:** Defaults are conventions, not universally optimal parameters. Paper version 0.4.0 differs from modern versions; its historical padding behavior must not silently determine our modern implementation. Twelve-tone/octave-folded chroma does not preserve general voicing.
- **Reading/location:** Read Design Principles/Conventions, core/features, caching and Parameter Tuning; author-PDF pp.1–3, 5–7. Other package modules inspected only as context. Current implementation semantics additionally checked against **librosa 0.11.0** official `stft` and `frames_to_time` documentation.
- **Use here:** Cite the paper for the library, pin the actual software version/configuration for reproducibility, and use one common frontend for all backends.

### S2. mir_eval — interval scoring and reference coverage

- **Inputs:** Reference and predicted labeled time intervals with parseable chord syntax; not raw audio.
- **Allowed operations:** Label parsing, comparison under specified vocabularies, common interval-boundary construction, duration weighting, and interval-span adjustment.
- **Outputs:** Reproducible metric values under stated rules.
- **Error/guarantee:** The 2014 paper compares its implementation against existing evaluation systems (12 chord algorithms, 217 examples, Table 1). Table 2/§4.8 show small but nonzero differences from MIREX, including ambiguous exclusion rules. Standardized software does not guarantee semantic correctness or identical results across versions.
- **Total cost:** Label parsing, interval merging and scoring; evaluation cost is separate from prediction cost. The paper does not report a full complexity/runtime benchmark for this project.
- **Failure/conditions:** Unsupported syntax can raise errors; out-of-gamut references are excluded for restricted vocabularies. Exclusion and interval-span choices change denominators. The paper's historical prose is not a substitute for pinned implementation behavior.
- **Reading/location:** Read §§1–2, §3.2, §4 experimental comparison, Tables 1–2, §4.8, and §5; other task-specific metrics were not reviewed in depth. Additionally inspected `encode`, quality definitions, `majmin`, `weighted_accuracy`, and `evaluate` in **mir_eval 0.8.2**, tag commit `8db0b3812e2032544c1fc00d02d4256cab043f3d` (2025-02-25).

## 3. Recommended evaluation contract

These are design recommendations, not findings attributed to the cited papers.

### 3.1 Primary corpus and holdout

Use 20 Beatles songs only after checking the user's audio version, filename-to-annotation identity, duration, and alignment. The number 20 is a delivery target, not a statement that 20 matches have already been verified. Record a manifest containing song-group ID, source audio checksum, label path/checksum, verified time span, frontend configuration, and split.

Assign 10 song groups to development and 10 to test before tuning template normalization, chroma settings, quantization choices, the N threshold, or optional smoothing. All excerpts, pitch shifts, channels, and duplicate versions of one song stay in its group. A fixed seeded selection with broad album coverage is sufficient for this course project; it does not establish artist-independent generalization because all primary songs are by the Beatles. Alignment repairs must follow a documented inspection rule independent of backend accuracy; do not optimize test offsets against recognition scores.

No model-training partition is necessary for fixed templates. If template weights become learned, training and tuning must fit wholly within the development allocation or a separately declared training set. Test results should be run after the configuration is frozen and reported regardless of whether NTT is faster.

### 3.2 Four matched computational paths

| Path | Input | What its comparison isolates |
|---|---|---|
| Floating-point direct | Common original chroma and fixed templates | Reference task behavior before quantization |
| Quantized integer direct | Explicitly quantized chroma/templates | Quantization effect versus the floating reference; exact integer score oracle |
| Complex FFT on the same integers | Exactly the integer-direct operands | Floating transform/reconstruction error, keeping quantization fixed |
| Finite-field NTT | Exactly the integer-direct operands | Modular implementation/reconstruction correctness, under the declared non-wrap and machine-overflow conditions |

All paths use the same frame grid, templates, root/quality order, N mask, tie-breaking rule, and postprocessing. Do not compare an NTT implementation with a different frontend or quantizer and attribute the resulting task change to the transform.

Primary arithmetic checks: integer score-array agreement, maximum reconstructed score error, argmax-label agreement, ties, and any overflow/wrap violation. Compare FFT scores before rounding as well as after the declared integer reconstruction; a tiny FFT residual is not a task failure if reconstructed integer scores and decisions agree. Compare NTT scores with integer direct over every tested frame, including frames later masked to N. Quantization-versus-float score/label differences are a separate result from NTT-versus-integer parity.

### 3.3 Fixed, separate no-chord rule

For Beatles audio, derive an N mask from a simple audio-energy rule chosen on development data and freeze it before testing. Apply that identical mask to all four paths. Keep the mask independent of backend numerical noise; a separately tuned score-margin gate for every backend would confound the comparison. State that this is a low-energy heuristic, not a complete detector of all musically non-chordal content. Report N support/recall if useful, without making it the project's central research task.

JAAH arithmetic fixtures need no new N recognizer: test score parity directly. Their cached chroma cannot reproduce an audio-RMS gate without the corresponding audio.

### 3.4 Pinned `majmin` behavior and coverage

Use original parseable reference labels and **mir_eval 0.8.2 `chord.majmin`**, rather than an undocumented custom mapping of all labels into 25 classes. The implementation compares roots and the encoded relative semitone bitmap at positions 0 through 7, requiring the reference pattern in those positions to match major, minor, or N. It therefore admits more than labels literally named `maj` and `min`:

| Reference example | Treatment in this pinned implementation |
|---|---|
| `C:maj`, `C:7`, `C:maj7`, `C:maj6` | Comparable to `C:maj` under majmin |
| `C:min`, `C:min7`, `C:minmaj7`, `C:min6` | Comparable to `C:min` under majmin |
| `C:dim`, `C:hdim7`, `C:aug`, `C:sus2`, `C:sus4`, `C:5` | Normally out of gamut as references; comparison = -1 |
| `N` | A valid no-chord reference, not an unknown label |
| `X` | Unknown/unclassified reference, excluded by this majmin comparison |

These examples were checked against source definitions, not executed against an installed package. Added/omitted degrees and unusual slash-bass notes can alter the encoded bitmap. In particular, `encode` inserts the bass pitch into the bitmap when necessary, so “majmin ignores all possible bass spellings” is too broad. Do not implement eligibility with a string-prefix test.

For the shared interval partition, let `c_i` be `majmin`'s result and `d_i` its duration. Report:

\[
\mathrm{coverage}=\frac{\sum_{i:c_i\ge0}d_i}{\sum_i d_i},\qquad
\mathrm{score}=\frac{\sum_{i:c_i\ge0}d_i c_i}{\sum_{i:c_i\ge0}d_i}.
\]

Pool correct and valid durations across test songs for an explicitly labeled **duration-weighted majmin score over comparable reference time**; also report per-song scores and their unweighted mean. Do not silently duration-weight already-renormalized song scores using whole-song durations, which defines a different aggregate when coverage varies. Unsupported syntax is a parsing/data-validation failure to resolve and log, not a reason to silently drop intervals. If valid reference duration is zero, report the score as undefined with coverage zero rather than treating the library's warning/zero fallback as a meaningful recognition result. Never turn out-of-vocabulary references into N.

Use one reference-defined scoring span for every backend. Check reference continuity and explicitly handle unannotated gaps; do not manufacture N ground truth for gaps. `chord.evaluate` crops/pads predictions to the reference's outer span with N, so accidental missing output must remain visible in validation and scoring rather than being hidden by changing the span.

### 3.5 Frame timestamps and interval construction

Record sample rate, hop size, window/transform settings, padding, and whether frames are centered. For a centered STFT, librosa documents frame t at sample `t * hop_length`; use `frames_to_time(..., sr=sr, hop_length=hop_length)` without adding another half-window offset. Supplying `n_fft` to `frames_to_time` adds a half-window offset intended for non-centered analysis. Mixing these conventions introduces systematic boundary shifts.

Choose and document one frame-to-interval rule. A suitable rule for centered frames is midpoint boundaries between adjacent frame timestamps, clipped to the verified audio span, with first/last intervals extended to the span edges. Merge adjacent identical labels afterward. Use that rule for every path; score exact interval overlap rather than sampling references on a different frame clock. If a CQT frontend is chosen, verify its timestamp convention separately instead of assuming a fixed STFT window.

For JAAH, read the supplied timestamp column rather than guessing sample rate/hop. Because fixtures are solely numerical, timing and absolute pitch order do not affect agreement between implementations operating on the same vectors, but they must be verified before any later musical-label interpretation.

### 3.6 Timing and cost reporting

Report at least two clearly separated measurements:

1. **Audio-to-label time:** audio decode/resample, common frontend, normalization/quantization, backend, reconstruction, N application, optional smoothing, interval conversion. Report whether file I/O is included. Evaluation/plotting is excluded from prediction time and reported separately if material.
2. **Cached-feature matching time:** input chroma already resident; include input conversion/quantization, input transforms, score computation, modular reconstruction, and label selection as applicable. A narrower kernel-only number may be added but should not replace this measurement.

Template spectra and NTT constants can be cached for all applicable paths; report setup separately and its amortization assumptions. Give cold/setup and warm/repeated measurements, batch size, repetitions, software versions, data type, device, and peak working memory where practical. If GPU code is used, synchronize before/after timing and either include transfers or explicitly report them separately. Apply the same data-residency assumptions to integer direct, FFT, and NTT. Python-loop versus vectorized/library-kernel timing is an implementation comparison, not an intrinsic asymptotic advantage of one arithmetic field.

At length 12 with a small fixed template bank, speedup is an experimental question. Exact agreement with the integer baseline plus an honest accuracy/cost tradeoff is an acceptable deliverable even when direct matching is faster. The RTX 5090 is available equipment, not a requirement to move a small operation to the GPU.

## 4. Current software evidence and access notes

- [mir_eval chord documentation](https://mir-eval.readthedocs.io/latest/api/chord.html), served as 0.8.2 on inspection; [pinned source](https://github.com/mir-evaluation/mir_eval/blob/0.8.2/mir_eval/chord.py). Tag SHA and commit date were verified through GitHub's API. The inspected `majmin` implementation matches the default branch at retrieval; the design should still pin the version.
- [librosa 0.11.0 STFT documentation](https://librosa.org/doc/0.11.0/generated/librosa.stft.html), especially `center`, `pad_mode`, and dtype; [frame-to-time documentation](https://librosa.org/doc/0.11.0/generated/librosa.frames_to_time.html), especially the optional `n_fft` offset. These supplement the 2015 paper; they are not separate papers to inflate the reference count.
- JAAH's official proceedings PDF and local repository documentation were inspected. The paper deposit and dataset deposit are distinct resources. Existing feature files were sampled; no soundtrack was downloaded.
- Some author mirrors returned 406/404; the Justin Salamon mirror supplied the mir_eval PDF successfully. All three newly downloaded files were recognized as PDFs and processed by `pdftotext`; no research dependencies were installed.

## 5. Compact README wording

> We will evaluate four matching backends using a common audio frontend and fixed chord templates: floating-point direct matching, quantized integer direct matching, a complex FFT operating on the same integers, and an NTT implementation. The primary dataset will contain 20 verified Beatles songs, split by song into 10 development and 10 held-out test items. We will report exact score agreement with the integer reference, quantization-induced prediction changes, duration-weighted major/minor recognition with reference coverage, and both audio-to-label and cached-feature processing time. A fixed no-chord rule and identical timestamp, tie-breaking, and postprocessing conventions will be shared across backends. JAAH's precomputed chroma may provide additional numerical fixtures without adding a separate jazz-recognition deliverable.

This wording is a plan. It does not assert that the 20 audio/label pairs have already been verified or that finite-field matching improves recognition accuracy or speed.
