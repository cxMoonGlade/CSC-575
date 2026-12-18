# Guitar Chord Recognition: Templates and Learned Sequences

CSC475/575 final project · Christopher Xu · Solo project · December 2026

[Open the notebook](https://github.com/cxMoonGlade/CSC-575/blob/main/notebooks/Guitar-Chord-Recognition.ipynb) · [Run the recognizer](https://github.com/cxMoonGlade/CSC-575/tree/main) · [Original progress report](report/progress_report.pdf)

## Find the experiments in the final report

For Table 3, start with the [three stages](experiments/standard_chroma/README.md) and [saved scores](results/standard_chroma/stage3/summary.csv). The frozen network labelled the most time correctly among those stages. On IDMT the sequence model kept 210 of the network's 467 correct changes. The notebook shows why the model can remove an extra chord in one recording and miss a real chord in another.

[Selective and Rescore](results/standard_chroma/rescore/summary.csv) revisit individual strums. [Local and Adaptive](results/standard_chroma/adaptive/summary.csv) choose between the network and the template. I developed these methods after looking at errors on the same recordings. The results describe those recordings.

The earlier comparison below used note projection. The final comparison uses the same chroma calculation in Stages 1 and 3. See the [reproduction guide](docs/course_completion_2026-12-09/REPRODUCE.md) for the earlier experiments. To hear a Klangio example, place the corresponding WAV next to its HTML page. The label plots work without audio.

## Earlier experiments

The project produces timed major/minor chord labels, playback and CSV export from guitar audio. It compares spectral and note representations, tests third strength and seventh tones in controlled inputs, and extends the system with a frozen neural strumming/chord model and a learned sequence model.

### Frozen network and sequence model with note projection

The released joint model [20] supplies event times and chord scores. Its weights remain frozen. The project implements its adapter, compares timing combinations, and trains a separate sequence model with two global coefficients for neural evidence alone or three when projection change evidence is included.

On the initial eight reserved performances (16 phone/pickup files), the complete network was more accurate than either the template baseline or the timing combinations:

| Method | Accuracy | Stable switches | Correct change matches |
| --- | ---: | ---: | ---: |
| Projection frame Viterbi | 87.70% | 119 | 154 |
| Simple onsets + projection Viterbi | 88.85% | 35 | 227 |
| Neural onsets + projection Viterbi | 89.09% | 35 | 228 |
| Complete joint network | 91.23% | 18 | 258 |

All methods share the reference support and 292 reference changes. The recordings were reserved from the new processing choices, but their parent corpus was used to train or validate the released network. Full audio-to-interval costs were 6.30, 6.94, 14.34 and 8.04 seconds, respectively, with loading and warm-up recorded separately. [Comparison and reproduction](results/strumming_comparison/README.md) · [Playback examples](results/strumming_comparison/presentation/index.html)

The learned sequence comparison uses all 418 already-examined natural recordings from 145 source groups. Five group folds keep related channels, instruments and tempi together. Projection lowered conditional sequence loss in both datasets, but both sequence models lost accuracy and original change matches relative to the original network:

| Dataset / output | Accuracy | Stable switches | Lost original labelled / timing matches |
| --- | ---: | ---: | ---: |
| Klangio / original network | 93.02% | 233 | 0 / 0 |
| Klangio / neural sequence | 91.99% | 65 | 43 / 66 |
| Klangio / neural + projection sequence | 92.11% | 63 | 37 / 58 |
| IDMT / original network | 65.10% | 2,103 | 0 / 0 |
| IDMT / neural sequence | 54.81% | 252 | 259 / 532 |
| IDMT / neural + projection sequence | 55.01% | 220 | 257 / 517 |

Projection improves the matching sequence control, but fewer stable switches do not establish preservation of real changes. These are exposed-data development results. Stable switches can include mistimed true changes, and newly matched changes do not compensate for lost original identities. [Method and complete results](docs/research/whole_change_2026-12-08/structured_sequence_result_note.md) · [Generated-table evidence](docs/course_completion_2026-12-09/core_evidence.json)

The earlier [boundary](results/onset_mechanisms/README.md), [relative-evidence](results/complementary_evidence/README.md) and [whole-excursion studies](results/whole_change/README.md) retain other tested explanations and negative results. The original template study follows below.

## Project description

The project implements a guitar chord recognizer with timed major/minor labels, playback and CSV export. The original multi-resolution experiments found little benefit from window fusion. Estimating note strengths before octave folding improved overall accuracy, but also exposed a difference in decoded major/minor errors. This led to the research question: **How does an added seventh affect major/minor recognition as third strength varies?**

The completed controlled study separates same-root quality scores from competing-root decisions. Across 1,728 synthetic confirmation sequences, adding a minor seventh reduced mean quality margins, but every event-interior margin still favoured the correct quality. Raw and calibrated interior errors selected other roots. Shared strong smoothing introduced quality errors that disappeared after synthetic-development calibration; quality errors remained near event boundaries. These findings describe the tested synthetic conditions, not a measured cause of the earlier guitar errors.

## Data and method

GuitarSet v1.1.0 microphone recordings of accompaniment and performed chord annotations [18] provide 119 development recordings from progression families 1 and 2 after one timing-error exclusion. Family 3 has already been evaluated and is excluded from parameter selection. All variants of a progression family remain together in the [saved split](configs/guitarset_split.json).

The recorded-guitar comparison uses 64 IDMT-SMT-Guitar [19] subset-4 `acoustic_mic/fast` files. They share piece IDs with the earlier slow-tempo comparison. Their 29.77 minutes are 59.56% scoreable, 27.07% unannotated leading/trailing audio and 13.37% unsupported labels. Five files have no scoreable intervals. This reassessment is exploratory. [Data and software resources](docs/resources.md) include download instructions.

Audio is mono at 22,050 Hz, with a 512-sample hop and MIDI range 36–95. The spectral front ends use 2,048- and 8,192-sample STFT windows or CQT chroma. The main comparison retains Long STFT and two representations fitted to its magnitude spectrum: direct projection fits each fundamental-only Hann sine profile separately; NNLS fits all profiles jointly. Note strengths are folded into twelve pitch classes. Recorded audio uses a tuning estimate; synthetic audio uses its known tuning of zero.

Each frame receives L2 normalization and 24 equal-weight, unit-length major/minor templates. Frames at least 45 dB below peak RMS receive `N`. Raw labels maximize frame scores; Viterbi decoding maximizes their sum minus a penalty for each switch. For nonzero chroma before normalization,

$$
s(C\mathrm{maj})-s(C\mathrm{min})
=\frac{c_E-c_{E^\flat}}{\sqrt{3}\,\lVert c\rVert_2}.
$$

Adding only B♭ shrinks a nonzero margin without reversing its sign. For ideal Cm7, C minor and E♭ major tie whenever root and seventh strengths match, including all three tested third levels. Maximizers within `1e-12`, reference membership and deterministic label errors are recorded separately.

Duration-weighted chord accuracy includes reference `N`; root accuracy excludes it but counts predicted `N` as wrong. Labels follow `mir_eval.majmin`; unsupported labels and gaps are excluded. Same-root quality error means the root is correct and major/minor type is wrong. Recorded-guitar boundary F1 uses one-to-one matching within 100 ms, excluding gap edges. Python, NumPy/SciPy, librosa [16], SoundFile and mir_eval [17] support the implementation.

## Results

### Recorded guitar and decoder calibration

Short STFT, CQT, Long STFT and adaptive fusion reached 64.56%, 64.95%, 71.97% and 71.66% development chord accuracy. Fixed fusion selected zero short-window weight. A later 4,096/8,192 blend scored 72.22% on development data but 65.56% on slow IDMT, below Long STFT's 65.73%. This weak transfer motivated note representations. The [original search](results/parameter_selection/candidate_summary.csv) and [follow-up experiments](results/optimization_v2/README.md) preserve all candidates.

| Representation | Development chord | Fast IDMT chord | Fast IDMT root | Full inference |
|---|---:|---:|---:|---:|
| Long STFT | 71.97% | 64.70% | 73.91% | 9.49 s |
| Projection | 78.02% | 67.80% | 78.32% | 10.43 s |
| NNLS | 78.37% | 66.95% | 78.45% | 44.37 s |

Runtime covers all 64 fast files on one CPU thread without cached features. Projection improved 30 scoreable files, tied 13 and worsened 16; rock/blues accuracy fell by 6.18 points. Boundary F1 rose from 27.27% to 28.90%, mainly through recall. These scores measure agreement with annotated boundaries. The [recording-level results](results/root_optimization/README.md) include improved and worsened examples.

Each representation was then calibrated independently on the 119 GuitarSet development files. The fixed penalty grid was `{0, 0.125, 0.25, 0.5, 1, 2, 4, 8, 16, 32, 64}`. Selection maximized pooled chord accuracy, with the smaller penalty winning ties within `1e-12`. All three selected **λ = 4**, reproducing the existing predictions. This development objective and grid did not remove the quality-error gap; they do not establish an optimal IDMT penalty. [Calibration results and reproduction notes](docs/research/finalization_2026-12-03/calibration_notes.md) retain the frozen choices and archive checks.

<a id="preliminary-error-analysis-and-next-experiments"></a>
### From the guitar error case to controlled experiments

Raw same-root quality errors were nearly equal for Long STFT and projection (49.58 and 49.64 s); shared decoding reduced them to 19.07 and 27.41 s. The 8.34 s difference was concentrated in `rock_6`, whose A7/D7/E7 references reduce to major. Root errors were more common, but this quality regression provided a specific case for testing feature scores and decoding.

In the [saved diagnostic](docs/research/rock6_third_diagnostic_2026-11-16/README.md), the major template still outscored its same-root minor counterpart during 7.85 of projection's 9.89 s of decoded quality errors. The mean margin over those errors was negative, so duration and score magnitude both matter. Physical third strength was not measured in these recordings.

### Paired synthetic study

The design uses twelve tonics, three register bases (MIDI 36, 48, 60), and sine or six-partial `1/h` timbres. Root/fifth coefficients remain 1; third coefficients are `{1, 0.5, 0.25}` and minor-seventh coefficients are `{0, 1}`. Components have unit whole-note RMS after the envelope. Each pair shares component waveforms, phases, onsets and durations, with a common gain of 0.05. Whole-clip gain scaling was checked separately and left normalized chroma and raw/shared predictions unchanged on the checked development example.

Each eight-second sequence contains eight events, four same-root quality changes and three root changes. Each quality has two 0.5 s and two 1.5 s events. Six seeded sets of phases and decay parameters define source banks: two supply 864 development sequences, four supply 1,728 confirmation sequences. All variants of a bank stay in its split. Penalties are selected on synthetic development data and frozen before confirmation. [Protocol](docs/research/finalization_2026-12-03/synthetic_protocol.md), [manifest](results/controlled_study/manifest.json) and [frozen selection](results/controlled_study/selection.json) preserve the design.

Interior scoring trims 0.216 s from each event end, retaining 4.548 s of each sequence. Full-duration results remain a separate analysis. The margin compares correct and opposite qualities at the reference root, regardless of the predicted root. Paired effects subtract each seventh-absent result from its seventh-present counterpart. The study is descriptive; frames and treatment variants are not independent replicates.

![Same-root quality margins](results/controlled_study/figures/same_root_margins.png)

The added seventh reduced mean margins in every plotted stratum. All interior margins remained positive, and raw and calibrated same-root quality errors were zero. With raw or calibrated decoding, all triad-only interiors were correctly labelled. With a seventh, other roots could win despite the positive quality margin:

| Representation | Synthetic λ | Seventh-present interior root error: major | Minor | Full-duration chord accuracy |
|---|---:|---:|---:|---:|
| Long STFT | 0 | 10.25% | 69.54% | 73.96% |
| Projection | 0.25 | 8.81% | 61.20% | 79.46% |
| NNLS | 0.25 | 8.81% | 58.90% | 79.89% |

The root-error columns pool strengths, timbres, registers and confirmation banks; full-duration accuracy includes both seventh conditions. Projection's major-reference interior errors occurred only with harmonic timbre and the weakest third. Ideal minor-seventh inputs retained the reference in a two-template maximizing set throughout the interior, yet deterministic calibrated decoding chose another root for 97.54% of that subgroup's time. The ideal control is therefore not an accuracy upper bound.

Shared λ = 4 introduced interior quality-error rates of 5.02%, 2.58% and 2.30% for Long STFT, projection and NNLS. Synthetic calibration removed them. For projection, labelled quality-change recall increased from 35.40% to 69.05%, with 99.27% precision after calibration. Matching requires the correct ordered labels within 100 ms, unlike the label-independent guitar boundary metric. Full-duration calibrated quality errors remained at 2.30%, 2.10% and 2.10%, outside the defined interiors.

[Raw, shared and calibrated error curves](results/controlled_study/figures) and [full-duration curves](results/controlled_study/figures_all) retain both qualities and timbres. The [results guide](results/controlled_study/README.md) links the complete analyses. The observed root competition motivated the following template experiment.

### Seventh templates: improvement and failure conditions

The extension adds dominant-seventh and minor-seventh templates, then takes the larger triad/seventh score for each major/minor label before decoding. This candidate is labelled Pooled 48. Projection features and the output vocabulary remain fixed. Each method selects its switching penalty on development data.

| Comparison | Triad accuracy | Pooled 48 accuracy |
|---|---:|---:|
| New synthetic confirmation, 1,728 sequences | 79.91% | 96.21% |
| Strength/voicing stress, 1,152 sequences | 57.31% | 96.42% |
| Major-sixth test, 288 sequences | 57.75% | 0.00% |
| Fast IDMT, exploratory revisit | 67.80% | 66.78% |

These calibrated, duration-weighted scores cover full synthetic sequences and supported IDMT intervals. Synthetic penalties were 0.25 for both methods, whereas GuitarSet development selected 4 and 2. The new primary comparison used fresh phases and envelopes. Seventh-present interior root error fell from 35.09% to zero, although full-duration quality error rose from 1.83% to 2.24% near boundaries. Major-sixth chords exposed a vocabulary problem: C6 and Am7 share a pitch-class set, and the expanded templates favoured the minor-seventh interpretation. On the fast-IDMT revisit, fewer quality errors coincided with more root errors. The existing recognizer remains the default.

The [extension results](results/seventh_extension/README.md) include error plots, all source-bank effects and a [three-case audio demonstration](results/seventh_extension/demo/playback.html).

## Running and listening

Use Python 3.13; saved runs use 3.13.13. Install the locked environment for the original template pipeline:

```bash
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
```

The neural adapter uses a separate Python 3.12 environment. The [reproduction guide](docs/course_completion_2026-12-09/REPRODUCE.md) distinguishes the environments, focused checks and the cached inputs required by the sequence study.

The [projection player](results/root_optimization/demo_projection/playback.html) compares saved guitar predictions, supports timeline seeking and interval playback, and has a [CSV export](results/root_optimization/demo_projection/prediction.csv). The [synthetic player](results/controlled_study/demo/playback.html) presents matched seventh-absent/present audio under raw, shared and calibrated decoding. Download the HTML and open it in a browser; audio is embedded. GitHub displays the source. The [notebook](notebooks/listen.ipynb) retains the original frozen comparison.

For a new audio file:

```bash
.venv/bin/python -m chordrec.note_predict --audio path/to/audio.wav --config configs/note_projection.json --output results/my_audio
```

Use `configs/note_nnls.json` for NNLS. Output includes timed labels, configuration, hashes and timing. Original GuitarSet and IDMT reproduction steps are in [resources](docs/resources.md) and the [fast-set guide](docs/research/root_optimization/fast_validation/README.md). The used test sets remain descriptive evidence; new generalization claims require fresh recordings.

The synthetic experiment needs no external audio. Use a new output and cache directory:

```bash
.venv/bin/python -m chordrec.controlled prepare --output results/controlled_repeat
.venv/bin/python -m chordrec.controlled development --output results/controlled_repeat --cache /tmp/chord-repeat-cache
.venv/bin/python -m chordrec.controlled confirmation --output results/controlled_repeat --cache /tmp/chord-repeat-cache
.venv/bin/python -m chordrec.controlled_figures --results results/controlled_repeat --output results/controlled_repeat/figures
.venv/bin/python -m chordrec.controlled_demo --study results/controlled_repeat
```

The stages check frozen source, configuration and development evidence before confirmation.

## Related work

Reviews organize chord recognition around spectral representations, chord models and temporal context [1–3]. Vocabulary reduction and annotation differences affect what counts as a correct label [4, 5]; seventh tones remain in the audio even when evaluation reduces the target to a triad.

Mauch and Dixon [9] use harmonic note profiles and NNLS. Reassigned spectra [10] and learned chroma [11] offer other representations. Ding et al. [6] compare estimated pitches with score-derived inputs in a learned two-stage recognizer. The present ideal control provides a diagnostic comparison with fixed templates. ChordFormer [7] examines quality confusions at correct roots, and a component-prediction ablation in Poltronieri et al. [8] improves root accuracy while reducing major/minor accuracy. These studies motivate separate root and quality analyses.

Suitable switching penalties depend on the acoustic model [12]. Duration modelling [13] and event-based prediction [14] address temporal structure more explicitly. Phan et al. [15] provide another released model, which was not evaluated here. The ML comparison above uses the joint strumming/chord model of Murgul et al. [20]. The [literature review](docs/research/recent_chord_literature_2026-11-15/review.md) records reading depth and applicability; the other models in that literature review were not run as baselines here.

## Christopher Xu

The solo project covers implementation, evaluation, demonstrations and writing. The original objectives and indicators are retained below.

- Objective 1: Build a functional multi-resolution chord recognizer.
  - PI1 (basic): Load aligned audio and annotations and produce single-window predictions. **Done.**
  - PI2 (basic): Extract aligned short-window, long-window and CQT chroma. **Done.**
  - PI3 (expected): Implement fixed and adaptive fusion with the shared decoder. **Done.**
  - PI4 (expected): Provide playback, a chord timeline and timestamped CSV export. **Done.**
  - PI5 (advanced): Compare reassigned chroma with the main front ends. **Not implemented.**
- Objective 2: Evaluate the recognition methods and explain their differences.
  - PI1 (basic): Save the recording split, settings and software versions. **Done.**
  - PI2 (basic): Calculate duration accuracy, annotation coverage and boundary metrics. **Done.**
  - PI3 (expected): Compare accuracy and full runtime by recording, including improved and worsened examples. **Done.**
  - PI4 (expected): Complete related work, results and discussion in the README and final report. **Done.**
  - PI5 (advanced): Estimate uncertainty by bootstrapping independent test songs. **Not implemented; the existing split does not supply independent songs.**

## Final goals and milestones

The **basic and expected work** is complete: a reproducible recognizer and player, representation comparisons, decoder calibration, controlled confirmation and reporting. The **advanced ML work** includes integration of a frozen joint network and a separately trained sequence model with a fixed single-source control. The original synthetic and seventh-template studies remain complete, including their real-recording regressions. The stronger research goal of reducing false switches while preserving every original change and accuracy was not achieved; that exploration was closed on 9 December rather than used as a condition for course completion.

The [main history](https://github.com/cxMoonGlade/CSC-575/commits/main/) follows the recognizer. The [dev history](https://github.com/cxMoonGlade/CSC-575/commits/dev/) includes the training code and results. The public copies omit private course materials and embedded Klangio audio. The original dates and commit messages are preserved. Some commit IDs in archived run logs refer to the original local history.

| Dates | Completed work |
|---|---|
| Nov. 7–10 | Recognition pipeline, feature/fusion comparison, note representations and frozen fast-IDMT evaluation. |
| Nov. 11–17 | Literature follow-up, error diagnostics, research question and progress report. |
| Dec. 3 | Decoder calibration, controlled development/confirmation, independent result checks, demonstrations and final report. |
| Dec. 4–8 | Frozen model comparison, complementarity analyses, whole-excursion confirmation, fixed learning and controlled mixture diagnostics. |
| Dec. 9 | Course-report integration, selected-result verification, reproduction and demonstration checks. |
| Dec. 15–16 | Reused Stage 1 chroma in Stage 3, checked lost and gained changes and compared four later methods. |
| Dec. 18 | Linked the notebook, code and results for the final comparison. |

## References

Full BibTeX entries are in [references.bib](references.bib).

[1] M. McVicar, R. Santos-Rodríguez, Y. Ni, and T. De Bie. "Automatic Chord Estimation from Audio: A Review of the State of the Art." *IEEE/ACM TASLP* 22(2), 556-575, 2014. [DOI](https://doi.org/10.1109/TASLP.2013.2294580).

[2] J. Pauwels, K. O'Hanlon, E. Gómez, and M. B. Sandler. "20 Years of Automatic Chord Recognition from Audio." *ISMIR*, 54-63, 2019. [DOI](https://doi.org/10.5281/zenodo.3527739).

[3] M. Müller. "An Educational Guide through the FMP Notebooks for Teaching and Learning Fundamentals of Music Processing." *Signals* 2(2), 245–285, 2021. [DOI](https://doi.org/10.3390/signals2020018).

[4] E. J. Humphrey and J. P. Bello. "Four Timely Insights on Automatic Chord Estimation." *ISMIR*, 673-679, 2015. [Paper](https://archives.ismir.net/ismir2015/paper/000294.pdf).

[5] H. V. Koops, W. B. de Haas, J. A. Burgoyne, J. Bransen, A. Kent-Muller, and A. Volk. "Annotator Subjectivity in Harmony Annotations of Popular Music." *Journal of New Music Research* 48(3), 232-252, 2019. [DOI](https://doi.org/10.1080/09298215.2019.1613436).

[6] Y. Ding, Y. Venohr, S. Strahl, M. Müller, and C. Weiß. "Revisiting Two-Stage Audio Chord Recognition in the Deep-Learning Era: Leveraging Multi-Pitch Estimation and Symbolic Pretraining." *ISMIR*, 552–560, 2026. [Paper](https://ismir2026program.ismir.net/poster_266.html).

[7] M. W. Akram, S. Dettori, V. Colla, and G. C. Buttazzo. "ChordFormer: A Conformer-Based Architecture for Large-Vocabulary Audio Chord Recognition." *IEEE Transactions on Audio, Speech and Language Processing* 34, 581–595, 2026. [DOI](https://doi.org/10.1109/TASLPRO.2025.3646468).

[8] A. Poltronieri, X. Serra, and M. Rocamora. "From Discord to Harmony: Decomposed Consonance-Based Training for Improved Audio Chord Estimation." *ISMIR*, 492–500, 2025. [DOI](https://doi.org/10.5281/zenodo.17811559).

[9] M. Mauch and S. Dixon. "Approximate Note Transcription for the Improved Identification of Difficult Chords." *ISMIR*, 135-140, 2010. [Paper](https://webspace.eecs.qmul.ac.uk/s.e.dixon/pub/2010/Mauch-Dixon-ISMIR-2010.pdf).

[10] M. Khadkevich and M. Omologo. "Reassigned Spectrum-Based Feature Extraction for GMM-Based Automatic Chord Recognition." *EURASIP Journal on Audio, Speech, and Music Processing* 2013, article 15, 2013. [DOI](https://doi.org/10.1186/1687-4722-2013-15).

[11] F. Korzeniowski and G. Widmer. "Feature Learning for Chord Recognition: The Deep Chroma Extractor." *ISMIR*, 37-43, 2016. [Paper](https://arxiv.org/abs/1612.05065).

[12] T. Cho, R. J. Weiss, and J. P. Bello. "Exploring Common Variations in State of the Art Chord Recognition Systems." *Sound and Music Computing Conference*, 1–8, 2010. [Paper](https://ronw.net/pubs/smc2010-chordreco.pdf).

[13] F. Korzeniowski and G. Widmer. "Improved Chord Recognition by Combining Duration and Harmonic Language Models." *ISMIR*, 10-17, 2018. [Paper](https://archives.ismir.net/ismir2018/paper/000300.pdf).

[14] L. Kim and J. Park. "An Event-Based Sequence Modeling Approach to Recognizing Non-Triad Chords with Oversegmentation Minimization." *ICASSP*, 2026, accepted paper; author manuscript. [Paper](https://arxiv.org/abs/2604.24386v1).

[15] N. Phan, R. Jin, G. Liu, and X. Dong. "Enhancing Automatic Chord Recognition via Pseudo-Labeling and Knowledge Distillation." *DAFx*, 2026; author manuscript v5. [Paper](https://arxiv.org/abs/2602.19778v5).

[16] B. McFee, C. Raffel, D. Liang, D. P. W. Ellis, M. McVicar, E. Battenberg, and O. Nieto. "librosa: Audio and Music Signal Analysis in Python." *Proceedings of the 14th Python in Science Conference*, 18-24, 2015. [DOI](https://doi.org/10.25080/Majora-7b98e3ed-003).

[17] C. Raffel, B. McFee, E. J. Humphrey, J. Salamon, O. Nieto, D. Liang, and D. P. W. Ellis. "mir_eval: A Transparent Implementation of Common MIR Metrics." *ISMIR*, 367-372, 2014. [Paper](https://www.justinsalamon.com/uploads/4/3/9/4/4394963/raffel_mir_eval_ismir2014.pdf).

[18] Q. Xi, R. M. Bittner, J. Pauwels, X. Ye, and J. P. Bello. "GuitarSet." Version 1.1.0, Zenodo, 2019. [Dataset](https://doi.org/10.5281/zenodo.3371780).

[19] C. Kehling, A. Männchen, and A. Eppler. "IDMT-SMT-Guitar Dataset." Version 1.0.0, Zenodo, 2023. [Dataset](https://doi.org/10.5281/zenodo.7544110).

[20] S. Murgul, J. Schimper, and M. Heizmann. "Joint Transcription of Acoustic Guitar Strumming Directions and Chords." *ISMIR*, 477–483, 2025. [DOI](https://doi.org/10.5281/zenodo.17811416).
