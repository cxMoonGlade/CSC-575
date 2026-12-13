# Chord-recognition sources for the finite-field template-matching proposal

Purpose: a focused source packet for the course-project README. The eight priority references support the audio front end, template baseline, temporal scope, and evaluation. C9–C10 are optional additions if the final reference count permits. The numerical-transform and dataset/software references are maintained separately.

This packet reuses the 2026-10-22 literature audits. Author lists and titles were checked against local paper title pages; journal details for C1/C7 were checked against saved Crossref records. Names preserve published forms: middle initials are not expanded speculatively. A verified full-text URL is supplied when no paper DOI has been verified. No claim below attributes acoustic improvement to NTT arithmetic.

## Ready-to-adapt Related Work — three paragraphs, approximately 420 words

Automatic chord recognition estimates time-aligned harmonic labels from recorded music. The reviews by McVicar et al. [C1] and Pauwels et al. [C2] describe systems that combine pitch-related features, chord models, and temporal processing. Chroma represents twelve pitch classes by combining evidence across octaves, making comparison with major and minor chord templates a compact baseline. Its values nevertheless reflect recording and instrumentation effects as well as chord membership. Müller, Ewert, and Kreuzer [C3] investigated transformations that reduce timbral variation, evaluating their features on audio matching rather than an end-to-end chord-recognition task. Mauch and Dixon [C4] used approximate note transcription and non-negative least squares to improve chroma features for difficult chords, including inversions. Their results also show that improvements need not be uniform across chord categories. These studies motivate keeping acoustic representation fixed when comparing template-score implementations: changing numerical arithmetic alone should not be credited with resolving interference or recovering information discarded by octave folding.

Learned pitch-class representations further illustrate why a feature's training target matters. Korzeniowski and Widmer [C5] trained a deep chroma extractor using pitch-class targets derived from chord annotations and contextual spectral input. Weiß et al. [C6] instead trained transcription-like pitch-class estimators from aligned scores and audio recordings of classical music. In their downstream chord experiments, learned features approached score-derived pitch-class features, while features constructed directly from chord annotations performed substantially better. The distinction is relevant to a template-based system: estimating the pitch classes present in a performance and determining which classes belong to its harmonic description are different objectives. This evidence concerns the datasets and models evaluated in those papers; it does not establish that acoustic estimation is solved for other genres. Our project therefore uses a transparent, fixed front end and treats the selected feature representation as a controlled design choice.

Temporal processing and evaluation require similarly explicit choices. Papadopoulos and Peeters [C7] jointly estimated chords and downbeats using a probabilistic model with beat-related observations, demonstrating the role of temporal and metrical information under a restricted chord vocabulary. Humphrey and Bello [C8] examined how vocabulary, reference annotations, and differing interpretations affect chord-estimation results. For this course project, the output vocabulary is limited to the twelve major and twelve minor triads plus a no-chord label. Evaluation must specify how richer annotations are reduced and which intervals are scoreable, and must distinguish correctly labeled duration from boundary behavior. Direct arithmetic, FFT-based correlation, and finite-field NTT correlation will receive the same quantized chroma vectors and templates. Their score agreement is a numerical implementation question; chord accuracy and the effects of quantization remain separate measurements. A shared temporal postprocessor can support coherent output without confounding the arithmetic comparison.

## Priority references

### C1 — McVicar et al. (2014)

Matt McVicar, Raúl Santos-Rodríguez, Yizhao Ni, and Tijl De Bie. **“Automatic Chord Estimation from Audio: A Review of the State of the Art.”** *IEEE/ACM Transactions on Audio, Speech, and Language Processing*, **22**(2), 556–575, 2014. DOI: [10.1109/TASLP.2013.2294580](https://doi.org/10.1109/TASLP.2013.2294580).

- Role: overall task, chroma/chord/temporal pipeline, evaluation vocabulary.
- Six-item audit and reading depth: [F1](foundational_audit.md#f1--mcvicar-et-al-2014), especially §§I, II-F/G, IV, V-A–D and conclusion.
- [Local paper](../papers/McVicar_et_al_2014_Automatic_Chord_Estimation_from_Audio_A_Review.pdf); saved metadata: `../papers/McVicar_et_al_2014_crossref_metadata.json`.

### C2 — Pauwels et al. (2019)

Johan Pauwels, Ken O’Hanlon, Emilia Gómez, and Mark B. Sandler. **“20 Years of Automatic Chord Recognition from Audio.”** In *Proceedings of the 20th International Society for Music Information Retrieval Conference (ISMIR)*, 54–63, 2019. DOI: [10.5281/zenodo.3527739](https://doi.org/10.5281/zenodo.3527739). [Official full text](https://archives.ismir.net/ismir2019/paper/000004.pdf).

- Role: template/chroma history and distinctions among feature, temporal, and vocabulary questions. Historical synthesis, not evidence that all 2019 limitations remain unsolved today.
- Six-item audit: [F3](foundational_audit.md#f3--pauwels-et-al-2019); actual reading §§1–9, PDF pp.1–6. §1 directly describes binary-template matching; §2 describes pitch folding.
- [Local paper](../papers/Pauwels_et_al_2019_20_Years_of_Automatic_Chord_Recognition_from_Audio.pdf).

### C3 — Müller, Ewert, and Kreuzer (2009)

Meinard Müller, Sebastian Ewert, and Sebastian Kreuzer. **“Making Chroma Features More Robust to Timbre Changes.”** In *2009 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)*, 1877–1880, 2009. DOI: [10.1109/ICASSP.2009.4959974](https://doi.org/10.1109/ICASSP.2009.4959974). [Author full text](https://sebewert.github.io/publications_pdf/2009_MuellerEwertKreuzer_ChromaFeaturesRobust_ICASSP.pdf).

- Page-range verification: the [Crossref record for this exact DOI](https://api.crossref.org/works/10.1109/ICASSP.2009.4959974) reports `page: 1877-1880`, with matching title and authors. The four-page local author manuscript was also rechecked; its extracted text does not supply proceedings page numbers. The citation therefore uses the DOI record, correcting the earlier erroneous range.

- Role: timbral effects and a transform-based chroma construction; its output evaluation is audio matching, so do not cite it as a measured chord-recognition gain.
- Six-item audit: [R1](representation_audit.md#r1--müller-ewert--kreuzer-2009), §§1–5 and Tables 1–2.
- [Local paper](papers/Mueller_Ewert_Kreuzer_2009_Timbre_Robust_Chroma.pdf).

### C4 — Mauch and Dixon (2010)

Matthias Mauch and Simon Dixon. **“Approximate Note Transcription for the Improved Identification of Difficult Chords.”** In *Proceedings of the 11th International Society for Music Information Retrieval Conference (ISMIR)*, 135–140, 2010. [Author full text](https://webspace.eecs.qmul.ac.uk/s.e.dixon/pub/2010/Mauch-Dixon-ISMIR-2010.pdf). DOI not verified; the author-hosted PDF is the verified source.

- Role: harmonic interference, approximate transcription, NNLS chroma and bass information. Avoid assigning the entire difference from an older full system to NNLS alone.
- Six-item audit: [R2](representation_audit.md#r2--mauch--dixon-2010), §§1–5, Table 1 and Figure 3; the latter includes class-specific regressions.
- [Local paper](papers/Mauch_Dixon_2010_NNLS_Chroma.pdf).

### C5 — Korzeniowski and Widmer (2016)

Filip Korzeniowski and Gerhard Widmer. **“Feature Learning for Chord Recognition: The Deep Chroma Extractor.”** In *Proceedings of the 17th International Society for Music Information Retrieval Conference (ISMIR)*, 37–43, 2016. [Author manuscript, arXiv:1612.05065v1](https://arxiv.org/abs/1612.05065v1). Preprint DOI: [10.48550/arXiv.1612.05065](https://doi.org/10.48550/arXiv.1612.05065); this identifies the arXiv record, not a distinct conference DOI.

- Role: context-aware, chord-targeted learned chroma. §4.3 explicitly derives training targets from chord labels; §5 evaluates the selected vocabulary.
- Six-item audit: [R3](representation_audit.md#r3--korzeniowski--widmer-2016), §§1–7, Table 1, figures and corresponding discussion.
- [Local paper](papers/Korzeniowski_Widmer_2016_Deep_Chroma.pdf).

### C6 — Weiß et al. (2021)

Christof Weiß, Johannes Zeitler, Tim Zunner, Florian Schuberth, and Meinard Müller. **“Learning Pitch-Class Representations from Score–Audio Pairs of Classical Music.”** In *Proceedings of the 22nd International Society for Music Information Retrieval Conference (ISMIR)*, 746–753, 2021. DOI: [10.5281/zenodo.5624549](https://doi.org/10.5281/zenodo.5624549). [Institutional full text](https://www.audiolabs-erlangen.de/content/05_fau/professor/00_mueller/03_publications/2021_WeissZZSM_DeepChromaChord_ISMIR.pdf).

- Role: distinguish score-oriented pitch-class estimation from chord-oriented targets. §5/Figures 5–7 and §6 directly support the second Related Work paragraph; those passages were rechecked for this packet.
- Six-item audit: [R4](representation_audit.md#r4--weiß-et-al-2021), §§1–6, Tables 1–2, Figures 3–7. Do not generalize the classical-music comparison to all recordings.
- [Local paper](papers/Weiss_et_al_2021_Pitch_Class_Representations.pdf).

### C7 — Papadopoulos and Peeters (2011)

Hélène Papadopoulos and Geoffroy Peeters. **“Joint Estimation of Chords and Downbeats From an Audio Signal.”** *IEEE Transactions on Audio, Speech, and Language Processing*, **19**(1), 138–152, 2011. DOI: [10.1109/TASL.2010.2045236](https://doi.org/10.1109/TASL.2010.2045236). [HAL author-manuscript record](https://hal.science/hal-00525172v2).

- Role: temporal/metre modeling and boundary evaluation. Cite the journal year **2011**; “2010” in the DOI/early-manuscript context is not the journal volume year.
- Six-item audit: [F2](foundational_audit.md#f2--papadopoulos--peeters-2011), §§III–VII, local PDF pp.4–16 including the HAL cover. The restricted alphabet and grid are method choices, not necessary properties of all harmony.
- [Local paper](../papers/Papadopoulos_Peeters_2011_Joint_Estimation_of_Chords_and_Downbeats.pdf); saved metadata: `../papers/Papadopoulos_Peeters_2011_crossref_metadata.json`.

### C8 — Humphrey and Bello (2015)

Eric J. Humphrey and Juan Pablo Bello. **“Four Timely Insights on Automatic Chord Estimation.”** In *Proceedings of the 16th International Society for Music Information Retrieval Conference (ISMIR)*, 673–679, 2015. [Official full text](https://archives.ismir.net/ismir2015/paper/000294.pdf). DOI not verified.

- Role: reference dependence, evaluation vocabulary and differences between instantaneous sound recognition and structural transcription. Relevant passages are §§2.1–2.2, 4.3–4.4.
- Six-item audit: [P1](data_evaluation_audit.md#p1--humphrey--bello-2015), §§1–5, Tables 1–3 and interpretation of Figures 1–2. Cases of disagreement do not establish a universal accuracy ceiling.
- [Local paper](papers/Humphrey_Bello_2015_Four_Timely_Insights.pdf).

## Optional references

### C9 — Ueda et al. (2010): especially relevant if discussing prior Fourier-chroma work

Yushi Ueda, Yuki Uchiyama, Takuya Nishimoto, Nobutaka Ono, and Shigeki Sagayama. **“HMM-Based Approach for Automatic Chord Detection Using Refined Acoustic Features.”** In *2010 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)*, 5518–5521, 2010. DOI: [10.1109/ICASSP.2010.5495218](https://doi.org/10.1109/ICASSP.2010.5495218).

- Six-item audit: [A2](acoustics_rtm_audit.md#a2-ueda-et-al-2010hpss-与-fourier-chroma), §§2–5 and Tables 1–3. The audit used author-uploaded full text; a local PDF was not obtained.
- It studies Fourier-transformed chroma with statistical chord models. It does **not** evaluate finite-field NTT correlation. Its full-/diagonal-covariance comparison can explain why changing coordinates may matter to a restricted statistical model while not adding information.
- Suggested extra sentence, if space permits: “Ueda et al. [C9] also investigated Fourier-transformed chroma for statistical chord modeling; our comparison instead concerns alternative arithmetic implementations of the same quantized template correlation.”

### C10 — Korzeniowski and Widmer (2018): if the temporal extension needs a further citation

Filip Korzeniowski and Gerhard Widmer. **“Improved Chord Recognition by Combining Duration and Harmonic Language Models.”** In *Proceedings of the 19th International Society for Music Information Retrieval Conference (ISMIR)*, 10–17, 2018. [Official full text](https://archives.ismir.net/ismir2018/paper/000300.pdf); actual audited version: [arXiv:1808.05335v1](https://arxiv.org/abs/1808.05335v1). Preprint DOI: [10.48550/arXiv.1808.05335](https://doi.org/10.48550/arXiv.1808.05335).

- Six-item audit: [T2](temporal_vocabulary_audit.md#t2分离持续时间与和弦语言模型2018), §§2–5, Tables 1–3; [local paper](papers/Korzeniowski_Widmer_2018_Duration_Harmonic_Language_arxiv_v1.pdf).
- This supports the distinction between duration and event-level transitions. It is not required to implement such a neural model for this course project; a common simple postprocessor is sufficient for the arithmetic comparison.

## Claim and scope checks for the README

| Proposed statement | Checked support | Wording boundary |
|---|---|---|
| Chroma/template matching is an established baseline | C1 review sections; C2 §1 | Cite the reviews as synthesis; do not imply the original 1999 paper was newly audited |
| Timbre and harmonic interference influence chroma | C3 §§1–5; C4 §§1–5 | C3 evaluates matching; C4 evaluates chords. Neither tests NTT |
| Chord-derived and score-derived learning targets differ | C5 §4.3; C6 §5/Fig.7 and §6, rechecked locally | Keep the performance inference within the studied datasets |
| Temporal processing and vocabulary affect evaluation | C7 §§III–VII; C8 §§2,4 | Do not interpret low boundary error as full chord-label correctness |
| The proposed backends should agree on the same quantized inputs | Project numerical specification, separately proved/tested | This is a project requirement, not a result established by these audio papers |
| NTT improves acoustic recognition or is faster | Unsupported by this source packet | Do not make either claim; measure quantization effects and total costs separately |

For each substantive source, the linked audit records inputs, permitted operations, outputs, error definitions/guarantees, total cost, and failure conditions with actual reading depth. This packet does not reproduce an additional empirical comparison or silently upgrade an unverified DOI.
