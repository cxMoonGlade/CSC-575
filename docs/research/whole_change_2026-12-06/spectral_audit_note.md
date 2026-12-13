# Spectral audit of recordings 4013 and 4028

The sampled spectra of recording 4013 followed pairs of reference intervals. This pattern appeared in both phone and pickup audio and remained visible without chord templates. It makes the correspondence between reference labels and sounding content a concrete issue for human review before interpreting the failed excursion rule.

We retained every reference interval: 24 in recording 4013 and 12 in recording 4028, each in both channels, giving 72 windows. Each window covered the central second, or the full interval if shorter. All 72 windows and their FFT support remained within their reference intervals. The fixed analysis used 22,050 Hz audio, an 8,192-sample Hann FFT with hop 512, and 60 CQT bins from MIDI 36 to 95. Existing projection features were reused. No labels, predictions or frozen files were changed.

In 4013, the reference sequence was `[A, E, D, E]` repeated six times. Descriptive triad ranks from both raw FFT pitch-class sums and projection gave `[A, A, E, E, D, D, E, E]` repeated three times in both channels. CQT gave the same roots, with some major/minor ambiguity. Raw peaks supported recurring A–C♯–E, E–G♯–B and D–F♯–A families; these are spectral components, not independently adjudicated chord labels.

To quantify this pattern without template labels, we compared cosine similarity within fixed pairs `(0,1), (2,3), …, (22,23)` against the intervening adjacent pairs `(1,2), (3,4), …, (21,22)`. The pairing was specified after inspecting the full sequence, so these are descriptive results. Each row summarizes 12 within-pair and 11 between-pair comparisons.

| Representation | Channel | Mean within pairs | Mean between pairs |
| --- | --- | ---: | ---: |
| Raw FFT magnitude, 65–2,095 Hz | Phone | 0.9376 | 0.3220 |
| Raw FFT magnitude, 65–2,095 Hz | Pickup | 0.9444 | 0.2531 |
| CQT, 60 note bins | Phone | 0.9448 | 0.4914 |
| CQT, 60 note bins | Pickup | 0.9509 | 0.4955 |
| Projection, 12 pitch classes | Phone | 0.9871 | 0.3868 |
| Projection, 12 pitch classes | Pickup | 0.9858 | 0.3583 |

For every row, the smallest within-pair similarity exceeded the largest between-pair similarity. These overlapping comparisons and paired channels are not independent samples. They establish a pattern among the sampled windows, without locating all acoustic transitions.

A constant transposition does not reconcile the descriptive 4013 labels: root differences were 0, 2, 5 and 10 semitones. A fixed label permutation also fails because the same reference label corresponds to different descriptive labels. No single time offset places all sampled windows inside reference intervals carrying their descriptive labels. These exclusions are conditional on those descriptions being correct. The paired pattern is consistent with a discrepancy in chord progression rate or annotation semantics; it does not establish either explanation or validate a time rescaling.

Recording 4028 was less clear. The F/Am and C/Cm template ambiguities varied by representation, while the original F–C–F case also showed contradictory pitch content in raw spectra from both channels. Representation error, harmonic ambiguity and differences between intended and sounding chord labels remain unresolved. Human listening and annotation-source review are pending; this audit supplies no automatic correction or new selector.

The scope was these two already exposed recordings. We inspected the complete descriptive sequences and CQT heatmaps, the original six 4028 case spectra, and detailed raw peaks for the first eight 4013 phone intervals. All 72 peak and candidate harmonic-family tables are retained. No unused recordings were opened, and no new neural inference was run.

Sources: [fixed audit code](spectral_interval_audit.py), [pair comparison code](spectral_pair_similarity.py), [all interval data and input hashes](../../../results/whole_change/spectral_interval_audit/inspection.json), [all pair comparisons](../../../results/whole_change/spectral_interval_audit/pair_similarity.json), [CQT figure](../../../results/whole_change/spectral_interval_audit/cqt_windows.png), and [4028 case spectra](../../../results/whole_change/spectral_case/spectra.png). Reference and prediction CSV paths, audio files, feature archives and source hashes are recorded in the linked JSON files; all recorded input and source hashes matched at this audit.
