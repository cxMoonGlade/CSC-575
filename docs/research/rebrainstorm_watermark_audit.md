# Re-brainstorm audit: parked watermark alternative

Date: 2026-10-23. Status: **parked**. The user selected chord recognition and explicitly allowed finite fields to be dropped. This document preserves the bounded reading already completed; it is not a project recommendation or a replacement README.

## Independent first-round candidates

1. Chord recognition with multiple Fourier window lengths: test whether stable passages and chord transitions require different resolution choices. Compare against tuned CQT and fixed multiwindow fusion; no claim of beating the time–frequency tradeoff.
2. Harmonic suppression before chroma: model note activations and their partials, comparing a convolution-structured Fourier solver against existing NNLS chroma. The shared harmonic kernel is a substantive model assumption, especially weak for mixed instruments; it must not be introduced merely to enable an FFT.
3. Outside DP4: frequency-domain music watermarking with finite-field error correction. Here the finite field operates on embedded message symbols, while Fourier transforms operate on the host audio. This has a causal role in message recovery but does not solve passive chord recognition. This candidate is now parked.

## Primary paper read

Ramin Almasi and Hooman Nikmehr, *A High-Payload Audio Watermarking Scheme for Real-Time Applications*, Journal of Computing and Security, 2(2), 119–127. The issue header says April 2015; the article history says published online 8 May 2016. Retain this discrepancy rather than silently choosing a date. DOI: not verified.

[University repository PDF](https://digital.library.adelaide.edu.au/server/api/core/bitstreams/cb1c7638-e8cd-49c5-be23-9f2b76595ab4/content). Local PDF: [Almasi_Nikmehr_2015_High_Payload_Watermark.pdf](papers/Almasi_Nikmehr_2015_High_Payload_Watermark.pdf); extracted text beside it. 613,694 bytes; SHA-256 `98e47949986bf3c10fb02d42e2c599d05b87445b081be98530f057aff23d044c`.

Reading depth: all main-text sections 1–4 and extracted tables read; reference list skimmed. Diagrams were not visually audited. No supplementary material inspected.

| Audit item | Reading and location |
|---|---|
| Input | Normalized audio, payload and shared embedding/synchronization parameters (§2, pp.121–123). |
| Allowed operations | Time-domain synchronization modifications; block FFT, magnitude sorting/modification, conjugate updates and inverse FFT (§2.1–2.2). |
| Output | Modified audio and an extracted bit string (§2.4). |
| Error/guarantees | BER, SNR and estimated ODG; empirical robustness, no general acoustic recovery guarantee (§3). |
| Total cost | Synchronization scan, transforms, sorting, insertion/extraction and coding. Tables 9–11 time components; full coded pipeline cost is not established. |
| Failure conditions | Distortion and symbol errors remain. Tested attacks include compression, noise, filtering and resampling; arbitrary deletion/time-warp recovery is not established. |

Evidence distinction: the author includes RS(255,249) in the payload calculation (p.124), but explicitly evaluates attacks **without ECC** (p.124). Thus its attack tables do not measure RS benefit. The reported component speeds do not establish modern full-pipeline speed. These are scope limitations of the evidence, not a claim that the method cannot work. Secret parameters and a detectable watermark also do not by themselves establish cryptographic authenticity; that broader author wording is not adopted here.

## What a fair project would have tested (own design, not a paper result)

Input: a fixed-length message and real music clips; output: the recovered message or explicit failure after specified signal processing. A common STFT-domain embedder would feed uncoded, repetition-code and RS-code alternatives. GF(256) arithmetic applies to message bytes, never to the waveform samples.

The central comparison must hold fixed the useful payload, clip duration, allowable time/frequency positions, synchronization overhead and total perturbation budget. Repetition is a serious baseline: compare complete-message success at equal code rate where possible, and expose the rate–distortion–recovery curve where not. An uncoded baseline may redistribute the available energy instead of being artificially restricted to a smaller budget. Report embedding strength, total energy, peak change and an appropriate audio-quality measure; a large SNR alone is not a proof of inaudibility.

For an RS(n,k) code with correct framing, the usual unique-decoding condition is `2e + v <= n - k`, where e counts erroneous symbols and v counts located erasures. This is a discrete decoder condition, not a bound on MP3 bitrate, waveform distortion or arbitrary missing audio. Message checksums detect some decoding failures but do not turn the watermark into a signature.

Keep these experimental conditions separate:

- Compression with known codec-delay compensation: isolates bit/symbol corruption.
- Muting an interval without changing the timeline: creates a localized corruption burst.
- Trimming the beginning: tests unknown timing offset and synchronization acquisition.
- Removing an interior interval: shifts later symbols and requires reacquisition; this is not the same as an RS erasure with a known position.
- Time stretching or varying resampling: changes the timing map and is beyond the proposed minimum scope.

Measure both synchronized-oracle recovery and complete blind recovery so a failed synchronization stage is not credited to, or blamed on, the outer code. Include synchronization scanning, FFT/ISTFT, extraction, interleaving and decoding in end-to-end cost. Codec execution is a separate channel cost. No GPU requirement or large artificial workload is needed.

## Review of the ordinary repeated-section alternative

The primary reference is Mauch, Noland and Dixon (2009), *Using Musical Structure to Enhance Automatic Chord Transcription*, ISMIR, pp.231–236: [conference PDF](https://archives.ismir.net/ismir2009/paper/000076.pdf). Read §§1, 3–7 and Table 1; related work and references skimmed. Figures were read through surrounding text, not visually audited.

| Audit item | Reading and location |
|---|---|
| Input | Music audio; manual or estimated beats/segments (§3). |
| Operations | Beat chroma, self-similarity, repetition extraction, elementwise mean across matching sections, chord decoding (§3). |
| Output | Timed chord labels shared across repeated section instances. |
| Error/guarantees | Duration overlap on 125 Beatles songs; empirical gains, no per-song guarantee (§5). |
| Total cost | Feature/beat extraction, pairwise comparison, segment search and decoding; end-to-end runtime unknown. |
| Failures | Equal beat lengths required; genuine harmonic variation and beat errors can propagate a wrong chord (§3.1, §4). |

**Own assessment:** this is worthwhile as a six-week chord-recognition project if the question is when to share evidence and when to preserve variation. Compare no sharing, ordinary averaging, robust averaging and confidence-gated sharing using the same decoder and detected matches. Measure corrected errors and newly introduced errors, especially genuine changed endings. The basic averaging mechanism is already demonstrated by the paper, and a novel or faster Fourier/finite-field mechanism is not required. Direct pairwise recurrence is the honest starting baseline; do not insert a transform solely to claim a mathematical ingredient.

## Search provenance

Search date 2026-10-23. Representative queries: `audio watermarking Reed-Solomon pdf Fourier`; `A High-Payload Audio Watermarking Scheme for Real-Time Applications pdf`; `automatic chord recognition repetitive structure Mauch`. The 2011 *Audio Watermarking with Error Correction* search candidate uses Hamming codes according to publisher search text and was not read in full; the 2026 asymmetric-phase candidate was metadata-only. Neither is used as substantive evidence here. Further watermark searches stopped after the user chose chord recognition.
