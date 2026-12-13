# Retaining a third chord hypothesis

6 December 2026. This protocol fixes one mechanism candidate and one explanatory control before their complete outputs are computed. It continues the failed anchored-deletion study; it does not replace its protocol or losses.

## Reason for the change

The previous method treated evidence against a neural middle chord B as evidence for deleting it in favour of the surrounding A. The complete 24-class scores expose a missing alternative. In one constructed G–Gm–G clip, the neural middle was Em but projection favoured Gm. Two IDMT episodes similarly had neural Dm and projection Bm at annotated D–Bm boundaries. Deletion removed four timing-only matches across these cases even though the original labelled-match gate passed. Of all 26 selected episodes, four had a third projection top class and 22 had A. The fourth third-class episode favoured Bm where the reference was G: top rank is evidence, not a correctness certificate. [Boundary audit](../../../results/whole_change/anchored_boundary_evidence_audit.json)

Three further lost boundaries in Klangio 4013 had middle top class A. The action below remains deletion there. Reference/acoustic consistency is unresolved, and neither their labels nor their recorded losses will be changed. This candidate addresses the omitted third identity; it does not claim to resolve all observed failures.

The protected object becomes the set of change times. Keeping those times available permits identity repair while preventing extra temporal changes; preserving every ordered chord pair was a stronger implementation restriction than this temporal property requires.

## Fixed prediction and control

Use exactly the original runs, duration-weighted 24-class projection vectors and eligibility predicate from the [anchored protocol](anchored_excursion_protocol.md). Eligibility requires an original A–B–A, exact projection argmax A on both anchors, and a middle B-minus-A contrast below both anchor contrasts by more than 10⁻¹². Keep the original label order for ties, FFT, tuning, event cells, last-cell extension and initial N interval.

For every eligible original middle, set C to its full 24-class projection argmax. The research method, `full_state_relabel`, replaces its entire middle label with C. This 24-class decision applies only to middles selected by the original A–B predicate; it is not general sequence inference. If C=A, merge the three runs. Otherwise retain both original boundary times and assign C between them. All decisions use original runs once, with no iteration, new cutoff, weighting or parameter search.

The fixed control, `third_state_veto`, performs the same deletion when C=A. When C is a third chord, it keeps the original B and its boundaries. This control tests whether any additional recognition benefit comes from assigning C rather than merely declining deletion. It is not an alternative to select from the results.

## What is guaranteed

The original eligibility proof gives P_M(A)>P_M(B), so C cannot be B. Eligible centres are nonadjacent and can share only unchanged A anchors. Each C=A edit removes its two original boundary times; a third-C edit retains both. Thus both new outputs have the same boundary-time set, a subset of the joint model's set. Stable-interior switch counts and maximum timing-only match counts cannot increase. With S deletions, exactly 2S original boundary times disappear.

Third-C relabelling changes ordered chord transitions at retained times. It may create incorrect label transitions or lose formerly correct labelled matches. Neither method guarantees correct duration, either type of recall, or retention of each matched reference identity. Averaging a run also does not establish a constant acoustic chord within it, and the method cannot recover missing neural boundaries or repair a wrong anchor spanning a real change.

## Exposed-data test

Freeze code, tests and the existing evidence and references for all 912 audio instances: 80 Klangio channel files, 704 constructed clips and 128 IDMT files. Reuse their saved acoustic arrays. Compare both fixed outputs with the joint model and retain the existing projection, relative-decoder and anchored-deletion results. No new audio or confirmation prediction is part of this test.

Report the 40-performance Klangio pool and its four original strata, constructions, and IDMT separately. Retain all 13 zero-support IDMT files and group its tempi within 64 pieces. Decisions and complete outputs precede reference evaluation. Save both branches' full score vectors, deleted times, relabelled transitions and per-file effects, including empty and mixed-error cases.

Evaluate correct duration, stable-interior switches, labelled matches and timing-only matches at the unchanged 100-ms tolerance. Trace each original matched reference identity within its file for both matching definitions; new matches cannot offset lost identities. Use the inherited 10⁻⁹-second numerical tolerance for correct duration. The combined goal requires fewer stable switches, preserved pooled correct duration, and no lost identity of either kind. Constructions additionally require correct duration preservation in every clip. Known Klangio failures remain failures under these stronger endpoints; there is no automatic confirmation gate or promotion from this mechanism test.

The two new outputs must have identical timing-only results. Their difference in labelled outcomes isolates the identity action. A wrong C that lowers correct duration or loses a labelled identity refutes the sufficiency of top-rank replacement in that case. A C=A deletion that loses a timing identity refutes the sufficiency of agreement for identifying false excursions. These findings will be recorded without revising the rule.

## Cost and next evidence

Run scoring remains O(NK) time and worst-case O(NK) diagnostic storage for N events and K classes. The existing implementation already computes middle argmax; the new action adds no acoustic extraction. Record cached decoder and experiment costs as such. Full use still requires neural inference and projection extraction, including global tuning and offline right-anchor evidence.

No fresh set is selected here. Independent recordings could test the added inference, but cannot cancel these historical failures. Any later confirmation must freeze its material, both identity and timing endpoints, and full pipeline cost before inference. All work remains local.
