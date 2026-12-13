# Feasibility of targets for isolated whole-run deletion

Prospective protocol, fixed before completion of the missing action outcomes.

Determine whether a duration-only proxy differs from complete action protection, and whether both preserved-beneficial and harmful actions have support across source groups. This inventory supplies reference-labelled targets, not a prediction-time selector or evidence that usable complementarity has been established.

Use all 1,955 natural A–B–A triples from the [fixed anchor inventory](overlap_anchor_protocol.md): 860 Klangio and 1,095 IDMT opportunities across 418 exposed recordings and 145 source groups. Retain all zero-support recordings, including the 26 with no reference support, and leave the 4013 annotations unchanged. Bind the existing E/P observations, original paths/times, references, implementation and tests before scoring. No features, models, fits, predictive thresholds or data are added.

For each triple, relabel only the middle run's original B events as the shared flank label A, then merge equal neighbours. Always start from original E, preserving its event times, duration and initial N prefix. Each action is applied alone. Score complete outputs with the original central reference matcher and inherited 0.1-second matching/stable margins. Retain correct-duration and stable-switch deltas and complete labelled/timing old, new, lost and reassigned reference identities.

An isolated strong target requires Δcorrect≥−1e−9 seconds, no lost original identity of either type, and Δstable<0. Store `isolated_strong_criterion` for this conjunction, `preservation_failure` for Δcorrect<−1e−9 or any original identity loss, and `remaining_neutral` otherwise. Separately report duration gain (>1e−9) with identity loss, and nonloss duration plus fewer stable switches with identity loss. A duration gain cannot compensate for a lost change.

Reuse the 922 complete, matching-definition outcomes already stored in [exposed](../../../results/whole_change/anchored_independent_audit_v2/exposed.json) and [IDMT](../../../results/whole_change/anchored_independent_audit_v2/idmt.json) audits: 397 Klangio and 525 IDMT. Calculate only the 1,033 missing outcomes in the producer. Require exact record/run geometry and identity traces; compare continuous seconds with rtol=0, atol=1e−9. Stop on inconsistency. An independent audit reconstructs and scores all 1,955 actions, including reused cases.

Summarize middle events by P argmax=A/B/other, mixed-cell support and inherited n14 original-B/P-argmax target mass. Agreement and zero-support pairs, including both-wrong cases, provide no binary supervision. This eventwise choice does not encode whole-run B→A identity preservation.

Save every case and dataset/source-group coverage. Group by n17 eligibility, verifying equality with old selected flags; preserve full-state operations separately, without changing B→A targets. For each held-out source group, count remaining same-dataset groups supporting each non-neutral target and flag absent classes, including groups without ABA. Shared sources and anchors are not independent replicates. Retain the 498 adjacent-centre pairs only as a conflict inventory. Never compose actions or infer joint safety by adding isolated outcomes.

Record stage wall times and storage, with nested loading, hashing and scoring where measured; keep inherited extraction and previous scoring separate. Target coverage cannot establish prediction-time complementarity or a method improvement.
