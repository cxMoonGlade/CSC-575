# Destinations of original changes in frozen sequence outputs

Prospective ledger; execution status is recorded with outputs.

Account for both [audited sequence outputs](structured_sequence_result_note.md) across 418 recordings, 145 groups, 38,567 native cells and 38,149 native edges. Save all old/new cell labels and edge fates before reference attachment.

Classify each native edge as stay→stay, stay→change, change→stay, change→change with the same ordered pair, or change→change with a replaced pair. Record the N-prefix edge separately only when the first event time is positive. It may contribute timing/stable counts; no prefix edge is fabricated at time zero.

Then track every originally matched labelled/timing reference identity independently: retained at the same time, retained at another time, or lost. Preserve each original slot's new reference assignment and every new-only match, using saved traces without rematching. References unmatched in both outputs remain in reference-count denominators; this is not an inventory of all reference identities.

Cell accounting captures constant-region relabelling. For each cell, subtract saved target seconds under its original label from those under its new label. Their sum must reproduce the saved correct-duration delta within absolute1e−9 (rtol=0). Prefix delta is zero because all methods retain N. Do not charge cell losses separately to both adjacent edges.

Retain 26 zero-reference files, unchanged/internal, stable-switch, other-unmatched and newly changing controls, and null fields. Positive-cell blocks and full support are distinct descriptive geometry, not reset-causality evidence. No fitting, decoding, target repair, threshold or metric optimization occurs. Record new loading/hash/join/output costs separately from inherited extraction and scoring.
