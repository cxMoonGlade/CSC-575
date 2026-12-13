# Identity evidence within fixed neural runs

For an eligible original neural A–B–A, the third-state branch has projection argmax labels A–C–A, where C differs from A and B. These are means over the **original neural runs**. They supply harmonic contrast across those intervals; projection has not independently located their boundary times.

The common lowest-index tie rule gives a strict directional contrast. Write x_j=P_j(C)−P_j(A) for the left, middle and right run means. Anchor argmax A implies x_L,x_R≤0; middle argmax C implies x_M≥0. Strictness follows in both possible index orders:

- If index(C)>index(A), C can win in the middle only when P_M(C)>P_M(A). Hence x_M>0≥x_L,x_R.
- If index(C)<index(A), A can win on either anchor only when P_L(A)>P_L(C) and P_R(A)>P_R(C). Hence x_M≥0>x_L,x_R.

Thus x_M exceeds both flank contrasts. This deduction concerns the stored run means and their deterministic argmax. It provides no uniform numerical margin, including no guarantee that either difference exceeds 10⁻¹².

The inference adds no selection condition. It explains how an existing projection alternative could resolve the neural middle identity while keeping its proposed times. It does not establish that C is correct: in `slow_classical_3`, projection favoured B minor while the reference throughout the middle was G major. [Fixed evidence audit](../../../results/whole_change/anchored_boundary_evidence_audit.json)
