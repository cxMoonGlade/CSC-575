# Local pair targets do not always define a consistent event path

The inherited local evaluation targets cannot all serve as exact supervision for one event-label path. Adjacent edges share an event node: the right label required by the first target must equal the left label required by the next. The [compatibility inventory](../../../results/whole_change/reference_path_feasibility/report.json) found 333 nodes where these requirements conflict, spanning 85 recordings and 38 source groups.

Klangio contributed 12 conflicting nodes and IDMT 321. Across datasets, 321 conflicts joined two stable-interior edge targets. The inventory retained all 418 recordings, 145 source groups and 26 zero-reference files; unknown targets imposed no equality constraint.

These targets were constructed for local edge evaluation. Their incompatibility as simultaneous path constraints does not show that the original reference annotations are wrong or that sequence models cannot work. It identifies a restriction on using this particular target inventory unchanged as exact path supervision.

The [producer run](../../../results/whole_change/reference_path_feasibility/run.json) and [independent review](../../../results/whole_change/reference_path_feasibility_review/run.json) agreed on the conflicts. They performed no fitting, target repair or path construction. Recorded process time was 1.11 seconds for the inventory and 0.77 seconds for review, totalling 1.88 seconds; inherited extraction and scoring costs are excluded.
