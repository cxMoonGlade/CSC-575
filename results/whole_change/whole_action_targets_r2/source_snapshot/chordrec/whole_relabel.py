"""Act on fixed anchored excursions using their full projection label."""
from __future__ import annotations

import numpy as np

from .whole_decode import CHORD_LABELS, anchored_excursion_path


def full_state_excursion_path(times, neural_scores, projection_scores, duration, *, action="relabel"):
    """Return an event path and original-run evidence for one fixed action.

    Eligibility, duration-weighted projection means and exact argmax ties
    come unchanged from anchored_excursion_path. For each eligible A-B-A,
    C is the middle run's projection argmax. Both actions delete B when
    C=A. Otherwise, relabel replaces B with C, while veto_only retains B.
    All decisions use the original runs in one pass; anchors stay unchanged.

    The two actions have identical change-time sets, contained in the
    original set. Relabelling can replace ordered label transitions at
    retained times. Neither action guarantees correct labels or preservation
    of true changes. Initial N and empty-event semantics use path_intervals.
    No reference labels are accepted or used.
    """
    if action not in ("relabel", "veto_only"):
        raise ValueError("action must be 'relabel' or 'veto_only'")
    _, original = anchored_excursion_path(times, neural_scores, projection_scores, duration)
    path = np.asarray(original["original_path"], dtype=int).copy()
    evidence = {key: value for key, value in original.items()
                if key not in ("aba_rows", "selected_run_indices")}
    evidence.update(schema="whole_relabel_v1", action=action, aba_rows=[],
                    eligible_run_indices=[], deleted_run_indices=[],
                    relabelled_run_indices=[], vetoed_run_indices=[])

    for source in original["aba_rows"]:
        row = {key: value for key, value in source.items() if key != "selected"}
        index = row["run_index"]
        middle = original["runs"][index]
        c = middle["projection_top1_state"]
        eligible = source["selected"]
        operation, output = "ineligible", row["b_state"]
        if eligible:
            evidence["eligible_run_indices"].append(index)
            if c == row["a_state"]:
                operation, output = "delete", c
                evidence["deleted_run_indices"].append(index)
            elif action == "relabel":
                operation, output = "relabel", c
                evidence["relabelled_run_indices"].append(index)
            else:
                operation = "veto"
                evidence["vetoed_run_indices"].append(index)
            path[middle["event_start"]:middle["event_end_exclusive"]] = output
        row.update(eligible=eligible, middle_projection_top1_state=c,
                   middle_projection_top1_label=CHORD_LABELS[c],
                   output_state=output, output_label=CHORD_LABELS[output],
                   operation=operation, deleted=operation == "delete",
                   relabelled=operation == "relabel", vetoed=operation == "veto")
        evidence["aba_rows"].append(row)
    return path, evidence
