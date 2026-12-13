"""Check that display selection includes losses and does not use local correctness."""

from chordrec.strum_presentation import disagreement_window, select_cases, select_joint_case


def _rows(deltas):
    base = [{"recording": f"r{i}", "channel": "phone", "method": "projection_viterbi",
             "duration_accuracy": 0.8} for i in range(len(deltas))]
    hybrid = [dict(row, method="joint_calibrated", duration_accuracy=0.8 + change)
              for row, change in zip(base, deltas)]
    return base, hybrid


def test_selection_includes_a_regression_from_the_full_pool():
    cases = select_cases(*_rows([0.12, -0.15, 0.02, 0.03, 0.08]))
    assert [r["recording"] for r in cases] == ["r0", "r3", "r1"]
    assert cases[-1]["delta_accuracy"] < 0


def test_tied_results_still_select_distinct_examples():
    cases = select_cases(*_rows([0, 0, 0, 0]))
    assert len({r["id"] for r in cases}) == 3


def test_joint_comparison_selects_the_largest_loss_across_all_files():
    baseline, hybrid = _rows([0.1, 0.01, -0.02])
    baseline.extend(dict(row, method="joint_model", duration_accuracy=accuracy)
                    for row, accuracy in zip(list(baseline), [0.91, 0.99, 0.79]))
    selected = select_joint_case(baseline, hybrid)
    assert selected["recording"] == "r1"
    assert selected["comparison_method"] == "joint_model"
    assert abs(selected["delta_accuracy"] + 0.18) < 1e-12


def test_excerpt_depends_on_disagreement_not_reference_correctness():
    first = [(0, 12, "C:maj")]
    second = [(0, 9, "C:maj"), (9, 12, "G:maj")]
    first_reference = [(0, 12, "C:maj")]
    second_reference = [(0, 12, "G:maj")]
    assert disagreement_window(first, second, first_reference, 12, seconds=3) == (9, 12, 3)
    assert disagreement_window(first, second, first_reference, 12, seconds=3) == disagreement_window(
        first, second, second_reference, 12, seconds=3)


def test_excerpt_excludes_reference_gaps_from_disagreement():
    first = [(0, 12, "C:maj")]
    second = [(0, 6, "G:maj"), (6, 12, "C:maj")]
    reference = [(6, 12, "C:maj")]
    assert disagreement_window(first, second, reference, 12, seconds=3) == (6, 9, 0)
