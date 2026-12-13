"""Check that timing cannot silently benchmark different predictions."""
import math

import pytest

from chordrec.strum_timing import compare_intervals, verify_freeze


def test_interval_check_accepts_roundoff():
    assert compare_intervals([(0, 1 + 1e-12, "C:maj")], [(0, 1, "C:maj")]) < 1e-9


@pytest.mark.parametrize("actual", [
    [], [(0, 1, "C:min")], [(0, 1.01, "C:maj")], [(0, math.nan, "C:maj")],
])
def test_interval_check_rejects_changed_predictions(actual):
    with pytest.raises(ValueError):
        compare_intervals(actual, [(0, 1, "C:maj")])


def test_freeze_check_rejects_changed_source(tmp_path):
    import json
    source = tmp_path / "source.py"
    source.write_text("changed")
    freeze = tmp_path / "freeze.json"
    freeze.write_text(json.dumps({"sources": {str(source): "0" * 64}}))
    with pytest.raises(ValueError, match="Frozen source changed"):
        verify_freeze(freeze)
