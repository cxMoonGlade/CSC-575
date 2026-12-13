"""R2 reuses all isolated-action tests and permits extra baseline metadata only."""
import ast
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs/research/whole_change_2026-12-08/whole_action_targets_r2.py"
spec = importlib.util.spec_from_file_location("whole_targets_r2_test", SOURCE)
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
prior_spec = importlib.util.spec_from_file_location("whole_targets_prior_tests", ROOT / "tests/test_whole_action_targets.py")
prior = importlib.util.module_from_spec(prior_spec); prior_spec.loader.exec_module(prior)
prior.m = m
for name in dir(prior):
    if name.startswith("test_"): globals()[name] = getattr(prior, name)


def test_extra_inherited_metadata_is_accepted_without_becoming_metric_input():
    _, _, _, info, _ = prior.fixture()
    actual = info["old_joint_metrics"]
    inherited = {**actual, **{f"metadata_{i}": {"opaque": "context"} for i in range(19)}}
    m.same_metrics(actual, inherited)
    assert len(inherited) == len(actual) + 19


def test_missing_central_metric_still_rejected_despite_metadata():
    _, _, _, info, _ = prior.fixture()
    inherited = {**info["old_joint_metrics"], "id": "metadata"}
    del inherited["stable_switches"]
    with pytest.raises(ValueError, match="Baseline metric schema"):
        m.same_metrics(info["old_joint_metrics"], inherited)


def test_all_scientific_functions_are_unchanged_from_frozen_parent():
    parent = ast.parse(SOURCE.with_name("whole_action_targets.py").read_text())
    current = ast.parse(SOURCE.read_text())
    funcs = lambda tree: {node.name: ast.dump(node, include_attributes=False) for node in tree.body if isinstance(node, ast.FunctionDef)}
    before, after = funcs(parent), funcs(current)
    for name in before.keys() - {"same_metrics", "source_paths", "prepare", "check"}:
        assert before[name] == after[name], name
    before_metric = next(node for node in parent.body if isinstance(node, ast.FunctionDef) and node.name == "same_metrics")
    after_metric = next(node for node in current.body if isinstance(node, ast.FunctionDef) and node.name == "same_metrics")
    assert ast.dump(before_metric.body[1], include_attributes=False) == ast.dump(after_metric.body[1], include_attributes=False)
