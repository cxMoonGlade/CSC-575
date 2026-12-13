"""Semantic tests using invented observations and saved affine heads only."""
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "docs/research/whole_change_2026-12-08"
sys.path.insert(0, str(HERE))
spec = importlib.util.spec_from_file_location("cross_readout_under_test", HERE / "cell_identity_cross_readout.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
from chordrec.model import LABELS


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(m.clean(value)))


def npz(destination, **values):
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez(destination, **values)


def toy(tmp_path, monkeypatch, *, opaque=False):
    root = tmp_path / "project"
    root.mkdir()
    monkeypatch.setattr(m, "ROOT", root)
    inventory = m.group_inventory
    monkeypatch.setattr(m, "group_inventory", lambda records: inventory(records, production=False))
    up, audit, output = root / "r3", root / "audit", root / "n19"
    up.mkdir(); audit.mkdir()
    sources = []
    for name in ("source.py", "test.py", "protocol.md"):
        p = root / name; p.write_text("synthetic source closure\n"); sources.append(p)
    monkeypatch.setattr(m, "source_paths", lambda frozen: sources)
    old_sources = {m.relative(sources[0]): m.digest(sources[0])}
    times = np.array([.2, .8, 1.4, 2.0])
    records = []
    for i, (dataset, group) in enumerate((("klangio", "a"), ("klangio", "b"), ("idmt", "c"), ("idmt", "d"))):
        rid = "r" + str(i)
        reference = [] if i == 3 else [[0., 1.1, LABELS[0]], [1.1, 2.6, LABELS[1]]]
        point = np.zeros((4, 780)); cell = point.copy()
        point[:, 0] = [1., -1., 1., -1.]
        cell[:, 0] = [1., -.4, -1., -1.]
        point[:, 1] = [.2, .3, -.1, -.2]
        cell[:, 1] = [.4, .1, -.4, -.5]
        observed = up / "observations" / (rid + ".npz")
        npz(observed, times=times, point=point, cell=cell)
        evidence = root / "old" / (rid + "_evidence.npz")
        E = np.zeros((4, 24)); E[np.arange(4), [0, 0, 1, 1]] = 1
        npz(evidence, times=times, neural=E, projection=E)
        intervals = m.path_intervals(times, np.argmax(E, axis=1), 2.6)
        baseline = up / "predictions" / rid / "joint_model.csv"
        baseline.parent.mkdir(parents=True)
        m.save_intervals(baseline, intervals)
        oldmetric = m.evaluate_intervals(reference, intervals, 2.6, tolerance=.1, stable_margin=.1)
        refpath, targetpath = root / "references" / (rid + ".json"), root / "targets" / (rid + ".npz")
        dump(refpath, {"id": rid, "reference": reference, "old_joint_metrics": oldmetric})
        target, _ = m.cell_targets(times, reference, 2.6)
        npz(targetpath, target_seconds=target)
        if opaque:
            refpath.write_bytes(b"opaque reference: never decode before all predictions")
            targetpath.write_bytes(b"opaque target: never decode before all predictions")
        records.append({"id": rid, "dataset": dataset, "source_group": group, "fit_group": dataset + ":" + group,
                        "event_count": 4, "duration": 2.6, "population": dataset + "_toy", "channel": "toy",
                        "piece_id": group, "tempo": "toy", "zero_reference_support_inherited": i == 3,
                        **{k: m.relative(p) for k, p in (("reference", refpath), ("target", targetpath), ("evidence", evidence))},
                        **{k + "_sha256": m.digest(p) for k, p in (("reference", refpath), ("target", targetpath), ("evidence", evidence))}})
    groups = m.group_inventory(records)
    fitrows, predrows, artifacts = [], [], {}
    allmethods = [v + "_" + s for v in ("point", "cell") for s in ("F", "C", "FC")]
    for gi, group in enumerate(groups):
        train = sorted(set(groups) - {group})
        for method in allmethods:
            reportpath = up / "fits" / f"group_{gi:03d}" / method / "fit.json"
            fitrow = {"heldout_group": group, "method": method, "fit_id": f"group_{gi:03d}/{method}",
                      "report": m.relative(reportpath)}
            if method.endswith("_FC"):
                basis = np.zeros((780, 2)); basis[0, 0] = 1; basis[1, 1] = 1
                w = {"mean": np.zeros(780), "U": basis, "eigenvalues": np.array([1., 4.]),
                     "rank": 2, "feature_dim": 780, "training_groups": train, "training_rows": 12,
                     "null_policy": "fixed synthetic zero projection"}
                theta = np.zeros((3, 24)); theta[0, 2:] = -4
                theta[1, :2] = [1., -1.]
                if method == "cell_FC": theta[2, :2] = [-.5, .5]
                numerical = {"gradient": np.zeros_like(theta), "candidate_theta": theta, "accepted": True,
                             "optimizer_success": True, "options": m.head.OPTIONS, "initialization": "zeros",
                             "accept_grad_inf": m.head.ACCEPT_GRAD_INF, "grad_inf": 0., "training_groups": train}
                ap = reportpath.parent / "arrays.npz"
                npz(ap, theta=theta, **{"whitener_" + k: v for k, v in w.items() if isinstance(v, np.ndarray)})
                report = {"arrays": m.relative(ap), "arrays_sha256": m.digest(ap),
                          "whitener_metadata": {k: v for k, v in w.items() if not isinstance(v, np.ndarray)},
                          "fit_report": numerical, "heldout_group": group, "method": method,
                          "training_groups": train, "training_record_ids": sorted(r["id"] for r in records if r["fit_group"] != group),
                          "heldout_record_ids": groups[group], "training_rows": 12, "heldout_rows": 4}
                dump(reportpath, report)
                fitrow["report_sha256"] = m.digest(reportpath)
                for p in (reportpath, ap): artifacts[m.relative(p)] = m.digest(p)
            fitrows.append(fitrow)
            for record in (r for r in records if r["fit_group"] == group):
                folder = up / "predictions" / record["id"]
                predrow = {"id": record["id"], "method": method, "heldout_group": group,
                           "fit_id": fitrow["fit_id"], "fit_report": fitrow["report"],
                           "archive": m.relative(folder / (method + ".npz")),
                           "intervals": m.relative(folder / (method + ".csv"))}
                if method.endswith("_FC"):
                    observed = m.archive(up / "observations" / (record["id"] + ".npz"))
                    pred = m.readout(observed, w, {"theta": theta, "report": numerical}, method.split("_")[0])
                    npz(m.path_of(predrow["archive"]), **pred)
                    m.save_intervals(m.path_of(predrow["intervals"]), m.path_intervals(times, pred["path"], 2.6))
                    for key in ("archive", "intervals"): artifacts[predrow[key]] = m.digest(m.path_of(predrow[key]))
                predrows.append(predrow)
    dump(up / "manifest.json", {"records": records})
    dump(up / "target_complete.json", {"status": "complete"})
    dump(up / "freeze.json", {"schema": "cell_identity_numerical_r3_v1", "sources": old_sources,
                               "versions": m.versions()})
    dump(up / "prediction_complete.json", {"status": "complete", "freeze_sha256": m.digest(up / "freeze.json"),
         "heldout_metrics_evaluated": False, "record_count": 4, "fit_count": 24, "method_rows": 24,
         "fits": fitrows, "records": predrows, "artifacts": artifacts})
    hashes = {str(p.resolve()): m.digest(p) for p in root.rglob("*") if p.is_file()}
    dump(audit / "input_hashes.json", hashes)
    dump(audit / "run.json", {"status": "passed", "study_absolute": str(up),
         "study_freeze_sha256": m.digest(up / "freeze.json"), "artifacts": {"input_hashes.json": m.digest(audit / "input_hashes.json")},
         "counts": {"records": 4, "groups": 4, "events": 16}})
    process = root / "audit_process.json"
    dump(process, {"status": "passed", "saved_after_process_exit": True, "run_json_unchanged": True,
                   "process": {"exit_status": 0},
                   "input_sha256": {m.relative(audit / "run.json"): m.digest(audit / "run.json")}})
    tests = root / "tests_passed.json"
    dump(tests, {"status": "passed", "sources": {m.relative(p): m.digest(p) for p in sources},
                 "sources_unchanged": True, "passed": 1, "failures": 0, "errors": 0})
    return {"root": root, "up": up, "audit": audit, "process": process, "study": output,
            "test_record": tests, "records": records}


def prepare(f):
    return m.prepare(f["study"], upstream=f["up"], audit=f["audit"], process=f["process"], test_record=f["test_record"])


def test_complete_synthetic_flow_preserves_all_outputs_targets_and_identity_axes(tmp_path, monkeypatch):
    f = toy(tmp_path, monkeypatch)
    before = {str(p): m.digest(p) for p in f["up"].rglob("*") if p.is_file()}
    prepare(f)
    monkeypatch.setattr(m.head, "fit_softmax", lambda *a, **k: pytest.fail("No fitting in this diagnostic"))
    marker = m.predict(f["study"])
    assert marker["method_rows"] == 16 and marker["new_fits"] == 0
    for record in f["records"]:
        for short, old in (("pp", "point_FC"), ("cc", "cell_FC")):
            m.assert_exact_diagonal(m.archive(f["study"] / "predictions" / record["id"] / (short + ".npz")),
                                    m.archive(f["up"] / "predictions" / record["id"] / (old + ".npz")))
    result = m.evaluate(f["study"])
    assert result["method_rows"] == 16 and result["within_head_rows"] == 8
    summary = m.read(f["study"] / "evaluation/summaries.json")
    assert len(summary["primary_contrasts"]) == 4
    assert summary["candidate_promoted"] is False
    assert {r["level"] for r in summary["rows_vs_original_E"]} == {"dataset", "population", "source_group"}
    assert len([r for r in summary["rows_vs_original_E"] if r["level"] == "source_group"]) == 16
    zeros = [r for r in summary["rows_vs_original_E"] if r["level"] == "source_group" and r["name"] == "idmt:d"]
    assert all(r["group_mean_ce"] is None and r["defined_ce_groups"] == 0 for r in zeros)
    local = m.read(f["study"] / "evaluation/records/r0.json")
    assert len(local["vs_original_E"]) == 4 and len(local["within_fixed_head"]) == 2
    for row in local["within_fixed_head"]:
        assert set(row["labelled_trace"]) >= {"lost", "new", "reassigned", "previous_matches"}
        source = next(x for x in local["vs_original_E"] if x["method"] == row["point_method"])
        assert row["original"] == source["metrics"]
    for contrast in summary["primary_contrasts"]:
        matched = next(r for r in summary["rows_within_fixed_head"] if r["level"] == "dataset"
                       and r["name"] == contrast["dataset"] and r["method"] == contrast["fixed_head"])
        assert matched["cell_minus_point_group_mean_ce"] == contrast["cell_minus_point_group_mean_ce"]
    assert before == {str(p): m.digest(p) for p in f["up"].rglob("*") if p.is_file()}


def test_opaque_reference_and_targets_are_never_decoded_in_prepare_predict(tmp_path, monkeypatch):
    f = toy(tmp_path, monkeypatch, opaque=True)
    prepare(f)
    m.predict(f["study"])
    assert m.read(f["study"] / "prediction_complete.json")["target_reference_contents_read"] is False


@pytest.mark.parametrize("key", sorted(m.ARRAY_KEYS))
def test_diagonal_exactness_includes_each_payload_not_just_argmax(key):
    values = {"times": np.array([.2]), "path": np.array([0]), "top_tie_count": np.array([1]),
              "logits": np.zeros((1, 24)), "log_probabilities": np.full((1, 24), -np.log(24))}
    changed = {k: v.copy() for k, v in values.items()}
    if changed[key].dtype.kind == "f": changed[key].flat[0] = np.nextafter(changed[key].flat[0], np.inf)
    else: changed[key].flat[0] += 1
    with pytest.raises(ValueError, match="exactly"):
        m.assert_exact_diagonal(changed, values)


def test_fixed_whitener_and_null_projection_used_for_both_geometries():
    w = {"mean": np.array([2., 4.]), "U": np.array([[1.], [0.]]), "eigenvalues": np.array([4.]), "feature_dim": 2}
    fit = {"theta": np.array([[0., 0.], [1., -1.]]), "report": {"accepted": True}}
    observed = {"times": np.array([.2]), "point": np.array([[4., 99.]]), "cell": np.array([[0., -99.]])}
    p, c = (m.readout(observed, w, fit, v) for v in ("point", "cell"))
    assert np.array_equal(p["logits"], [[1., -1.]])
    assert np.array_equal(c["logits"], [[-1., 1.]])
    assert np.array_equal(w["mean"], [2., 4.])


def test_changed_upstream_audit_bound_input_is_not_refrozen(tmp_path, monkeypatch):
    f = toy(tmp_path, monkeypatch)
    target = m.path_of(f["records"][0]["target"])
    target.write_bytes(target.read_bytes() + b"modified")
    with pytest.raises(ValueError, match="audit binding"):
        prepare(f)
    assert not f["study"].exists()


def test_prepare_rejects_unaudited_or_unfinished_process(tmp_path, monkeypatch):
    f = toy(tmp_path, monkeypatch)
    d = m.read(f["process"]); d["saved_after_process_exit"] = False; dump(f["process"], d)
    with pytest.raises(ValueError, match="independent passed audit"):
        prepare(f)


def test_model_heldout_group_and_record_exclusion_checked_again(tmp_path, monkeypatch):
    f = toy(tmp_path, monkeypatch)
    group = sorted(m.group_inventory(f["records"]))[0]
    reportpath = f["up"] / "fits/group_000/point_FC/fit.json"
    report = m.read(reportpath); report["training_groups"].append(group); dump(reportpath, report)
    with pytest.raises(ValueError, match="complete source group"):
        m.load_model(reportpath, f["records"], group, "point_FC")


def test_prepare_checks_all_original_numerical_versions(tmp_path, monkeypatch):
    f = toy(tmp_path, monkeypatch)
    original = m.versions()
    monkeypatch.setattr(m, "versions", lambda: {**original, "scipy": "different"})
    with pytest.raises(ValueError, match="original numerical and metric versions"):
        prepare(f)
    assert not f["study"].exists()


def test_prediction_failure_preserved_and_metrics_blocked(tmp_path, monkeypatch):
    f = toy(tmp_path, monkeypatch)
    prepare(f)
    original = m.readout
    def bad(*args):
        result = original(*args); result["logits"] = result["logits"].copy()
        result["logits"].flat[0] = np.nextafter(result["logits"].flat[0], np.inf)
        return result
    monkeypatch.setattr(m, "readout", bad)
    with pytest.raises(ValueError, match="exactly"):
        m.predict(f["study"])
    assert (f["study"] / "prediction_failure.json").exists()
    assert not (f["study"] / "prediction_complete.json").exists()
    monkeypatch.setattr(m, "cell_targets", lambda *a, **k: pytest.fail("Target read before barrier"))
    with pytest.raises(FileNotFoundError): m.evaluate(f["study"])
    assert not (f["study"] / "evaluation").exists()


@pytest.mark.parametrize("mutation", ["duplicate", "missing_file", "extra_file", "wrong_head"])
def test_complete_prediction_inventory_is_required_before_target_read(tmp_path, monkeypatch, mutation):
    f = toy(tmp_path, monkeypatch)
    prepare(f); m.predict(f["study"])
    path = f["study"] / "prediction_complete.json"; marker = m.read(path)
    if mutation == "duplicate": marker["records"][-1] = marker["records"][0]
    elif mutation == "missing_file": m.path_of(marker["records"][0]["archive"]).unlink()
    elif mutation == "extra_file": (f["study"] / "predictions/unexpected.txt").write_text("extra")
    else: marker["records"][0]["head"] = "cell_FC"
    dump(path, marker)
    monkeypatch.setattr(m, "cell_targets", lambda *a, **k: pytest.fail("Target read before complete outputs"))
    with pytest.raises(ValueError): m.evaluate(f["study"])
    assert not (f["study"] / "evaluation").exists()


def test_probability_criterion_requires_all_four_and_strict_tolerance(monkeypatch):
    def summarized(rows): return {"group_mean_ce": rows[0]["value"]}
    monkeypatch.setattr(m, "summarize", summarized)
    rows = [{"dataset": d, "population": d + "_toy", "evaluation_group": d + ":one", "method": method, "value": value}
            for d in ("klangio", "idmt") for method, value in (("pp", 2.), ("pc", 1.), ("cp", 3.), ("cc", 2.))]
    assert m.summarize_outputs(rows, [])["all_four_probability_transfer_criterion"] is True
    rows[-1]["value"] = 3.
    assert m.summarize_outputs(rows, [])["all_four_probability_transfer_criterion"] is False
    rows[-1]["value"] = None
    assert m.summarize_outputs(rows, [])["all_four_probability_transfer_criterion"] is False


def test_equal_match_count_cannot_hide_reference_identity_erasure():
    reference = [[0., 1., LABELS[0]], [1., 2., LABELS[1]], [2., 3., LABELS[0]]]
    before = m.evaluate_intervals(reference, [[0., 1., LABELS[0]], [1., 3., LABELS[1]]], 3., tolerance=.1, stable_margin=.1)
    after = m.evaluate_intervals(reference, [[0., 2., LABELS[1]], [2., 3., LABELS[0]]], 3., tolerance=.1, stable_margin=.1)
    trace = m.compare_metrics(before, after)
    assert trace["labelled_matches_delta"] == 0
    assert len(trace["labelled_trace"]["lost"]) == len(trace["labelled_trace"]["new"]) == 1
    assert len(trace["timing_trace"]["lost"]) == len(trace["timing_trace"]["new"]) == 1


def test_group_mean_ce_uses_group_support_not_record_mean_or_zero_group():
    reference = [[0., 1., LABELS[0]]]
    metric = m.evaluate_intervals(reference, reference, 1., tolerance=.1, stable_margin=.1)
    base = {"id": "x", "dataset": "klangio", "population": "toy", "method": "pp", "event_correct_seconds": 1., "prefix_seconds": 0.,
            "prefix_support_seconds": 0., "metrics": metric, "original": metric, **m.compare_metrics(metric, metric)}
    rows = [{**base, "id": str(i), "evaluation_group": g, "event_support_seconds": seconds, "ce_numerator": nll}
            for i, (g, seconds, nll) in enumerate((("a", 1., 1.), ("a", 3., 9.), ("b", 2., 2.), ("z", 0., 0.)))]
    summary = m.summarize_outputs(rows, [])["rows_vs_original_E"]
    dataset = next(r for r in summary if r["level"] == "dataset")
    assert dataset["group_mean_ce"] == pytest.approx((10/4 + 2/2) / 2)
    assert dataset["zero_event_support_groups"] == 1 and dataset["defined_ce_groups"] == 2
