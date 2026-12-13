"""Fixed source-group-held-out action evidence; scores only, no action policy."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import importlib.metadata
import importlib.util
from pathlib import Path
import shutil
import sys
import time

import numpy as np
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
import cell_identity_head_r3 as head
spec = importlib.util.spec_from_file_location("action_evidence_io", HERE / "cell_identity_fit_audit.py")
core = importlib.util.module_from_spec(spec); spec.loader.exec_module(core)
require, relative, path_of, digest, save = core.require, core.relative, core.path_of, core.digest, core.save
read = lambda p: __import__("json").loads(Path(p).read_text())
DEFAULT = ROOT / "results/whole_change/action_evidence"
UPSTREAM = ROOT / "results/whole_change/whole_action_targets_r2"
AUDIT = ROOT / "results/whole_change/whole_action_targets_audit"
PROCESS = ROOT / "results/whole_change/whole_action_targets_audit_process_binding.json"
PROTOCOL = HERE / "action_evidence_protocol.md"
BLOCKS = {"g": np.arange(6), "e": np.r_[0:12], "p": np.r_[0:6, 12:18], "ep": np.arange(18)}
HEADS = tuple(BLOCKS)
CLASSES = {"preservation_failure": 0, "isolated_strong": 1, "remaining_neutral": -1}
EPS = 1e-9


def archive(path):
    with np.load(path, allow_pickle=False) as data: return {k: data[k] for k in data.files}


def save_archive(path, values):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f: np.savez(f, **values)


def versions():
    return {k: importlib.metadata.version(k) for k in ("numpy", "scipy", "mir_eval", "threadpoolctl")}


def case_metadata(record, observed):
    return [{"case_id": record["id"] + ":" + str(a["run_index"]), "id": record["id"],
             **{k: record[k] for k in ("dataset", "population", "source_group")},
             "fit_group": record["dataset"] + ":" + record["source_group"],
             **{k: a[k] for k in ("run_index", "a_state", "b_state", "event_start", "event_end_exclusive", "start", "end")}}
            for a in observed["abas"]]


def observe_record(observed, arrays):
    """Read native scores and geometry only; references and action outcomes are absent."""
    times, states = arrays["times"], np.asarray(arrays["a"])
    require(times.shape == states.shape == (len(observed["events"]),) and np.all(np.diff(times) > 0)
            and np.all(times >= 0) and np.all(times < observed["duration"]), "Native event geometry")
    require(arrays["E"].shape == arrays["P"].shape == (len(times), 24)
            and np.isfinite(arrays["E"]).all() and np.isfinite(arrays["P"]).all()
            and np.array_equal(np.argmax(arrays["E"], axis=1), states), "Frozen original source scores")
    ends = np.r_[times[1:], observed["duration"]] if len(times) else np.empty(0)
    cuts = np.r_[0, np.flatnonzero(states[1:] != states[:-1]) + 1, len(times)] if len(times) else np.array([0])
    require(len(observed["runs"]) == len(cuts)-1, "All original runs")
    means = {s: [] for s in ("E", "P")}; geometry = []
    max_delta = 0.; exact = True
    for i, (lo, hi) in enumerate(zip(cuts[:-1], cuts[1:])):
        run = observed["runs"][i]; weights = ends[lo:hi] - times[lo:hi]
        require(run["run_index"] == i and run["lo"] == lo and run["hi"] == hi
                and run["state"] == states[lo] and run["start"] == times[lo] and run["end"] == ends[hi-1]
                and run["event_count"] == hi-lo and weights.sum() > 0, "Original run identity/positive duration")
        for source in means: means[source].append(np.average(np.asarray(arrays[source][lo:hi], np.float64), axis=0, weights=weights))
        saved = np.asarray(run["projection_mean"])
        delta = float(np.max(np.abs(means["P"][-1] - saved)))
        require(np.allclose(means["P"][-1], saved, atol=1e-12, rtol=0.), "Previously bound run P differs")
        exact = exact and np.array_equal(means["P"][-1], saved); max_delta = max(max_delta, delta)
        geometry.append([np.log(float(run["end"]-run["start"])), np.log(int(hi-lo))])
    means = {k: np.asarray(v, np.float64).reshape(-1, 24) for k, v in means.items()}
    centres = [i for i in range(1, len(cuts)-2) if states[cuts[i-1]] == states[cuts[i+1]]]
    require([a["run_index"] for a in observed["abas"]] == centres, "All original ABA centres")
    features = []
    for row in observed["abas"]:
        i, a, b = row["run_index"], row["a_state"], row["b_state"]
        require(a != b and row["event_start"] == cuts[i] and row["event_end_exclusive"] == cuts[i+1]
                and a == states[cuts[i-1]] and b == states[cuts[i]]
                and row["start"] == times[cuts[i]] and row["end"] == ends[cuts[i+1]-1], "Action geometry")
        values = [v for j in (i-1, i, i+1) for v in geometry[j]]
        others = [k for k in range(24) if k not in (a, b)]
        for source in ("E", "P"):
            for j in (i-1, i, i+1):
                score = means[source][j]
                values.extend((score[b] - score[a], float(np.max(score[others]) - max(score[a], score[b]))))
        features.append(values)
    x = np.asarray(features, np.float64).reshape(-1, 18)
    require(np.isfinite(x).all(), "Finite fixed contrasts and log geometry")
    return {"features": x, "run_E": means["E"], "run_P": means["P"],
            "P_replay_max_abs_delta": max_delta, "P_replay_exact": bool(exact)}


def source_paths(prior):
    return sorted({*(path_of(k) for k in prior["sources"]), Path(__file__), HERE / "cell_identity_head_r3.py",
                   HERE / "cell_identity_fit_audit.py", PROTOCOL, ROOT / "tests/test_action_evidence.py", ROOT / "tests/test_action_evidence_workflow.py"})


def build_manifest():
    inputs = core.Inputs()
    prior = inputs.json(UPSTREAM / "freeze.json")
    manifest = inputs.json(UPSTREAM / "manifest.json", prior["manifest_sha256"])
    marker = inputs.json(UPSTREAM / "targets_complete.json")
    evaluation = inputs.json(UPSTREAM / "evaluation_complete.json")
    audit = inputs.json(AUDIT / "run.json")
    process = inputs.json(PROCESS)
    require(audit["status"] == process["status"] == "passed" and audit["all_1955_actions_recomputed"] is True
            and audit["study_freeze_sha256"] == digest(UPSTREAM / "freeze.json")
            and marker["status"] == evaluation["status"] == "complete"
            and marker["freeze_sha256"] == evaluation["freeze_sha256"] == audit["study_freeze_sha256"]
            and evaluation["targets_complete_sha256"] == digest(UPSTREAM / "targets_complete.json"), "Complete audited n20 target inventory")
    inputs.verify(process["artifacts"])
    require(process["artifacts"].get(relative(AUDIT / "run.json")) == digest(AUDIT / "run.json"), "Post-exit audit binding")
    ledger = inputs.json(AUDIT / "input_hashes.json", audit["artifacts"][relative(AUDIT / "input_hashes.json")])
    for name in ("freeze.json","manifest.json","targets_complete.json","evaluation_complete.json"):
        key=relative(UPSTREAM/name); require(key in ledger,"Audited upstream marker binding")
        inputs.track(UPSTREAM/name,ledger[key])
    groups = defaultdict(list); cases = []; records = []
    for original in manifest["records"]:
        record = dict(original); group = record["dataset"] + ":" + record["source_group"]
        record.update(fit_group=group, case_lo=len(cases), action_targets=relative(UPSTREAM / "records" / (record["id"] + ".json")))
        for key in ("original_runs", "observation_npz", "action_targets"):
            path = record[key]
            require(path in ledger, "Required input was not independently audited: " + path)
            inputs.track(path_of(path), ledger[path])
        observed = inputs.json(path_of(record["original_runs"]))
        cases.extend(case_metadata(record, observed)); record["case_hi"] = len(cases)
        require(record["case_hi"] - record["case_lo"] == record["aba_count"], "Action count inherited")
        records.append(record); groups[group].append(record["id"])
    groups = {g: sorted(ids) for g, ids in sorted(groups.items())}
    folds = []
    for i, (group, ids) in enumerate(groups.items()):
        indices = [j for j, case in enumerate(cases) if case["fit_group"] == group]
        folds.append({"index": i, "group": group, "records": ids, "case_indices": indices,
                      "fit_required": bool(indices), "skip_reason": None if indices else "No original ABA action in this held-out group."})
    require(len(records) == 418 and len(groups) == 145 and len(cases) == 1955
            and sum(f["fit_required"] for f in folds) == 111
            and sum(r["zero_reference_support_inherited"] for r in records) == 26, "All fixed natural records/actions/groups")
    for name, sha in prior["sources"].items(): inputs.track(path_of(name), sha)
    return {"records": records, "cases": cases, "groups": groups, "folds": folds,
            "counts": {"records": 418, "groups": 145, "cases": 1955, "active_groups": 111, "empty_groups": 34, "fits": 444}}, inputs, prior


def check(study):
    study = Path(study).resolve(); frozen = read(study / "freeze.json")
    require(frozen["schema"] == "action_evidence_v1" and frozen["versions"] == versions()
            and frozen["head_options"] == head.OPTIONS and frozen["head_gradient_gate"] == head.ACCEPT_GRAD_INF
            and frozen["blocks"] == {k: v.tolist() for k,v in BLOCKS.items()}, "Fixed representation/solver environment")
    require(digest(study / "manifest.json") == frozen["manifest_sha256"], "Manifest changed")
    for section in ("inputs", "sources"):
        for name, sha in frozen[section].items(): require(digest(path_of(name)) == sha, "Frozen bytes changed: " + name)
    for name, sha in frozen["sources"].items(): require(digest(study / "source_snapshot" / name) == sha, "Frozen snapshot changed")
    return read(study / "manifest.json"), frozen


def complete_marker(study, name):
    """Bind every completed artifact and reject missing or extra stage files."""
    study=Path(study); manifest=read(study/"manifest.json"); marker=read(study/name)
    require(marker["status"]=="complete" and marker["freeze_sha256"]==digest(study/"freeze.json"), "Completion marker generation")
    if name=="observations_complete.json":
        expected={study/"observations/features.npy",study/"observations/records.json"}
        expected.update(study/"observations/records"/(r["id"]+".npz") for r in manifest["records"])
        folders=[study/"observations"]
        require(marker["records"]==len(manifest["records"]) and marker["cases"]==len(manifest["cases"])
                and marker["target_contents_read"] is False,"Complete label-free observations")
    elif name=="targets_complete.json":
        expected={study/"targets/groups.json"}|{study/"targets"/f"group_{f['index']:03d}.npz" for f in manifest["folds"]}
        folders=[study/"targets"]
        require(marker["groups"]==len(manifest["groups"]) and marker["cases"]==len(manifest["cases"])
                and marker["observations_complete_sha256"]==digest(study/"observations_complete.json")
                and marker["proper_losses_evaluated"] is False,"Complete target attachment")
    elif name=="prediction_complete.json":
        expected=set(); folders=[study/"fits",study/"scores"]
        for f in manifest["folds"]:
            if not f["fit_required"]: continue
            for h in HEADS:
                expected.update({study/"fits"/f"group_{f['index']:03d}"/h/"fit.json",study/"fits"/f"group_{f['index']:03d}"/h/"arrays.npz",study/"scores"/f"group_{f['index']:03d}"/(h+".npz")})
    else: raise ValueError("Unknown completion stage")
    require(set(marker["artifacts"])=={relative(p) for p in expected},"Exact complete inventory")
    require({p for folder in folders for p in folder.rglob("*") if p.is_file()}==expected,"Actual stage file inventory")
    for p,sha in marker["artifacts"].items(): require(digest(path_of(p))==sha,"Completed artifact changed")
    return marker


def completed_predictions(study, manifest):
    """Check all score/model bindings before any held-out target is decoded."""
    study=Path(study)
    complete_marker(study,"observations_complete.json"); complete_marker(study,"targets_complete.json")
    marker=complete_marker(study,"prediction_complete.json")
    require(not (study/"fit_failure.json").exists() and marker["proper_losses_evaluated"] is False
            and marker["action_decisions_generated"] is False and marker["targets_complete_sha256"]==digest(study/"targets_complete.json"),"All-score barrier")
    active=[f for f in manifest["folds"] if f["fit_required"]]
    expected={(f["group"],h) for f in active for h in HEADS}
    for key in ("fits","predictions"):
        require(len(marker[key])==len(expected) and {(r["heldout_group"],r["method"]) for r in marker[key]}==expected,"Unique complete group/head "+key)
    require(marker["skipped_folds"]==[f for f in manifest["folds"] if not f["fit_required"]]
            and marker["cases"]==len(manifest["cases"]) and marker["score_rows"]==4*len(manifest["cases"]),"Empty folds and full score counts")
    predictions={(r["heldout_group"],r["method"]):r for r in marker["predictions"]}
    fold_by_group={f["group"]:f for f in active}
    for item in marker["fits"]:
        held,method=item["heldout_group"],item["method"]; fold=fold_by_group[held]
        folder=study/"fits"/f"group_{fold['index']:03d}"/method
        require(item["report"]==relative(folder/"fit.json") and item["fold_index"]==fold["index"],"Owned fit report")
        report=read(folder/"fit.json"); numerical=report["kernel_report"]
        groups=[f["group"] for f in active if f["group"]!=held]
        indices=[i for f in active if f["group"]!=held for i in f["case_indices"]]
        require(report["heldout_group"]==held and report["method"]==method and report["fold_index"]==fold["index"]
                and report["declared_training_groups"]==[g for g in manifest["groups"] if g!=held]
                and report["represented_training_groups"]==groups and report["training_case_indices"]==indices
                and report["heldout_case_indices"]==fold["case_indices"] and report["columns"]==BLOCKS[method].tolist()
                and report["targets_complete_sha256"]==digest(study/"targets_complete.json"),"Exact training/held-out ownership")
        require(report["arrays"]==relative(folder/"arrays.npz") and report["arrays_sha256"]==digest(folder/"arrays.npz"),"Owned fit arrays")
        a=archive(folder/"arrays.npz"); theta=a["theta"]; gradient=np.asarray(numerical["gradient"])
        white=report["whitener_metadata"]
        require(numerical["accepted"] is True and numerical["optimizer_success"] is True
                and numerical["options"]==head.OPTIONS and numerical["backend"]=="numpy"
                and numerical["initialization"]=="zeros" and numerical["accept_grad_inf"]==head.ACCEPT_GRAD_INF
                and numerical["training_groups"]==groups and white["training_groups"]==groups
                and numerical["shape"]==list(theta.shape)==[white["rank"]+1,2]
                and gradient.shape==theta.shape and np.isfinite(theta).all() and np.isfinite(gradient).all()
                and np.array_equal(theta,np.asarray(numerical["candidate_theta"]))
                and numerical["grad_inf"]==float(np.max(np.abs(gradient)))<=head.ACCEPT_GRAD_INF
                and all(np.isfinite(numerical[k]) for k in ("objective","optimizer_objective","backend_objective_abs_difference","backend_gradient_max_abs_difference")),"Original accepted numerical gate")
        prediction=predictions[held,method]; p=study/"scores"/f"group_{fold['index']:03d}"/(method+".npz")
        require(prediction["archive"]==relative(p) and prediction["fold_index"]==fold["index"]
                and prediction["case_count"]==len(fold["case_indices"]),"Owned score archive")
        scored=archive(p)
        require(set(scored)=={"case_indices","logits","log_probabilities"}
                and scored["case_indices"].tolist()==fold["case_indices"]
                and scored["logits"].shape==scored["log_probabilities"].shape==(len(fold["case_indices"]),2)
                and all(np.isfinite(scored[k]).all() for k in ("logits","log_probabilities"))
                and np.array_equal(scored["log_probabilities"],scored["logits"]-logsumexp(scored["logits"],axis=1,keepdims=True)),"Finite complete score columns; no decisions")
    return marker


def prepare(study=DEFAULT, *, test_record):
    started = time.perf_counter(); study = Path(study).resolve()
    require(not study.exists(), "Preserve earlier attempts")
    manifest, inputs, prior = build_manifest()
    sources = {relative(p): digest(p) for p in source_paths(prior)}
    tests = inputs.json(test_record)
    require(tests["status"] == "passed" and tests["sources"] == sources and tests["sources_unchanged"] is True
            and tests["passed"] > 0 and tests["failures"] == tests["errors"] == 0, "Source-bound successful tests")
    study.mkdir(); save(study / "manifest.json", manifest)
    for name in sources:
        p = study / "source_snapshot" / name; p.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(path_of(name), p)
    save(study / "freeze.json", {"schema": "action_evidence_v1", "sources": sources,
        "inputs": {relative(p): sha for p,sha in inputs.hashes.items()}, "manifest_sha256": digest(study / "manifest.json"),
        "versions": versions(), "blocks": {k:v.tolist() for k,v in BLOCKS.items()}, "head_options": head.OPTIONS,
        "head_gradient_gate": head.ACCEPT_GRAD_INF, "test_record": relative(test_record),
        "score_columns": ["preservation_failure", "isolated_strong"], "feature_columns": ["G_lnseconds_L", "G_lncount_L", "G_lnseconds_M", "G_lncount_M", "G_lnseconds_R", "G_lncount_R"] + [s+"_"+v+"_"+r for s in ("E","P") for r in ("L","M","R") for v in ("d","c")],
        "all_real_fit": False, "action_policy": False, "pre_freeze_seconds": time.perf_counter()-started,
        "input_hash_seconds_nested": inputs.hash_seconds, "input_bytes_hashed": inputs.bytes_hashed})
    # The source/input freeze exists before the first new numerical feature.
    check(study); observe_start = time.perf_counter(); artifacts = {}; pieces = []; rows = []
    for record in manifest["records"]:
        observed = read(path_of(record["original_runs"]))
        result = observe_record(observed, archive(path_of(record["observation_npz"])))
        p = study / "observations/records" / (record["id"] + ".npz")
        save_archive(p, {k:result[k] for k in ("features", "run_E", "run_P")}); artifacts[relative(p)] = digest(p)
        pieces.append(result["features"])
        rows.append({"id": record["id"], "actions": len(result["features"]), "runs": len(result["run_E"]),
                     "P_replay_max_abs_delta": result["P_replay_max_abs_delta"], "P_replay_exact": result["P_replay_exact"]})
    x = np.concatenate(pieces, axis=0); require(x.shape == (len(manifest["cases"]), 18), "All feature rows")
    p = study / "observations/features.npy"
    with p.open("xb") as stream: np.save(stream, x)
    artifacts[relative(p)] = digest(p); p = study / "observations/records.json"; save(p, rows); artifacts[relative(p)] = digest(p)
    save(study / "observations_complete.json", {"status":"complete", "freeze_sha256":digest(study / "freeze.json"), "artifacts":artifacts,
        "records":len(rows), "cases":len(x), "target_contents_read":False, "internal_seconds":time.perf_counter()-observe_start})
    # Existing evaluated action labels are attached only after all features are saved.
    complete_marker(study, "observations_complete.json"); attach_start=time.perf_counter()
    labels = np.full(len(x), -2, int)
    for record in manifest["records"]:
        prior_targets = read(path_of(record["action_targets"]))
        expected = manifest["cases"][record["case_lo"]:record["case_hi"]]
        require(prior_targets["id"] == record["id"] and len(prior_targets["actions"]) == len(expected), "Action target record")
        for offset, (case, action) in enumerate(zip(expected, prior_targets["actions"])):
            require(case["case_id"] == action["case_id"] and all(case[k] == action[k] for k in ("run_index","a_state","b_state","event_start","event_end_exclusive","start","end")), "Exact action-target join")
            labels[record["case_lo"]+offset] = CLASSES[action["target_class"]]
    require(np.all(np.isin(labels, [-1,0,1])), "Complete target assignment")
    artifacts = {}; groups = []
    for fold in manifest["folds"]:
        idx = np.asarray(fold["case_indices"], int); y=labels[idx]; target=np.zeros((len(idx),2))
        active=y>=0; target[np.flatnonzero(active), y[active]]=1.
        p=study / "targets" / f"group_{fold['index']:03d}.npz"
        save_archive(p, {"case_indices":idx, "labels":y, "targets":target}); artifacts[relative(p)]=digest(p)
        groups.append({"group":fold["group"], "cases":len(idx), "strong":int((y==1).sum()), "failure":int((y==0).sum()), "neutral":int((y==-1).sum()), "archive":relative(p)})
    p=study / "targets/groups.json"; save(p,groups); artifacts[relative(p)]=digest(p)
    check(study)
    save(study / "targets_complete.json", {"status":"complete", "freeze_sha256":digest(study / "freeze.json"),
        "observations_complete_sha256":digest(study / "observations_complete.json"), "artifacts":artifacts,
        "groups":len(groups), "cases":len(labels), "proper_losses_evaluated":False, "internal_seconds":time.perf_counter()-attach_start,
        "prepare_internal_seconds_before_last_marker":time.perf_counter()-started})
    return {"status":"prepared", **manifest["counts"]}


def load_training_targets(study, manifest, heldout_group):
    """Load only other represented groups; an all-neutral group has zero loss mass."""
    indices=[]; values=[]; groups=[]; loaded=[]
    for fold in manifest["folds"]:
        if fold["group"] == heldout_group or not fold["fit_required"]: continue
        a=archive(Path(study)/"targets"/f"group_{fold['index']:03d}.npz")
        require(a["case_indices"].tolist() == fold["case_indices"], "Training target row ownership")
        indices.extend(fold["case_indices"]); values.extend(a["targets"]); groups.extend([fold["group"]]*len(a["targets"])); loaded.append(fold["group"])
    return np.asarray(indices,int), np.asarray(values,float).reshape(-1,2), np.asarray(groups), loaded


def fit_one(x, statistics, indices, targets, group_ids, training_groups, columns):
    tick=time.perf_counter()
    selected=head.subset_group_statistics(statistics, np.asarray(columns,int))
    white=head.prepare_whitener(selected, training_groups)
    h=head.transform(x[np.ix_(indices, columns)], white)
    white_seconds=time.perf_counter()-tick; tick=time.perf_counter()
    fitted=head.fit_softmax(h, targets, group_ids, training_groups, backend="numpy")
    fitted["phase_seconds_nested"]={"whitening_and_training_transform":white_seconds,"model_fit":time.perf_counter()-tick}
    return white, fitted


def score(x, white, fitted):
    """Return two logit columns only; no decision threshold or action argmax."""
    require(fitted["report"]["accepted"] is True, "Only accepted original-kernel fits")
    logits=head.transform(x, white) @ fitted["theta"]
    require(np.isfinite(logits).all(), "Finite scores")
    return {"logits":logits, "log_probabilities":logits-logsumexp(logits,axis=1,keepdims=True)}


def fit_predict(study):
    started=time.perf_counter(); study=Path(study).resolve(); manifest,frozen=check(study)
    complete_marker(study,"observations_complete.json"); target_marker=complete_marker(study,"targets_complete.json")
    require(target_marker["observations_complete_sha256"]==digest(study/"observations_complete.json") and not target_marker["proper_losses_evaluated"],"Observation/target barrier")
    destination=study/"fits"; destination.mkdir(exist_ok=False)
    tick=time.perf_counter(); x=np.load(study/"observations/features.npy",allow_pickle=False)
    group_ids=np.asarray([c["fit_group"] for c in manifest["cases"]])
    statistics=head.group_statistics(x,np.ones(len(x)),group_ids)
    phases={"feature_load_and_group_moments":time.perf_counter()-tick,"target_loading":0.,"whitening_and_training_transform":0.,"model_fit":0.,"heldout_score":0.,"output_write_and_hash":0.}
    artifacts={}; fits=[]; predictions=[]; active_report=None; current=None
    try:
        with threadpool_limits(limits=1):
            active_count=0
            for fold in manifest["folds"]:
                if not fold["fit_required"]: continue
                held=fold["group"]; tick=time.perf_counter()
                idx,target,training_ids,represented=load_training_targets(study,manifest,held)
                phases["target_loading"]+=time.perf_counter()-tick
                require(held not in represented and set(represented)==set(statistics)-{held},"Complete held-out action-group exclusion")
                heldidx=np.asarray(fold["case_indices"],int)
                for method,columns in BLOCKS.items():
                    current={"heldout_group":held,"method":method,"fold_index":fold["index"]}
                    white,fitted=fit_one(x,statistics,idx,target,training_ids,represented,columns); active_report=fitted["report"]
                    for phase,value in fitted["phase_seconds_nested"].items(): phases[phase]+=value
                    tick=time.perf_counter()
                    folder=destination/f"group_{fold['index']:03d}"/method; folder.mkdir(parents=True)
                    p=folder/"arrays.npz"; save_archive(p,{"theta":fitted["theta"],**{"whitener_"+k:v for k,v in white.items() if isinstance(v,np.ndarray)}}); artifacts[relative(p)]=digest(p)
                    report={**current,"declared_training_groups":[g for g in manifest["groups"] if g!=held],"represented_training_groups":represented,
                        "training_case_indices":idx.tolist(),"heldout_case_indices":heldidx.tolist(),"columns":columns.tolist(),
                        "whitener_metadata":{k:v for k,v in white.items() if not isinstance(v,np.ndarray)},"kernel_report":active_report,
                        "phase_seconds_nested":fitted["phase_seconds_nested"],
                        "inherited_kernel_field_units":{"training_group_seconds":"number of all training actions","group_support_seconds":"number of decisive training actions"},
                        "arrays":relative(p),"arrays_sha256":digest(p),"targets_complete_sha256":digest(study/"targets_complete.json")}
                    p=folder/"fit.json"; save(p,report); artifacts[relative(p)]=digest(p); fits.append({**current,"report":relative(p)})
                    phases["output_write_and_hash"]+=time.perf_counter()-tick; tick=time.perf_counter()
                    values=score(x[np.ix_(heldidx,columns)],white,fitted)
                    phases["heldout_score"]+=time.perf_counter()-tick; tick=time.perf_counter()
                    p=study/"scores"/f"group_{fold['index']:03d}"/(method+".npz")
                    save_archive(p,{"case_indices":heldidx,**values}); artifacts[relative(p)]=digest(p)
                    predictions.append({**current,"archive":relative(p),"case_count":len(heldidx)})
                    phases["output_write_and_hash"]+=time.perf_counter()-tick
                active_count+=1
                if active_count%20==0: print(f"Completed {active_count} held-out groups, {len(fits)} fits",flush=True)
        require(len(fits)==manifest["counts"]["fits"] and sum(r["case_count"] for r in predictions)==len(manifest["cases"])*4,"All LOGO score rows")
        check(study)
        save(study/"prediction_complete.json",{"status":"complete","freeze_sha256":digest(study/"freeze.json"),"artifacts":artifacts,
            "fits":fits,"predictions":predictions,"skipped_folds":[f for f in manifest["folds"] if not f["fit_required"]],
            "targets_complete_sha256":digest(study/"targets_complete.json"),"proper_losses_evaluated":False,"action_decisions_generated":False,
            "cases":len(manifest["cases"]),"score_rows":len(manifest["cases"])*4,"phases_seconds_nested":phases,
            "artifact_payload_bytes":sum(path_of(p).stat().st_size for p in artifacts),
            "cost_scope":"Nested phases are descriptive parts of the full process timer, never additional process costs.",
            "internal_seconds_before_marker":time.perf_counter()-started})
    except Exception as error:
        save(study/"fit_failure.json",{"status":"failed","current":current,"completed_fits":fits,"completed_predictions":predictions,
            "artifacts":artifacts,"numerical_report":getattr(error,"report",None),"error":str(error),"proper_losses_evaluated":False,
            "phases_seconds_nested":phases,"internal_seconds":time.perf_counter()-started})
        raise
    return {"status":"complete","fits":len(fits),"score_rows":len(manifest["cases"])*4}


def distribution(values):
    return {"n":len(values),"quantiles":np.quantile(values,[0,.25,.5,.75,1],method="linear").tolist() if len(values) else None}


def aggregate(indices, labels, logp, groups):
    idx=np.asarray(indices,int); y=labels[idx]; active=y>=0
    ce=-logp[idx[active],y[active]]
    strong=-logp[idx[y==1],1]; fail=-logp[idx[y==0],0]
    group_values=[]; positive=[]; negative=[]
    for group in sorted(set(groups[idx])):
        chosen=idx[groups[idx]==group]; t=labels[chosen]; d=t>=0
        if d.any(): group_values.append(float(np.mean(-logp[chosen[d],t[d]])))
        if (t==1).any(): positive.append(float(np.mean(-logp[chosen[t==1],1])))
        if (t==0).any(): negative.append(float(np.mean(-logp[chosen[t==0],0])))
    return {"cases":len(idx),"strong":int((y==1).sum()),"failure":int((y==0).sum()),"neutral":int((y==-1).sum()),
        "decisive":int(active.sum()),"conditional_case_mean_CE":float(ce.mean()) if len(ce) else None,
        "conditional_group_mean_CE":float(np.mean(group_values)) if group_values else None,"defined_groups":len(group_values),
        "strong_case_mean_CE":float(strong.mean()) if len(strong) else None,"failure_case_mean_CE":float(fail.mean()) if len(fail) else None,
        "strong_group_mean_CE":float(np.mean(positive)) if positive else None,"failure_group_mean_CE":float(np.mean(negative)) if negative else None,
        "strong_support_groups":len(positive),"failure_support_groups":len(negative),
        "neutral_strong_score_distribution":distribution(np.exp(logp[idx[y==-1],1]))}


def summarize(manifest, labels, probabilities):
    cases=manifest["cases"]; groups=np.asarray([c["fit_group"] for c in cases]); rows=[]
    pools=[("dataset",d,[i for i,c in enumerate(cases) if c["dataset"]==d]) for d in ("klangio","idmt")]
    pools += [("population",p,[i for i,c in enumerate(cases) if c["population"]==p]) for p in sorted({r["population"] for r in manifest["records"]})]
    pools += [("source_group",f["group"],f["case_indices"]) for f in manifest["folds"]]
    pools += [("record",r["id"],list(range(r["case_lo"],r["case_hi"]))) for r in manifest["records"]]
    for level,name,indices in pools:
        for method in HEADS: rows.append({"level":level,"name":name,"method":method,**aggregate(indices,labels,probabilities[method],groups)})
    indexed={(r["level"],r["name"],r["method"]):r for r in rows}; comparisons=[]
    for dataset in ("klangio","idmt"):
        positive_groups=[f["group"] for f in manifest["folds"] if f["group"].startswith(dataset+":") and np.any(labels[f["case_indices"]]==1)]
        for control in ("g","e","p"):
            dual=indexed["dataset",dataset,"ep"]["conditional_group_mean_CE"]; other=indexed["dataset",dataset,control]["conditional_group_mean_CE"]
            delta=None if dual is None or other is None else dual-other
            advantages=[{"group":g,"control_minus_joint_strong_case_CE":indexed["source_group",g,control]["strong_case_mean_CE"]-indexed["source_group",g,"ep"]["strong_case_mean_CE"]} for g in positive_groups]
            omitted=[{"omitted_group":r["group"],"remaining_groups":len(advantages)-1,
                "mean_advantage":float(np.mean([q["control_minus_joint_strong_case_CE"] for q in advantages if q["group"]!=r["group"]])) if len(advantages)>1 else None} for r in advantages]
            comparisons.append({"dataset":dataset,"control":control,"joint_minus_control_group_CE":delta,
                "primary_lower":delta is not None and delta < -EPS,"strong_group_advantages":advantages,
                "fraction_strong_groups_positive":sum(r["control_minus_joint_strong_case_CE"]>EPS for r in advantages)/len(advantages) if advantages else None,
                "delete_one_strong_group":omitted,"positive_case_check":len(advantages)>1 and all(r["mean_advantage"]>EPS for r in omitted)})
    return {"rows":rows,"comparisons":comparisons,"primary_all_six":all(r["primary_lower"] for r in comparisons),
        "positive_check_all_six":all(r["positive_case_check"] for r in comparisons),"new_action_policy":False,
        "scope":"Conditional strong-versus-failure discrimination only. Neutral outcomes have no loss target. Delete-one-group checks do not establish statistical adequacy, fresh generalization or safe simultaneous editing."}


def evaluate(study):
    started=time.perf_counter(); study=Path(study).resolve(); manifest,frozen=check(study)
    marker=completed_predictions(study,manifest)
    labels=np.full(len(manifest["cases"]),-2,int)
    for fold in manifest["folds"]:
        a=archive(study/"targets"/f"group_{fold['index']:03d}.npz"); labels[a["case_indices"]]=a["labels"]
    logp={h:np.full((len(labels),2),np.nan) for h in HEADS}
    for row in marker["predictions"]:
        a=archive(path_of(row["archive"])); logp[row["method"]][a["case_indices"]]=a["log_probabilities"]
    require(np.all(np.isin(labels,[-1,0,1])) and all(np.isfinite(p).all() for p in logp.values()),"All case scores and target inventory")
    destination=study/"evaluation"; destination.mkdir(exist_ok=False); report=summarize(manifest,labels,logp)
    save(destination/"summaries.json",report)
    cases=[{**case,"class":int(labels[i]),"head":h,"log_probabilities":logp[h][i].tolist(),
            "conditional_loss":float(-logp[h][i,labels[i]]) if labels[i]>=0 else None} for i,case in enumerate(manifest["cases"]) for h in HEADS]
    save(destination/"cases.json",cases)
    check(study)
    save(study/"evaluation_complete.json",{"status":"complete","freeze_sha256":digest(study/"freeze.json"),
        "prediction_complete_sha256":digest(study/"prediction_complete.json"),"artifacts":{relative(p):digest(p) for p in destination.iterdir()},
        "cases":len(labels),"score_rows":len(cases),"primary_all_six":report["primary_all_six"],"positive_check_all_six":report["positive_check_all_six"],
        "new_action_policy":False,"internal_seconds_before_marker":time.perf_counter()-started})
    return {"status":"complete","cases":len(labels),"score_rows":len(cases)}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument("stage",choices=("prepare","fit_predict","evaluate"))
    parser.add_argument("--study",type=Path,default=DEFAULT); parser.add_argument("--test-record",type=Path)
    args=parser.parse_args(); start=time.perf_counter()
    try: result=prepare(args.study,test_record=args.test_record) if args.stage=="prepare" else globals()[args.stage](args.study)
    except Exception as error:
        if args.study.exists() and not (args.study/(args.stage+"_failure.json")).exists():
            save(args.study/(args.stage+"_failure.json"),{"status":"failed","error":str(error),"stage":args.stage,"wall_seconds":time.perf_counter()-start})
        raise
    print(result)
