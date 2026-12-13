"""One predeclared full-size synthetic R3 fit, with first-failure preservation."""
from pathlib import Path
import hashlib
import json
import resource
import shutil
import time
import traceback

import numpy as np
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits

import cell_identity_head_r3 as head

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
RECIPE = HERE/"cell_identity_head_r2_synthetic_recipe.json"
DEST = ROOT/"results/whole_change/cell_identity_r3_synthetic_fit"
PRIOR_INPUTS = ROOT/"results/whole_change/cell_identity_r2_synthetic_fit/generated_inputs.json"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def array_hash(value):
    value = np.ascontiguousarray(value)
    digest = hashlib.sha256(json.dumps([str(value.dtype),list(value.shape)],separators=(",",":")).encode())
    digest.update(memoryview(value).cast("B"))
    return digest.hexdigest()


def save(path,value):
    with path.open("x") as stream:
        json.dump(value,stream,indent=2,sort_keys=True,allow_nan=False)
        stream.write("\n")


def snapshot_sources(paths,destination):
    sources = {str(path.relative_to(ROOT)):sha(path) for path in paths}
    for path in paths:
        name = "prior_generated_inputs.json" if path.resolve() == PRIOR_INPUTS.resolve() else path.name
        shutil.copy2(path,destination/name)
    return sources


def main():
    started = time.perf_counter()
    DEST.mkdir(parents=True,exist_ok=False)
    paths = (Path(__file__),Path(head.__file__),RECIPE,HERE/"cell_identity_head.py",
             HERE/"cell_identity_head_r2.py",HERE/"cell_identity_head_r2_synthetic_fit.py",
             ROOT/"tests/test_cell_identity_head_r3.py",PRIOR_INPUTS)
    sources = snapshot_sources(paths,DEST)
    recipe = json.loads(RECIPE.read_text())
    save(DEST/"attempt.json",{"status":"started","sources":sources,"recipe":recipe,"actual_data_read":False,
         "recipe_role":"Exact R2 data construction reused; optimizer metadata is superseded only by R3 OPTIONS.",
         "optimizer_options":head.OPTIONS})
    phase = "construction"
    costs = {}
    try:
        import torch
        import scipy
        if not torch.cuda.is_available(): raise RuntimeError("Fixed synthetic backend requires CUDA")
        torch.set_num_threads(1)
        n,d,c,g = 38567,780,24,145
        assert (recipe["N"],recipe["feature_dimension"],recipe["classes"],recipe["groups"],recipe["seed"]) == (n,d,c,g,20261208)
        rng = np.random.default_rng(20261208)
        tick = time.perf_counter()
        with threadpool_limits(limits=1):
            x = rng.standard_normal((n,d))
            teacher = rng.standard_normal((d,c))/np.sqrt(d)
            seconds = 1+(np.arange(n)%5)/5
            groups = np.asarray([f"synthetic:{j%g:03d}" for j in range(n)])
            logits = x@teacher
            target = seconds[:,None]*np.exp(logits-logsumexp(logits,axis=1)[:,None])
        costs["construction_seconds"] = time.perf_counter()-tick
        tick = time.perf_counter()
        generated = {name:{"shape":list(value.shape),"dtype":str(value.dtype),"array_sha256":array_hash(value)}
                     for name,value in (("X",x),("teacher",teacher),("cell_seconds",seconds),("groups",groups),("target_seconds",target))}
        save(DEST/"generated_inputs.json",generated)
        if generated != json.loads(PRIOR_INPUTS.read_text()):
            raise ValueError("Fixed synthetic arrays differ from the preserved R2 construction")
        costs["generated_input_hash_seconds"] = time.perf_counter()-tick
        phase = "original_whitening"
        tick = time.perf_counter();stats = head.group_statistics(x,seconds,groups)
        costs["group_statistics_seconds"] = time.perf_counter()-tick
        tick = time.perf_counter();whitener = head.prepare_whitener(stats,sorted(stats))
        costs["whitening_seconds"] = time.perf_counter()-tick
        tick = time.perf_counter();h = head.transform(x,whitener)
        costs["transform_seconds"] = time.perf_counter()-tick
        phase = "single_R3_fit"
        tick = time.perf_counter()
        fitted = head.fit_softmax(h,target,groups,sorted(stats),backend="torch")
        costs["fit_outer_seconds"] = time.perf_counter()-tick
        phase = "saved_fit_verification"
        with (DEST/"fit_arrays.npz").open("xb") as stream:
            np.savez(stream,theta=fitted["theta"],**{f"whitener_{key}":value for key,value in whitener.items() if isinstance(value,np.ndarray)})
        save(DEST/"fit.json",{"report":fitted["report"],"whitener_metadata":{key:value for key,value in whitener.items() if not isinstance(value,np.ndarray)}})
        if any(sha(ROOT/name)!=expected for name,expected in sources.items()):
            raise RuntimeError("Source or fixed recipe changed during the fit")
        result = {"status":"passed","recipe_sha256":sources[str(RECIPE.relative_to(ROOT))],"sources":sources,
                  "construction_arrays_exact_R2":True,
                  "recipe_role":"Exact R2 data construction reused; optimizer metadata is superseded only by R3 OPTIONS.",
                  "generated_inputs_sha256":sha(DEST/"generated_inputs.json"),
                  "fit_report_sha256":sha(DEST/"fit.json"),"fit_arrays_sha256":sha(DEST/"fit_arrays.npz"),
                  "N":n,"d":d,"classes":c,"groups":g,"rank":whitener["rank"],
                  "options":head.OPTIONS,"grad_inf":fitted["report"]["grad_inf"],
                  "optimizer_message":fitted["report"]["message"],"iterations":fitted["report"]["iterations"],
                  "evaluations":fitted["report"]["evaluations"],"objective":fitted["report"]["objective"],
                  "backend_gradient_max_abs_difference":fitted["report"]["backend_gradient_max_abs_difference"],
                  "seconds":costs,"wall_seconds_before_run_write":time.perf_counter()-started,
                  "max_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  "environment":{"numpy":np.__version__,"scipy":scipy.__version__,"torch":torch.__version__,
                                 "device":torch.cuda.get_device_name(),"cpu_threads":1},
                  "actual_data_read":False,"candidate_predictions_evaluated":False,
                  "interpretation":"One fixed synthetic R3 optimizer validation on exactly the R2 arrays, not efficacy evidence or a guarantee for real fits. No competing recipe, warm start, restart or alternate solver was run."}
        save(DEST/"run.json",result)
        print(json.dumps({key:result[key] for key in ("status","rank","iterations","evaluations","grad_inf")}))
    except Exception as error:
        save(DEST/"run.json",{"status":"failed","phase":phase,"sources":sources,"recipe":recipe,
             "error_type":type(error).__name__,"error":str(error),"traceback":traceback.format_exc(),
             "numerical_report":getattr(error,"report",None),"seconds":costs,
             "wall_seconds_before_failure_write":time.perf_counter()-started,
             "max_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
             "actual_data_read":False,"candidate_predictions_evaluated":False})
        raise


if __name__ == "__main__":
    main()
