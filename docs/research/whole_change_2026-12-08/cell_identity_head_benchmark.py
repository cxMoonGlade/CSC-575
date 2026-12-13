"""One fixed synthetic size check; no study data, fitting or model selection."""
from pathlib import Path
import hashlib
import json
import time

import numpy as np
from threadpoolctl import threadpool_limits

import cell_identity_head as head

ROOT = Path(__file__).resolve().parents[3]
DEST = ROOT / "results/whole_change/cell_identity_synthetic_benchmark"


def main():
    started = time.perf_counter()
    DEST.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(20261208)
    n, d, c = 38567, 780, 24
    tick = time.perf_counter()
    x = rng.normal(size=(n, d))
    seconds = 1+np.arange(n)%5/5
    groups = np.array([f"synthetic:{i%145:03d}" for i in range(n)])
    targets = np.zeros((n, c))
    targets[np.arange(n), np.arange(n)%c] = .75*seconds
    targets[np.arange(n), (np.arange(n)+1)%c] = .25*seconds
    generation = time.perf_counter()-tick
    tick = time.perf_counter()
    stats = head.group_statistics(x, seconds, groups)
    statistics_seconds = time.perf_counter()-tick
    tick = time.perf_counter()
    whitener = head.prepare_whitener(stats, sorted(stats))
    whitening_seconds = time.perf_counter()-tick
    tick = time.perf_counter()
    h = head.transform(x, whitener)
    transform_seconds = time.perf_counter()-tick
    weighted = head.prepare_targets(targets, groups, sorted(stats))["targets"]
    theta = rng.normal(0,.01,size=h.shape[1]*c)
    tick = time.perf_counter()
    numpy_objective = head.make_objective(h,weighted,"numpy")
    numpy_setup = time.perf_counter()-tick
    with threadpool_limits(limits=1):
        tick = time.perf_counter()
        cpu_loss,cpu_grad = numpy_objective(theta)
        numpy_evaluation = time.perf_counter()-tick
    tick = time.perf_counter()
    import torch
    import scipy
    import_seconds = time.perf_counter()-tick
    torch.set_num_threads(1)
    if not torch.cuda.is_available():
        raise RuntimeError("The requested synthetic CUDA comparison requires CUDA")
    tick = time.perf_counter()
    warm_x=torch.ones((16,8),dtype=torch.float64,device="cuda")
    _=torch.logsumexp(warm_x@torch.ones((8,24),dtype=torch.float64,device="cuda"),dim=1)
    torch.cuda.synchronize()
    warmup_seconds=time.perf_counter()-tick
    tick=time.perf_counter()
    gpu_objective=head.make_objective(h,weighted,"torch")
    torch.cuda.synchronize()
    gpu_setup=time.perf_counter()-tick
    tick=time.perf_counter()
    gpu_loss,gpu_grad=gpu_objective(theta)
    torch.cuda.synchronize()
    gpu_evaluation=time.perf_counter()-tick
    loss_difference=abs(cpu_loss-gpu_loss)
    gradient_difference=float(np.max(np.abs(cpu_grad-gpu_grad)))
    np.testing.assert_allclose(gpu_loss,cpu_loss,rtol=1e-12,atol=1e-10)
    np.testing.assert_allclose(gpu_grad,cpu_grad,rtol=1e-10,atol=1e-10)
    with threadpool_limits(limits=1):
        w=seconds/np.array([stats[k]["T"] for k in groups])/145
        moment=h.T@(w[:,None]*h)
    moment_error=float(np.max(np.abs(moment-np.eye(h.shape[1]))))
    assert moment_error < 1e-10
    result=dict(status="passed",scope="Synthetic arrays only; one full objective/gradient per backend, no optimization fit, real features, reference labels or held-out outcomes.",
        seed=20261208,N=n,d=d,classes=c,groups=145,rank=whitener["rank"],rank_tol=whitener["tol"],
        empirical_whitened_moment_max_error=moment_error,
        objective_abs_difference=loss_difference,gradient_max_abs_difference=gradient_difference,
        seconds=dict(generation=generation,group_statistics=statistics_seconds,prepare_whitener=whitening_seconds,
                     transform=transform_seconds,numpy_setup=numpy_setup,numpy_objective_gradient=numpy_evaluation,
                     torch_and_scipy_import=import_seconds,cuda_small_warmup=warmup_seconds,
                     cuda_setup_and_transfer=gpu_setup,cuda_objective_gradient=gpu_evaluation),
        per_fit_gpu_setup_crossover_evaluations=(gpu_setup-numpy_setup)/(numpy_evaluation-gpu_evaluation) if numpy_evaluation>gpu_evaluation else None,
        environment=dict(numpy=np.__version__,scipy=scipy.__version__,torch=torch.__version__,device=torch.cuda.get_device_name(),cpu_threads=1),
        wall_seconds_before_write=time.perf_counter()-started,
        sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (Path(__file__),Path(head.__file__))},
        interpretation="A synthetic timing is not an observed fit runtime or a guarantee for repeated solves. Backend selection, if made, must precede real fits and cannot depend on held-out quality.")
    (DEST/"run.json").write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+"\n")
    print(json.dumps(result,sort_keys=True))


if __name__=="__main__":
    main()
