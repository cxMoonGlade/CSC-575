"""Learn which of two proposed chords to use when they disagree."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax

from population import identifiers, load_main, score, summary, write_csv
from chordrec.model import chord_templates
from rescore import mean_chroma

CUES = ("neural_gap", "acoustic_gap", "neural_advantage", "acoustic_advantage",
        "mean_neural_gap", "mean_acoustic_gap", "agreement_rate")
SIZES = {"fixed": 0, "local": 4, "adaptive": len(CUES)}
METHODS = ("neural", "acoustic", *SIZES)


def winner_gap(scores):
    ordered = np.sort(scores, axis=1)
    return ordered[:, -1] - ordered[:, -2]


def evidence(network, acoustic):
    """Compare the winners on the same strum grid. Pool context within one file."""
    neural = network.argmax(axis=1)
    template = acoustic.argmax(axis=1)
    i = np.arange(len(neural))
    g, h = winner_gap(network), winner_gap(acoustic)
    local = np.column_stack((g, h, network[i, neural] - network[i, template],
                            acoustic[i, template] - acoustic[i, neural]))
    context = [g.mean(), h.mean(), np.mean(neural == template)]
    x = np.column_stack((local, np.broadcast_to(context, (len(neural), 3))))
    return neural, template, x


def targets(seconds, neural, acoustic):
    """Allocate covered disagreement time to network, template or neither."""
    i = np.flatnonzero(neural != acoustic)
    a, b = seconds[i, neural[i]], seconds[i, acoustic[i]]
    y = np.zeros((len(seconds), 3))
    y[i] = np.column_stack((a, b, np.maximum(0, seconds[i].sum(axis=1) - a - b)))
    return y


def objective(weights, x, seconds):
    log_p = log_softmax(x @ weights.reshape(-1, 3), axis=1)
    loss = -np.sum(seconds * log_p) + 0.5 * (weights @ weights)
    residual = np.exp(log_p) * seconds.sum(axis=1, keepdims=True) - seconds
    return loss, (x.T @ residual).ravel() + weights


def design(x, mean, scale):
    return np.column_stack((np.ones(len(x)), (x[:, :len(mean)] - mean) / scale))


def fit(x, seconds, size):
    """Standardize on training disagreements and fit one three-outcome softmax."""
    x = x[:, :size]
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1e-12] = 1
    inputs = design(x, mean, scale)
    result = minimize(objective, np.zeros(3 * (size + 1)), args=(inputs, seconds),
                      method="L-BFGS-B", jac=True, options=dict(ftol=1e-14, maxiter=500))
    grad = float(np.max(np.abs(result.jac)))
    if not result.success or not np.isfinite(result.fun) or grad > 1e-6 * seconds.sum():
        raise RuntimeError(f"Fit failed, gradient {grad}")
    return dict(cues=CUES[:size], mean=mean.tolist(), scale=scale.tolist(),
                weights=result.x.reshape(-1, 3).tolist(), loss=result.fun,
                iterations=result.nit, gradient_inf=grad)


def select(neural, acoustic, x, model):
    scores = design(x, model["mean"], model["scale"]) @ model["weights"]
    return np.where(scores[:, 1] > scores[:, 0], acoustic, neural)


def load(data, record):
    file = record["id"] + ".npz"
    with np.load(data / "stage3/observations" / file) as obs:
        times, network = obs["times"], obs["neural"]
        np.testing.assert_array_equal(network.argmax(axis=1), obs["original"])
    with np.load(data / "stage1/population/features" / file) as frames:
        chroma = mean_chroma(frames["edges"], frames["chroma"], times)
    with np.load(data / "stage3/targets" / file) as labels:
        seconds = labels["target_seconds"]
    if (not len(times) or seconds.shape != network.shape or np.any(seconds < 0)
            or not np.isfinite(seconds).all()):
        raise ValueError(file)
    np.testing.assert_allclose(seconds.sum(), record["event_support_seconds"], atol=1e-7, rtol=0)
    neural, acoustic, x = evidence(network, chroma @ chord_templates().T)
    if not np.isfinite(x).all() or not np.all(chroma.any(axis=1)):
        raise ValueError(f"Missing evidence in {file}")
    return times, neural, acoustic, x, targets(seconds, neural, acoustic)


def fit_fold(records, files, fold):
    train = [r for r in records if r["fold"] != fold]
    test = [r for r in records if r["fold"] == fold]
    groups = sorted({r["fit_group"] for r in train})
    if not test or set(groups).intersection(r["fit_group"] for r in test):
        raise ValueError("Expected disjoint source groups")
    x, y = [np.concatenate([files[r["id"]][k] for r in train]) for k in (3, 4)]
    valid = y.sum(axis=1) > 0
    return dict(fold=fold, training_groups=groups, heldout_records=[r["id"] for r in test],
                training_seconds=float(y.sum()), outcomes=["neural", "acoustic", "neither"],
                models={name: fit(x[valid], y[valid], k) for name, k in SIZES.items()})


def run(main, data, output):
    model = load_main(main)
    records = json.loads((data / "stage3/manifest.json").read_text())["records"]
    files = {r["id"]: load(data, r) for r in records}
    if len(files) != len(records) or {r["fold"] for r in records} != set(range(5)):
        raise ValueError("Expected unique recordings in the original five folds")
    fits = [fit_fold(records, files, f) for f in range(5)]
    output.mkdir(parents=True, exist_ok=False)
    for subdir in ("fits", "decisions"):
        (output / subdir).mkdir()
    for item in fits:
        (output / f"fits/fold_{item['fold']}.json").write_text(json.dumps(item, indent=2) + "\n")

    metrics = {name: {} for name in METHODS}
    rows, strata = [], {}
    for r in records:
        key, dataset = r["id"], r["dataset"]
        times, neural, acoustic, x, y = files[key]
        paths = dict(neural=neural, acoustic=acoustic)
        for name, params in fits[r["fold"]]["models"].items():
            paths[name] = select(neural, acoustic, x, params)
        np.savez_compressed(output / "decisions" / f"{key}.npz", times=times, cues=x, **paths)
        row = dict(**identifiers(r), scoreable_seconds=r["full_support_seconds"])
        for name, path in paths.items():
            pred = model.intervals(times, path, r["duration"])
            m = metrics[name][key] = score(main, r, pred)
            row[name + "_seconds"] = m["correct_seconds"]
            switched = path != neural
            row[name + "_recovered"] = y[switched, 1].sum()
            row[name + "_spoiled"] = y[switched, 0].sum()
            delta = row[name + "_seconds"] - row["neural_seconds"]
            np.testing.assert_allclose(delta, row[name + "_recovered"] - row[name + "_spoiled"], atol=1e-6, rtol=0)
        rows.append(row)

        # These bins describe the two sources. They play no role in fitting.
        high = x[:, :2] >= np.median(x[:, :2], axis=0)
        for g, h in np.ndindex(2, 2):
            idx = (high[:, 0] == g) & (high[:, 1] == h)
            edited = idx & (paths["adaptive"] != neural)
            counts = strata.setdefault((dataset, g, h), np.zeros(6))
            counts += np.r_[y[idx].sum(axis=0), y[edited].sum(axis=0)]

    totals = [summary(ds, name, records, metrics[name])
              for ds in ("idmt", "klangio") for name in METHODS]
    fields = ("neural_only", "acoustic_only", "neither", "spoiled", "recovered", "edited_neither")
    bins = [dict(dataset=ds, neural_high=g, acoustic_high=h, **dict(zip(fields, counts)))
            for (ds, g, h), counts in sorted(strata.items())]
    for name, items in (("summary", totals), ("per_recording", rows), ("strata", bins)):
        write_csv(output / f"{name}.csv", items)
    for row in totals:
        print(row["dataset"], row["method"], f"{row['duration_accuracy']:.4%}",
              row["stable_switches"], row["change_matches"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("main", "data", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    run(args.main, args.data, args.output)

