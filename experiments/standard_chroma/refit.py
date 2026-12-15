"""Fit the original two sequence models after replacing their chroma input."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path
import shutil

import numpy as np

from population import STUDY, identifiers, load_main, write_csv
from chordrec.structured_sequence import METHODS, fit_fold


def prepare(main, stage1, study):
    records = json.loads((STUDY / "manifest.json").read_text())["records"]
    if {r["fold"] for r in records} != set(range(5)):
        raise ValueError("Expected the original five folds")
    model = load_main(main)
    study.mkdir(parents=True)
    shutil.copyfile(STUDY / "manifest.json", study / "manifest.json")
    shutil.copytree(STUDY / "targets", study / "targets")
    (study / "observations").mkdir()
    for method in METHODS:
        (study / "predictions" / method).mkdir(parents=True)
    rows = []
    for record in records:
        name = record["id"] + ".npz"
        with np.load(STUDY / "observations" / name) as data:
            times, neural, original = data["times"], data["neural"], data["original"]
        np.testing.assert_array_equal(neural.argmax(axis=1), original)
        with np.load(stage1 / "features" / name) as data:
            np.testing.assert_allclose(data["edges"][-1], record["duration"], atol=1e-7, rtol=0)
            rank = model.change_ranks(data["edges"], data["chroma"], times)
        np.savez_compressed(study / "observations" / name, times=times, neural=neural,
                            original=original, rank=rank)
        rows.append(dict(**identifiers(record), strums=len(times),
                         edges=len(rank), missing=int(np.isnan(rank).sum())))
    write_csv(study / "counts.csv", rows)


def run_fold(fold, study):
    records = json.loads((study / "manifest.json").read_text())["records"]
    train = [r for r in records if r["fold"] != fold]
    fits, paths = fit_fold(study, fold)
    rows = []
    for method, fit in fits.items():
        fit.update(feature="chroma_stft_fmp", training_records=sorted(r["id"] for r in train),
                   training_groups=sorted({r["fit_group"] for r in train}),
                   heldout_records=sorted(paths[method]))
        filename = f"fold_{fold}_{method}.json"
        original = json.loads((STUDY / "predictions" / filename).read_text())
        for field in ("training_records", "training_groups", "heldout_records"):
            if sorted(original[field]) != fit[field]:
                raise ValueError(f"Changed membership in {field} for {filename}")
        (study / "predictions" / filename).write_text(json.dumps(fit, indent=2, sort_keys=True) + "\n")
        for key, path in paths[method].items():
            name = key + ".npz"
            with np.load(study / "observations" / name) as data:
                times = data["times"]
            with np.load(STUDY / "predictions" / method / name) as data:
                np.testing.assert_array_equal(times, data["times"])
                if method == METHODS[0]:
                    np.testing.assert_array_equal(path, data["path"])
            np.savez_compressed(study / "predictions" / method / name, times=times, path=path,
                                theta=fit["theta"])
        alpha, beta, gamma = fit["theta"]
        rows.append(dict(fold=fold, method=method, train_groups=len(fit["training_groups"]),
                         train_files=len(train), heldout_files=len(paths[method]),
                         center=fit["center"]["mean"], alpha=alpha, beta=beta, gamma=gamma,
                         residual=fit["projected_gradient_inf"], accepted=fit["accepted"]))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main", type=Path, required=True)
    parser.add_argument("--stage1", type=Path, required=True)
    parser.add_argument("--study", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.main, args.stage1, args.study)
    with ProcessPoolExecutor(5) as pool:
        rows = [row for fold in pool.map(partial(run_fold, study=args.study), range(5)) for row in fold]
    write_csv(args.study / "fits.csv", rows)
    for row in rows:
        print(row)
