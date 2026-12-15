"""Score framewise Stage 1 on both splits of the original synthetic study."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from importlib.util import module_from_spec, spec_from_file_location
import os
from pathlib import Path
import sys
import time

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[variable] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from chordrec.controlled import add_rates, aggregate, paired_results, read_json, sha256, verify
from chordrec.controlled_metrics import frame_statistics, transition_statistics
from chordrec.model import LABELS
from chordrec.run import ROOT, save_csv, save_json
from chordrec.synthetic import synthesize

STUDY = ROOT / "results/controlled_study"


def load_stage1(path, design):
    global stage1, protocol
    spec = spec_from_file_location("stage1_templates", path)
    stage1 = module_from_spec(spec)
    spec.loader.exec_module(stage1)
    if tuple(stage1.LABELS) != LABELS or stage1.SR != design["sample_rate"]:
        raise ValueError("Check the label order and sample rate against the original study")
    protocol = design


def evaluate(record):
    # The original mono FLOAT WAV files preserve these float32 samples exactly.
    samples, reference, _ = synthesize(record, protocol)
    if samples.dtype != np.float32 or samples.ndim != 1:
        raise ValueError("Expected mono float32 samples")
    duration = len(samples) / stage1.SR
    edges, chroma = stage1.features(samples, stage1.SR)
    path = stage1.decode(chroma)
    times = np.arange(len(path)) * stage1.HOP / stage1.SR
    expected = np.r_[0, times[:-1] + np.diff(times) / 2, duration]
    np.testing.assert_allclose(edges, expected, atol=1e-12, rtol=0)

    margin = protocol["interior_margin_seconds"]
    stats = frame_statistics(times, chroma.T, {"raw": path}, reference, duration,
                             interior_margin=margin, tie_tolerance=protocol["tie_tolerance"])
    rows = [add_rates({**record, "method": "fmp", **stat}) for stat in stats]
    events = transition_statistics(times, path, reference, duration,
                                   tolerance=protocol["transition_tolerance_seconds"])
    for region, trim in (("all", 0), ("interior", margin)):
        scored = sum(r["scoreable_seconds"] for r in rows if r["region"] == region)
        total = sum(end - start - 2 * trim for start, end, _ in reference)
        np.testing.assert_allclose(scored, total, atol=1e-10, rtol=0)
    return rows, {**record, "method": "fmp", "decoder": "raw", "audio_seconds": duration, **events}


def summarize(output, rows, transitions, counts):
    keys = ("split", "method", "decoder", "reference_quality", "region", "timbre", "third", "seventh")
    save_csv(output / "per_sequence.csv", rows)
    save_csv(output / "transitions.csv", transitions)
    save_csv(output / "condition_summary.csv", aggregate(rows, keys))
    for field in ("bank", "register"):
        save_csv(output / f"by_{field}.csv", aggregate(rows, (*keys, field)))
    pairs, changes = [], []
    for split in counts:
        pairs.extend({"split": split, **pair} for pair in paired_results(
            [r for r in rows if r["split"] == split]))
        for kind in ("root", "quality"):
            totals = {field: sum(t[f"{kind}_{field}"] for t in transitions if t["split"] == split)
                      for field in ("reference_changes", "predicted_changes", "change_matches",
                                    "change_misses", "false_switches")}
            ref, pred, hits = (totals[k] for k in ("reference_changes", "predicted_changes", "change_matches"))
            changes.append(dict(split=split, kind=kind, **totals,
                                precision=hits / pred if pred else None, recall=hits / ref if ref else None,
                                f1=2 * hits / (ref + pred) if ref + pred else None))
    save_csv(output / "transition_summary.csv", changes)
    save_csv(output / "paired_contrasts.csv", pairs)
    summary = aggregate(rows, ("split", "method", "decoder", "region"))
    for row in summary:
        # Each sequence contributes a separate row for major and minor chords.
        row["sequences"] = counts[row["split"]]
        row["duration_accuracy"] = row["correct_seconds"] / row["scoreable_seconds"]
        np.testing.assert_allclose(row["chord_error_rate"], row["root_error_rate"] + row["quality_error_rate"])
        print(row["split"], row["region"], f'{row["duration_accuracy"]:.4%}')
    save_csv(output / "summary.csv", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main", type=Path, required=True, help="Checkout containing Stage 1")
    parser.add_argument("--output", type=Path, required=True, help="New results directory")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    design, _, frozen = verify(STUDY)
    records = read_json(STUDY / "manifest.json")
    counts = Counter(r["split"] for r in records)
    if counts != {s: frozen[s + "_sequences"] for s in ("development", "confirmation")}:
        raise ValueError("Unexpected split sizes")
    templates = args.main.resolve() / "chordrec/templates.py"
    digest = sha256(templates)
    args.output.mkdir(parents=True)
    started = time.perf_counter()
    rows, transitions = [], []
    with ProcessPoolExecutor(args.workers, initializer=load_stage1, initargs=(templates, design)) as pool:
        for i, (stats, event) in enumerate(pool.map(evaluate, records, chunksize=8), 1):
            rows.extend(stats)
            transitions.append(event)
            if i % 216 == 0:
                print(f"{i}/{len(records)} sequences", flush=True)
    if verify(STUDY)[2] != frozen or sha256(templates) != digest:
        raise ValueError("The study or Stage 1 changed during the run")
    summarize(args.output, rows, transitions, counts)
    save_json(args.output / "run.json", dict(
        sequences=counts, templates_sha256=digest, script_sha256=sha256(__file__),
        protocol_sha256=sha256(STUDY / "protocol.json"), manifest_sha256=frozen["manifest_sha256"],
        interior_margin_seconds=design["interior_margin_seconds"],
        transition_tolerance_seconds=design["transition_tolerance_seconds"],
        workers=args.workers, wall_seconds=time.perf_counter() - started))


if __name__ == "__main__":
    main()
