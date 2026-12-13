"""Recognize guitar chords and export their start and end times in seconds."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from .templates import LABELS, decode, features


def recognize(audio, method="projection", *, network=None, fit=None):
    if network is None:
        times, chroma, rms, duration = features(audio, method)
        starts = np.r_[0., (times[:-1] + times[1:]) / 2]
        path = decode(chroma, rms, sevenths=method == "seventh")
    else:
        from .neural import neural_events

        starts, scores = neural_events(audio, network)
        duration = sf.info(audio).duration
        if fit is None:
            path = scores.argmax(axis=1)
        else:
            from .structured_sequence import predict, projection_ranks

            ranks = projection_ranks(features(audio), starts)
            path = predict(scores, ranks, fit["theta"], fit["center"]["mean"])

    # Neural labels start at strums. Before the first strum the label is N.
    changes = [(0., "N")]
    for start, index in zip(starts, path):
        label = LABELS[index]
        if start == changes[-1][0]:
            changes[-1] = (float(start), label)
        elif label != changes[-1][1]:
            changes.append((float(start), label))
    return [(start, end, label) for (start, label), (end, _) in
            zip(changes, changes[1:] + [(duration, None)]) if end > start]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New directory for prediction.csv")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--method", choices=("projection", "long", "nnls", "seventh"), default="projection")
    mode.add_argument("--network", type=Path, help="Klangio source and checkpoint directory")
    parser.add_argument("--fit", type=Path, help="Optional sequence coefficients for --network")
    args = parser.parse_args()
    if args.fit and not args.network:
        parser.error("--fit requires --network")
    if args.output.exists():
        parser.error("Choose a new output directory")
    fit = json.loads(args.fit.read_text()) if args.fit else None
    intervals = recognize(args.audio, args.method, network=args.network, fit=fit)
    args.output.mkdir(parents=True)
    with (args.output / "prediction.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("start", "end", "label"))
        writer.writerows(intervals)


if __name__ == "__main__":
    main()
