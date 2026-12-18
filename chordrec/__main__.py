# Write guitar chord labels and their start and end times in seconds.

import argparse
import csv
import json
from pathlib import Path

from .note_predict import recognize


def main():
    parser = argparse.ArgumentParser(
        prog="python -m chordrec",
        description="Write guitar chord labels and their start and end times in seconds.",
    )
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New directory for prediction.csv")
    parser.add_argument("--network", type=Path, help="Klangio source and checkpoint directory")
    parser.add_argument("--fit", type=Path, help="Saved sequence coefficients for --network")
    args = parser.parse_args()
    if args.fit and not args.network:
        parser.error("--fit requires --network")
    if args.output.exists():
        parser.error("Choose a new output directory")

    fit = json.loads(args.fit.read_text()) if args.fit else None
    intervals = recognize(args.audio, network=args.network, fit=fit)
    args.output.mkdir(parents=True)
    with (args.output / "prediction.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("start", "end", "label"))
        writer.writerows(intervals)


if __name__ == "__main__":
    main()
