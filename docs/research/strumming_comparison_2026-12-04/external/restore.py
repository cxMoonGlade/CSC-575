"""Restore or verify the pinned inference source and published checkpoint."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import urllib.request


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[3]


def git_blob_hash(data):
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def ensure_file(path, url, expected, hash_function, verify_only):
    if path.exists():
        data = path.read_bytes()
    else:
        if verify_only:
            raise FileNotFoundError(path)
        request = urllib.request.Request(url, headers={"User-Agent": "CSC575-reproduction"})
        with urllib.request.urlopen(request, timeout=120) as response:
            data = response.read()
    if hash_function(data) != expected:
        raise ValueError(f"Source hash mismatch: {path}")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as output:
            output.write(data)
    return len(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=PROJECT.parent / "external/strumming-model")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    source = json.loads((HERE / "source.json").read_text())
    files = json.loads((HERE / "source-files.json").read_text())
    base = f"https://raw.githubusercontent.com/{source['repository']}/{source['commit']}"
    for row in files:
        ensure_file(args.destination / row["path"], f"{base}/{row['path']}",
                    row["sha"], git_blob_hash, args.verify_only)
    checkpoint = args.destination / "checkpoints/wc/step=19000-f1=0.8225.ckpt"
    size = ensure_file(checkpoint, source["checkpoint_url"], source["checkpoint_sha256"],
                       lambda data: hashlib.sha256(data).hexdigest(), args.verify_only)
    if size != source["checkpoint_bytes"]:
        raise ValueError("Checkpoint size differs from its LFS pointer")
    if not args.verify_only:
        for name in ("source.json", "source-files.json", "requirements-inference-lock.txt",
                     "run_development.py", "run_confirmation.py"):
            target = args.destination / name
            if target.exists():
                if target.read_bytes() != (HERE / name).read_bytes():
                    raise FileExistsError(f"Preserving different local file: {target}")
            else:
                shutil.copyfile(HERE / name, target)
    print(f"Verified {len(files)} source/license files and checkpoint: {args.destination}")


if __name__ == "__main__":
    main()
