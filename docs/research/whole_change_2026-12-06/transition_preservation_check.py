"""Exhaustively check small paths against the transition-preservation proof."""
from itertools import product
import json
from pathlib import Path


def main():
    checked = accepted = 0
    for length in range(1, 8):
        for original in product(range(3), repeat=length):
            if any(a == b for a, b in zip(original, original[1:])):
                continue
            for middle in product(range(3), repeat=max(0, length - 2)):
                edited = original if length == 1 else (original[0], *middle, original[-1])
                checked += 1
                original_edges = {(i, original[i - 1], original[i]) for i in range(1, length)}
                edited_edges = {(i, edited[i - 1], edited[i]) for i in range(1, length)
                                if edited[i] != edited[i - 1]}
                admissible = all(edited[i] == edited[i - 1]
                                 or (edited[i - 1], edited[i]) == (original[i - 1], original[i])
                                 for i in range(1, length))
                assert admissible == (edited_edges <= original_edges)
                if not admissible:
                    continue
                accepted += 1
                start = None
                for i in range(1, length + 1):
                    deleted = i < length and edited[i] == edited[i - 1]
                    if deleted and start is None:
                        start = i
                    elif not deleted and start is not None:
                        assert original[start - 1] == original[i - 1]
                        start = None
    result = {"states": 3, "maximum_runs": 7, "paths_checked": checked,
              "admissible_paths": accepted,
              "edge_subset_equivalence": True, "deleted_blocks_closed": True,
              "scope": "Finite sanity check supports the separate written proof; no empirical performance claim"}
    destination = Path(__file__).with_name("transition_preservation_check.json")
    destination.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
