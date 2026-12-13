"""Exact finite geometry of the existing 24 major/minor triad templates.

This is an ideal-template calculation, with no recording, reference, feature
cache, prediction or decoder access. All enumeration comparisons use integers.
"""
from collections import Counter, defaultdict
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from chordrec.model import LABELS, chord_templates

OUT = ROOT / "results/whole_change/template_difference_geometry"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def exact_rank(matrix):
    rows = [[Fraction(int(x)) for x in row] for row in matrix]
    rank = 0
    for column in range(len(rows[0])):
        pivot = next((i for i in range(rank, len(rows)) if rows[i][column]), None)
        if pivot is None:
            continue
        rows[rank], rows[pivot] = rows[pivot], rows[rank]
        value = rows[rank][column]
        rows[rank] = [x / value for x in rows[rank]]
        for i in range(rank + 1, len(rows)):
            if rows[i][column]:
                multiplier = rows[i][column]
                rows[i] = [x - multiplier * y for x, y in zip(rows[i], rows[rank])]
        rank += 1
    return rank


def histogram(values):
    return {str(int(k)): int(v) for k, v in sorted(Counter(values).items())}


def label_pair(pair):
    return [LABELS[pair[0]], LABELS[pair[1]]]


def main():
    OUT.mkdir(exist_ok=False)
    started = time.perf_counter()
    # U is the exact integer template incidence matrix; the existing T=U/sqrt(3).
    u = np.zeros((24, 12), dtype=np.int64)
    for quality, third in enumerate((4, 3)):
        for root in range(12):
            u[quality * 12 + root, [(root + d) % 12 for d in (0, third, 7)]] = 1
    assert np.array_equal(chord_templates(), u / np.sqrt(3))
    assert np.all(u.sum(axis=1) == 3) and len({tuple(row) for row in u}) == 24
    pairs = [(a, b) for a in range(24) for b in range(24)]
    v = np.asarray([u[b] - u[a] for a, b in pairs])
    norms = np.sum(v * v, axis=1)
    dot = v @ v.T
    nonzero = norms > 0
    groups = defaultdict(list)
    for pair, difference in zip(pairs, v):
        groups[tuple(difference)].append(pair)
    nonzero_groups = {k: values for k, values in groups.items() if any(k)}
    inner_top = dot == dot.max(axis=1)[:, None]
    error_times_three = norms[:, None] + norms[None, :] - 2 * dot
    fit_top = error_times_three == error_times_three.min(axis=1)[:, None]
    cosine_one = (dot > 0) & (dot * dot == norms[:, None] * norms[None, :])
    identical = np.all(v[:, None, :] == v[None, :, :], axis=2)
    assert np.all(dot.max(axis=1) == norms)
    assert np.all(error_times_three >= 0)
    assert np.array_equal(fit_top, identical)
    assert np.array_equal(cosine_one[nonzero], identical[nonzero])
    assert np.all(inner_top[~nonzero].sum(axis=1) == 576)
    assert np.all(fit_top[~nonzero].sum(axis=1) == 24)
    template_rank, difference_rank = exact_rank(u), exact_rank(u[1:] - u[0])
    assert (template_rank, difference_rank) == (12, 11)
    # Absolute endpoint scores uniquely identify both ideal templates, including stays.
    gram = u @ u.T
    absolute_top_counts = []
    for a, b in pairs:
        scores_times_three = gram[a, :, None] + gram[b, None, :]
        absolute_top_counts.append(int(np.count_nonzero(scores_times_three == scores_times_three.max())))
        assert scores_times_three[a, b] == 6 and absolute_top_counts[-1] == 1
    examples = []
    for a, b in ((0, 5), (0, 21), (0, 12)):
        i = pairs.index((a, b))
        tops = []
        for j in np.flatnonzero(inner_top[i]):
            tops.append({"pair": label_pair(pairs[j]), "inner_product": str(Fraction(int(dot[i, j]), 3)),
                         "template_difference_squared_norm": str(Fraction(int(norms[j]), 3)),
                         "squared_reconstruction_error": str(Fraction(int(error_times_three[i, j]), 3)),
                         "cosine": float(dot[i, j] / np.sqrt(norms[i] * norms[j]))})
        examples.append({"true_pair": label_pair((a, b)), "difference_times_sqrt_three": v[i].tolist(),
                         "identical_difference_pairs": [label_pair(p) for p in groups[tuple(v[i])]],
                         "inner_product_maximizers": tops})
    result = {
        "status": "passed", "material": "Only the existing 24 ideal unit major/minor triad templates; no real audio or outcomes.",
        "template_source_sha256": digest(ROOT / "chordrec/model.py"),
        "enumeration_source_sha256": digest(__file__), "python": sys.version, "numpy": np.__version__,
        "template_rank_exact_rational": template_rank, "difference_span_rank_exact_rational": difference_rank,
        "ordered_pairs_including_stays": 576, "nonzero_ordered_pairs": int(nonzero.sum()),
        "distinct_nonzero_differences": len(nonzero_groups),
        "distinct_differences_including_zero": len(groups),
        "nonzero_difference_class_size_histogram": histogram(map(len, nonzero_groups.values())),
        "nonzero_pairs_by_identical_difference_count": histogram([len(groups[tuple(x)]) for x in v[nonzero]]),
        "nonzero_inner_product_top_tie_count_histogram": histogram(inner_top[nonzero].sum(axis=1)),
        "nonzero_cosine_top_tie_count_histogram": histogram(cosine_one[nonzero].sum(axis=1)),
        "nonzero_reconstruction_top_tie_count_histogram": histogram(fit_top[nonzero].sum(axis=1)),
        "nonzero_squared_difference_norm_times_three_histogram": histogram(norms[nonzero]),
        "nonzero_old_sign_gate_positive_off_diagonal_counts": histogram((dot[nonzero] > 0).sum(axis=1)),
        "ideal_absolute_endpoint_top_tie_counts": histogram(absolute_top_counts),
        "zero_difference": {"same_state_pairs": 24, "inner_product_maximizers": 576,
                            "reconstruction_maximizers": 24, "cosine": "undefined for a zero observed or candidate difference"},
        "identical_nonzero_classes_with_multiple_pairs": [[label_pair(p) for p in values] for values in nonzero_groups.values() if len(values) > 1],
        "examples": examples,
        "identities": {
            "scores": "Column convention: P=T x, D=P_after-P_before=T delta_x.",
            "reconstruction_from_all_scores": "rank(T)=12; delta_x=(T^T T)^(-1) T^T D. No new acoustic information is added by recovering delta_x from the complete D.",
            "old_pair_score": "R(a,b)=D_b-D_a=delta_x^T(T_b-T_a). The old gate keeps its sign; ranking keeps its value.",
            "fit_score": "-||delta_x-(T_b-T_a)||^2=2R(a,b)-||T_b-T_a||^2-||delta_x||^2. The last term is common to every candidate.",
            "cosine_score": "R(a,b)/(||delta_x|| ||T_b-T_a||), defined only when both norms are nonzero. Its candidate ranking uses R/||T_b-T_a||.",
            "pair_information_loss": "All template differences have zero pitch-class sum and span dimension 11. All R values lose only the uniform pitch-class component of delta_x; that component cannot change fit or cosine ranking among these zero-sum differences.",
            "ideal_top_sets": "If delta_x=T_b-T_a exactly, true pair maximizes all three scores. Inner product additionally ties differences containing the same signed changes plus extra changes. Cosine and fixed-scale fit tie exactly identical differences.",
        },
        "interpretation_limits": [
            "Finite enumeration establishes ideal identifiability, not real-data accuracy or a decoder improvement.",
            "Averages of unit nonnegative frame chroma have norm at most one (zero/silent frames may also occur). Event means need not equal ideal unit triads, and their norms can differ. Fixed-scale reconstruction therefore assumes an amplitude relation not established in real audio.",
            "Cosine ignores amplitude and cannot rank a zero difference or identify the chord among the 24 same-state possibilities.",
            "Voicing, harmonics, tuning, mixed event content, finite analysis windows and unequal event attenuation can change the direction as well as its length.",
            "No scale parameter, fit, threshold, prediction, reference-based selection or real-data statistic is introduced.",
        ],
        "internal_seconds_before_output": time.perf_counter() - started,
        "peak_rss_kib_before_output": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "cost_scope": "Internal enumeration wall excludes process startup/imports and final writes; separate GNU time measures the complete command. This is a finite structure calculation, not an audio-method runtime.",
    }
    with (OUT / "result.json").open("x") as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
    print(json.dumps({k: result[k] for k in ("status", "nonzero_ordered_pairs", "distinct_nonzero_differences", "template_rank_exact_rational", "difference_span_rank_exact_rational", "nonzero_inner_product_top_tie_count_histogram", "nonzero_cosine_top_tie_count_histogram", "internal_seconds_before_output")}), flush=True)


if __name__ == "__main__":
    main()
