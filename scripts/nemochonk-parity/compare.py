#!/usr/bin/env python3
"""Compare matched fixed-token NemoChonk logit artifacts."""
import argparse
import json
import math
import sys
from pathlib import Path


def score(reference, candidate, maximum_error):
    n_vocab = reference["n_vocab"]
    ref_rows = reference["rows"]
    cand_rows = candidate["rows"]
    if n_vocab <= 1 or candidate["n_vocab"] != n_vocab or not ref_rows or len(ref_rows) != len(cand_rows):
        raise ValueError("mismatched vocab size or row count")
    worst = (0.0, 0, 0)
    eligible = mismatches = 0
    for i, (ref, cand) in enumerate(zip(ref_rows, cand_rows)):
        if ref["position"] != i or cand["position"] != i or ref["token_id"] != cand["token_id"]:
            raise ValueError(f"mismatched position or token ID at row {i}")
        a, b = ref["logits"], cand["logits"]
        if len(a) != n_vocab or len(b) != n_vocab or not all(map(math.isfinite, a + b)):
            raise ValueError(f"invalid logits at row {i}")
        for v, (x, y) in enumerate(zip(a, b)):
            worst = max(worst, (abs(x - y), i, v))
        ranked = sorted(range(n_vocab), key=lambda j: (-a[j], j))
        winner, runner_up = ranked[:2]
        if a[winner] - a[runner_up] > 2 * maximum_error:
            eligible += 1
            mismatches += max(range(n_vocab), key=b.__getitem__) != winner
    return {
        "rows": len(ref_rows), "vocab": n_vocab, "max_abs_error": worst[0],
        "worst_position": worst[1], "worst_token_id": worst[2],
        "max_abs_tolerance": maximum_error,
        "argmax_eligible": eligible, "argmax_mismatches": mismatches,
        "pass": worst[0] <= maximum_error and mismatches == 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--max-abs-error", type=float, default=1e-4)
    args = parser.parse_args()
    if not math.isfinite(args.max_abs_error) or args.max_abs_error <= 0:
        parser.error("--max-abs-error must be positive and finite")
    try:
        ref = json.loads(args.reference.read_text())
        cand = json.loads(args.candidate.read_text())
        result = score(ref, cand, args.max_abs_error)
    except (KeyError, TypeError, ValueError, OSError) as error:
        print(f"FAIL: {error}", file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
