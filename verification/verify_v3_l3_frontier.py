#!/usr/bin/env python3
import os
"""
ATG Version 3 — Round 03 Parallel Frontier Probe: Exact Integer l=3 Routing (d >= 5).
Tests the tightest l=3 frontier pairs (k, n) where (k/(k-1))^n <= 3 < (k/(k-1))^(n+1),
for k = 4..150, using FINITE COPY II's exact occupancy recurrence and exact integer
routing verifiers (cover_lp.balanced, cover_lp.binpack, cover_lp.solve).
"""
import json
import math
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "04_FINITE_COPY", "ROUND_II", "files"))
import cover_lp


def exact_a_counter(k, n):
    """Exact occupancy Counter matching cover_lp.run(): a[k-s] = count of tuples with s distinct coords."""
    w = [1]
    for _ in range(n):
        w = [0] + [s * (w[s] if s < len(w) else 0) + (k - s + 1) * w[s - 1] for s in range(1, min(k, len(w)) + 1)]
    return Counter({k - s: c for s, c in enumerate(w) if c})


def frontier_n_l3(k):
    """Largest integer n such that k^n <= 3 * (k-1)^n."""
    n = int(math.log(3) / math.log(k / (k - 1)))
    while pow(k, n + 1) <= 3 * pow(k - 1, n + 1):
        n += 1
    while pow(k, n) > 3 * pow(k - 1, n):
        n -= 1
    return n


def main():
    t0 = time.time()
    counts = Counter()
    failures = []
    min_lp_obj = 1e9
    worst_pair = None

    for k in range(4, 151):
        n = frontier_n_l3(k)
        N = pow(k, n)
        a = exact_a_counter(k, n)
        l = 3
        if min(cover_lp.balanced(a, l)) >= k:
            counts["balance"] += 1
            continue
        stock = Counter({s: c * l for s, c in a.items()})
        if cover_lp.binpack(k, N, stock):
            counts["binpack"] += 1
            continue
        cand, it, obj = cover_lp.solve(k, N, stock)
        if obj < min_lp_obj:
            min_lp_obj = obj
            worst_pair = [k, n, obj]
        if cand is not None:
            counts["lp_exact_int_cert"] += 1
        else:
            counts["failed_or_open"] += 1
            failures.append([k, n, it, obj])

    out = {
        "k_range": [4, 150],
        "tested_frontier_pairs": sum(counts.values()),
        "exact_integer_3copy_certified": sum(counts.values()) - counts["failed_or_open"],
        "breakdown": dict(counts),
        "failures": failures,
        "min_lp_obj": min_lp_obj if min_lp_obj < 1e8 else None,
        "worst_pair": worst_pair,
        "ALL_EXACT_INT_PASS": counts["failed_or_open"] == 0,
        "seconds": round(time.time() - t0, 3),
    }
    with open("verify_v3_l3_frontier_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
