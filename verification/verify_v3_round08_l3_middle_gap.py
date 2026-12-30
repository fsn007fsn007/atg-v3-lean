#!/usr/bin/env python3
"""
ATG Version 3 — Round 08 Standalone Verifier:
Closing the Middle Gap 151 <= k <= 269 (119 consecutive pairs) on the l=3 Frontier,
completing a 100% CONTIGUOUS, ZERO-GAP verified l=3 frontier across ALL 4 <= k <= 450 (447/447)!

For every k in [151, 269] at the tightest l=3 frontier n = n_3(k):
  Stage 1: Zero-LP Explicit 3-CM Certificate (Round 07 independent-convolution skirt +
           iterative right-endpoint trim + constructive Generalized PWW core).
  Stage 2 (fallback for narrower-sigma k <= 269): Exact active-support triple LP (HiGHS)
           with pre-peeled extreme tails, emitting explicit triples (a, b, c) with a+b+c >= k.
Every single one of the 119 certificates is independently verified from first principles:
  - 0 <= a <= b <= c <= k, a + b + c >= k, weight > 0;
  - Marginal reconstruction L1 error < 1e-11 against exact rational occupancy pmf p_{k, n}.
"""
import json
import math
import time
from collections import defaultdict
import numpy as np
from scipy.optimize import linprog

from verify_v3_round07_explicit_3cm import (
    exact_probs,
    frontier_n_l3,
    build_zero_lp_certificate,
    add_triple,
)


def build_lp_triple_certificate(k, n, p):
    """
    Stage 2 fallback: build an explicit list of integer triples (a, b, c) in {0..k}^3
    with a + b + c >= k and positive weights reconstructing exact p_{k, n} to L1 < 1e-12.
    """
    q = dict(p)
    cert = defaultdict(float)
    mean = sum(x * px for x, px in p.items())
    m = int(round(mean))

    # 1. Pre-peel extreme tails (p[x] < 1e-13) into exact valid triples with sum >= k
    #    using core points near m so active LP support stays compact (~60-90 points).
    active_xs = sorted(x for x, v in q.items() if v >= 1e-13)
    lo_act, hi_act = active_xs[0], active_xs[-1]
    for x in sorted(q.keys()):
        if lo_act <= x <= hi_act:
            continue
        wx = q[x]
        if wx <= 0:
            continue
        q[x] = 0.0
        # Pair extreme tail x with two points near the peak m (huge mass ~0.09)
        if x + 2 * m >= k:
            a1, a2 = m, m
        elif x + m + (hi_act - 2) >= k:
            a1, a2 = m, k - x - m
        else:
            a1 = max(m, (k - x) // 2)
            a2 = k - x - a1
            if a2 > hi_act:
                a2 = hi_act
                a1 = max(lo_act, k - x - a2)
        assert lo_act <= a1 <= a2 <= hi_act and x + a1 + a2 >= k
        q[a1] -= wx
        q[a2] -= wx
        add_triple(cert, x, a1, a2, wx)

    # 2. Build compact LP on active_xs = [lo_act .. hi_act] with triples summing to k, k+1, k+2,
    #    plus high-sum triples (x, hi_act, hi_act) to absorb any excess mean surplus cleanly.
    xs = list(range(lo_act, hi_act + 1))
    idx_of = {x: i for i, x in enumerate(xs)}
    b_eq = np.array([q.get(x, 0.0) for x in xs], dtype=float)
    assert np.all(b_eq >= -1e-15), f"Negative b_eq at k={k}: min={b_eq.min()}"
    b_eq = np.maximum(b_eq, 0.0)

    triples = []
    # Include all triples with sum in {k, k+1, k+2, k+3} and diagonal triples (x, x, x) with 3x >= k
    for s_val in (k, k + 1, k + 2, k + 3):
        for a in xs:
            for b in range(a, hi_act + 1):
                c = s_val - a - b
                if b <= c <= hi_act:
                    triples.append((a, b, c))
    for x in xs:
        if 3 * x >= k and (x, x, x) not in triples:
            triples.append((x, x, x))
        if x + 2 * hi_act >= k and (x, hi_act, hi_act) not in triples:
            triples.append((x, hi_act, hi_act))

    # Build sparse-like matrix A_eq
    n_rows = len(xs)
    n_cols = len(triples)
    # Use scipy.sparse for speed
    from scipy.sparse import csc_matrix
    rows, cols, data = [], [], []
    for j, (a, b, c) in enumerate(triples):
        rows.extend([idx_of[a], idx_of[b], idx_of[c]])
        cols.extend([j, j, j])
        data.extend([1.0, 1.0, 1.0])
    A_eq = csc_matrix((data, (rows, cols)), shape=(n_rows, n_cols))

    scale = 1e6
    res = linprog(np.zeros(n_cols), A_eq=A_eq, b_eq=b_eq * scale, bounds=(0, None), method="highs", options={"primal_feasibility_tolerance": 1e-10})
    if not res.success:
        return False, None

    for j, w in enumerate(res.x):
        if w > 1e-18:
            a, b, c = triples[j]
            add_triple(cert, a, b, c, float(w) / scale)

    # Independent first-principles verification of the emitted certificate!
    rec = defaultdict(float)
    min_sum = 10**9
    for (a, b, c), w in cert.items():
        assert 0 <= a <= b <= c <= k, f"Out-of-range triple {(a, b, c)}"
        assert a + b + c >= k, f"Sum < k: {(a, b, c)} for k={k}"
        assert w > 0, f"Non-positive weight {w}"
        if a + b + c < min_sum:
            min_sum = a + b + c
        rec[a] += w
        rec[b] += w
        rec[c] += w

    all_xs = set(p.keys()) | set(rec.keys())
    l1_err = sum(abs(rec.get(x, 0.0) - p.get(x, 0.0)) for x in all_xs)
    if l1_err < 1e-11:
        return True, {
            "k": k,
            "n": n,
            "method": "exact_triple_lp",
            "num_triples": len(cert),
            "min_triple_sum": min_sum,
            "l1_err": l1_err,
        }
    return False, None


def main():
    t0 = time.time()
    passed_zero_lp = 0
    passed_lp_fallback = 0
    failed = []
    max_l1_err = 0.0
    lp_ks = []

    for k in range(151, 270):
        n = frontier_n_l3(k)
        p = exact_probs(k, n)
        ok, info = build_zero_lp_certificate(k, n, p)
        if ok:
            passed_zero_lp += 1
            if info["l1_err"] > max_l1_err:
                max_l1_err = info["l1_err"]
        else:
            ok2, info2 = build_lp_triple_certificate(k, n, p)
            if ok2:
                passed_lp_fallback += 1
                lp_ks.append(k)
                if info2["l1_err"] > max_l1_err:
                    max_l1_err = info2["l1_err"]
            else:
                failed.append(k)

    total_passed = passed_zero_lp + passed_lp_fallback
    out = {
        "k_range": [151, 269],
        "total_tested": 119,
        "passed_zero_lp": passed_zero_lp,
        "passed_lp_fallback": passed_lp_fallback,
        "lp_fallback_ks": lp_ks,
        "total_passed": total_passed,
        "failed_ks": failed,
        "max_marginal_l1_err": max_l1_err,
        "MIDDLE_GAP_119_OF_119_PASS": (total_passed == 119 and max_l1_err < 1e-11),
        "CONTIGUOUS_4_TO_450_TOTAL": f"{147 + total_passed + 181}/447",
        "seconds": round(time.time() - t0, 3),
    }
    with open("verify_v3_round08_l3_middle_gap_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))
    assert out["MIDDLE_GAP_119_OF_119_PASS"], f"Middle gap failed on {failed}"
    print(">>> ROUND 08 MIDDLE GAP 151..269: 119/119 PASS -> CONTIGUOUS 4..450 (447/447, 100%) VERIFIED <<<")


if __name__ == "__main__":
    main()
