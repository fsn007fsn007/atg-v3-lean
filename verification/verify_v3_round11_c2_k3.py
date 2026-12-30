#!/usr/bin/env python3
import os
"""
ATG Version 3 — Round 11: C^2-Smooth Outer-Tail Peeling Kernels (quartic & sin4)
for l = 3 Zero-LP 3-CM Construction, k=3000 Quadratic Dip Diagnosis, & Extension
of Contiguous Verified Frontier to 4 <= k <= 1,200.

Compares symmetric peeling kernels on [a_lo, a_hi] (length L = a_hi - a_lo + 1):
  - quadratic (Round 10): wt(a) = (a - a_lo + 1) * (a_hi - a + 1)
  - quartic (C^2):        wt(a) = ((a - a_lo + 1) * (a_hi - a + 1))**2
  - sin4 (C^2):           wt(a) = sin(pi * (a - a_lo + 1) / (L + 1))**4

Outputs:
  - Fixed-parameter scan across k in {270, 300, 400, 500, 700, 1000, 1400, 2000,
    3000, 4000, 5000, 7500, 10000} (13 values) for alpha in {0.75, 0.80, 0.85},
    cap_frac in {0.75, 0.78, 0.82, 0.85}, skirt_scale = 0.995.
  - OLS log-log scaling fits for d2_ratio, min_q_post_peel, min_neg_d2_pre,
    min_neg_d2_post, outer_tail_mass, N_width.
  - Quantitative diagnosis of the Round 10 k=3000 dip under quadratic.
  - Full independent Zero-LP explicit 3-copy certificate verification across ALL
    200 consecutive integers 1001 <= k <= 1,200 (extending [4, 1000] -> [4, 1200]),
    plus sampled high-k triples {7500, 7501, 7502, 10000, 10001, 10002}.
"""
import json
import math
import time
from collections import defaultdict
import numpy as np


def float_probs(k, n):
    """Exact DP occupancy distribution via vectorized numpy float64."""
    p = np.zeros(k + 1, dtype=np.float64)
    nxt = np.zeros(k + 1, dtype=np.float64)
    p[0] = 1.0
    inv_k = 1.0 / k
    for step in range(1, n + 1):
        m = min(k, step)
        js = np.arange(1, m + 1, dtype=np.float64)
        pj = np.zeros(m, dtype=np.float64)
        if m < k:
            pj[:m] = p[1:m + 1]
        else:
            pj[:m - 1] = p[1:m]
            pj[m - 1] = p[m]
        nxt[0] = 0.0
        nxt[1:m + 1] = (js * pj + (k - js + 1.0) * p[:m]) * inv_k
        if m + 1 <= k:
            nxt[m + 1:] = 0.0
        p, nxt = nxt, p
    nz = np.nonzero(p > 0.0)[0]
    return {k - int(j): float(p[j]) for j in nz}


def frontier_n_l3(k):
    n = int(math.log(3) / math.log(k / (k - 1)))
    while pow(k, n + 1) <= 3 * pow(k - 1, n + 1):
        n += 1
    while pow(k, n) > 3 * pow(k - 1, n):
        n -= 1
    return n


def add_triple(cert, a, b, c, w):
    if w > 1e-18:
        t = tuple(sorted((a, b, c)))
        cert[t] += w


def uniform_zero_3cm_triples(r):
    rows = []
    for j in range(r + 1):
        rows.append((j - r, j, r - 2 * j))
    for j in range(r):
        rows.append((j + 1, j - r, r - 1 - 2 * j))
    return rows


def add_convolved_uniform(cert, r, shift_triple, total_weight):
    if total_weight <= 1e-18:
        return
    rows = uniform_zero_3cm_triples(r)
    z1, z2, z3 = shift_triple
    z_perms = [(z1, z2, z3), (z2, z3, z1), (z3, z1, z2)]
    w_each = total_weight / (3.0 * len(rows) * 3.0)
    for y1, y2, y3 in rows:
        for s1, s2, s3 in z_perms:
            add_triple(cert, y1 + s1, y2 + s2, y3 + s3, w_each)


def decompose_decreasing_3cm_float(A_in, S, shift, cert):
    A = [float(x) for x in A_in]
    cur_S = S
    cur_shift = shift

    while True:
        tot = sum(A)
        if tot <= 1e-16:
            break
        if cur_S == 0:
            add_triple(cert, cur_shift, cur_shift, cur_shift, A[0] / 3.0)
            break
        if cur_S == 1:
            add_triple(cert, cur_shift, cur_shift, cur_shift + 1, A[1])
            break
        if cur_S == 2:
            add_triple(cert, cur_shift, cur_shift, cur_shift + 2, A[2])
            add_triple(cert, cur_shift, cur_shift + 1, cur_shift + 1, A[1] / 2.0)
            break

        C_val = A[0] - 2.0 * A[cur_S] - A[cur_S - 1]
        if C_val < -1e-13 * tot:
            return False
        if C_val <= 1e-15 * tot:
            b0 = A[cur_S]
            b1 = A[cur_S - 1]
            add_triple(cert, cur_shift, cur_shift, cur_shift + cur_S, b0)
            add_triple(cert, cur_shift, cur_shift + 1, cur_shift + cur_S - 1, b1)
            A[0] -= 2.0 * b0 + b1
            A[1] -= b1
            A[cur_S - 1] = 0.0
            A[cur_S] = 0.0
            A = A[1:cur_S - 1]
            cur_shift += 1
            cur_S -= 3
            continue

        M = -1
        for i in range(cur_S, -1, -1):
            if A[i] > 1e-16 * tot:
                M = i
                break
        if M <= 0:
            break

        if cur_S < 2 * M:
            r = cur_S - M
            cnt = M - r + 1
            T = [0.0] * (cur_S + 1)
            triples_T = []
            for i in range(cnt):
                a, b, c = 0, r + i, M - i
                triples_T.append((a, b, c))
                T[a] += 1.0
                T[b] += 1.0
                T[c] += 1.0
        else:
            r = cur_S - 2 * M
            cnt = M - r + 1
            T = [0.0] * (cur_S + 1)
            triples_T = []
            for i in range(cnt):
                a, b, c = r + i, M - i, M
                triples_T.append((a, b, c))
                T[a] += 1.0
                T[b] += 1.0
                T[c] += 1.0

        C_T = T[0] - 2.0 * T[cur_S] - T[cur_S - 1]
        b_A = min(A[M] / T[M], C_val / C_T) if C_T > 0 else A[M] / T[M]
        if b_A <= 0:
            return False
        for a, b, c in triples_T:
            add_triple(cert, cur_shift + a, cur_shift + b, cur_shift + c, b_A)
        for idx in range(cur_S + 1):
            A[idx] -= b_A * T[idx]
            if abs(A[idx]) < 1e-17 * tot:
                A[idx] = 0.0
    return True


def decompose_concave_core_3cm(vals, lo_x, S_core, cert):
    f = [float(v) for v in vals]
    lo, hi = 0, len(f) - 1
    S = S_core - 3 * lo_x

    while True:
        tot = sum(f[lo:hi + 1])
        if tot <= 1e-16:
            break
        while lo <= hi and f[lo] <= 1e-16 * tot:
            f[lo] = 0.0
            lo += 1
        while hi >= lo and f[hi] <= 1e-16 * tot:
            f[hi] = 0.0
            hi -= 1
        if lo > hi:
            break
        width = hi - lo
        if width == 0:
            add_triple(cert, lo_x + lo, lo_x + lo, lo_x + lo, f[lo] / 3.0)
            break
        if width == 1:
            rem_S = S - 3 * lo
            tot_loc = f[lo] + f[lo + 1]
            if rem_S == 1:
                add_triple(cert, lo_x + lo, lo_x + lo, lo_x + lo + 1, tot_loc / 3.0)
            elif rem_S == 2:
                add_triple(cert, lo_x + lo, lo_x + lo + 1, lo_x + lo + 1, tot_loc / 3.0)
            elif rem_S == 0:
                add_triple(cert, lo_x + lo, lo_x + lo, lo_x + lo, tot_loc / 3.0)
            else:
                add_triple(cert, lo_x + lo + 1, lo_x + lo + 1, lo_x + lo + 1, tot_loc / 3.0)
            break

        S_loc = S - 3 * lo
        if not (width <= S_loc <= 2 * width):
            return False

        if 2 * S_loc <= 3 * width:
            beta = (2.0 * S_loc) / (3.0 * width * (width + 1))
            alpha = 1.0 - width * beta
            g = [alpha] + [beta] * width
            k1 = min(f[lo] / g[0], f[hi] / g[width])
            g_pad = [k1 * x for x in g] + [0.0] * (S_loc - width)
            if not decompose_decreasing_3cm_float(g_pad, S_loc, lo_x + lo, cert):
                return False
            for i in range(width + 1):
                f[lo + i] -= k1 * g[i]
        else:
            S_ref = 3 * width - S_loc
            beta = (2.0 * S_ref) / (3.0 * width * (width + 1))
            alpha = 1.0 - width * beta
            g_ref = [alpha] + [beta] * width
            g = list(reversed(g_ref))
            k1 = min(f[lo] / g[0], f[hi] / g[width])
            g_pad = [k1 * x for x in g_ref] + [0.0] * (S_ref - width)
            sub_cert = defaultdict(float)
            if not decompose_decreasing_3cm_float(g_pad, S_ref, 0, sub_cert):
                return False
            for (a, b, c), w in sub_cert.items():
                add_triple(cert, lo_x + lo + (width - c), lo_x + lo + (width - b), lo_x + lo + (width - a), w)
            for i in range(width + 1):
                f[lo + i] -= k1 * g[i]
    return True


def peel_weights(a_lo, a_hi, kernel):
    """Normalized symmetric weights on [a_lo, a_hi]."""
    L = a_hi - a_lo + 1
    if kernel == "box":
        ws = [1.0] * L
    elif kernel == "triangular":
        ws = [float(min(i + 1, L - i)) for i in range(L)]
    elif kernel == "quadratic":
        ws = [float((i + 1) * (L - i)) for i in range(L)]
    elif kernel == "quartic":
        ws = [float(((i + 1) * (L - i)) ** 2) for i in range(L)]
    elif kernel == "sin4":
        denom = L + 1.0
        ws = [math.sin(math.pi * (i + 1) / denom) ** 4 for i in range(L)]
    else:
        raise ValueError(f"Unknown kernel: {kernel}")
    s = sum(ws)
    return [w / s for w in ws]


def get_setup(k, p):
    mean = sum(x * px for x, px in p.items())
    sig = math.sqrt(k * (2.0 - math.log(3.0)) / 9.0)
    m = int(math.floor(mean))
    frac = mean - m
    w0 = 1.0 - frac
    w1 = frac
    S_target = max(k, int(math.floor(3.0 * mean)))
    skirt_shifts = []
    if 3 * m >= k:
        if w0 > 0:
            skirt_shifts.append(((m, m, m), w0))
        if w1 > 0:
            skirt_shifts.append(((m + 1, m + 1, m + 1), w1))
    elif 3 * m + 1 == k:
        c_mix = 1.5 * w0
        c_hi = w1 - 0.5 * w0
        skirt_shifts.append(((m, m, m + 1), max(0.0, c_mix)))
        if c_hi > 1e-15:
            skirt_shifts.append(((m + 1, m + 1, m + 1), c_hi))
    elif 3 * m + 2 == k:
        c_mix = 3.0 * w0
        c_hi = w1 - 2.0 * w0
        skirt_shifts.append(((m, m + 1, m + 1), max(0.0, c_mix)))
        if c_hi > 1e-15:
            skirt_shifts.append(((m + 1, m + 1, m + 1), c_hi))
    else:
        raise ValueError(f"Unexpected m={m} for k={k}")
    return mean, sig, m, w0, w1, S_target, skirt_shifts


def evaluate_params(k, n, p, mean, m, w0, w1, S_target, skirt_shifts,
                    j0, lo_x, hi_x, skirt_scale, cap_frac, kernel="quartic",
                    build_cert=True, diagnose=False):
    q = dict(p)
    s_skirt = {}
    cur_min = 1e9
    for j in range(j0 + 1, k + 1):
        cands = []
        if w0 > 0:
            cands.extend([q.get(m - j, 0.0), q.get(m + j, 0.0)])
        if w1 > 0:
            cands.extend([q.get(m + 1 - j, 0.0), q.get(m + 1 + j, 0.0)])
        val = min(cands)
        if val < cur_min:
            cur_min = val
        s_skirt[j] = skirt_scale * cur_min
    h0 = cap_frac * s_skirt[j0 + 1]
    for j in range(j0 + 1, k + 1):
        if s_skirt[j] > h0:
            s_skirt[j] = h0

    for x in range(m - j0, m + j0 + 1):
        q[x] = q.get(x, 0.0) - w0 * h0
    if w1 > 0:
        for x in range(m + 1 - j0, m + 1 + j0 + 1):
            q[x] = q.get(x, 0.0) - w1 * h0
    for j in range(j0 + 1, k + 1):
        sj = s_skirt[j]
        if sj > 0:
            if w0 > 0:
                q[m - j] = q.get(m - j, 0.0) - w0 * sj
                q[m + j] = q.get(m + j, 0.0) - w0 * sj
            if w1 > 0:
                q[m + 1 - j] = q.get(m + 1 - j, 0.0) - w1 * sj
                q[m + 1 + j] = q.get(m + 1 + j, 0.0) - w1 * sj

    vals_pre = [q.get(x, 0.0) for x in range(lo_x, hi_x + 1)]
    min_q_pre_peel = min(vals_pre)
    tot_q_post_skirt = sum(q.values())
    skirt_mass = 1.0 - tot_q_post_skirt
    outer_tail_mass = sum(v for x, v in q.items() if (x < lo_x or x > hi_x) and v > 0)
    neg_d2_pre = [2.0 * vals_pre[i] - vals_pre[i - 1] - vals_pre[i + 1] for i in range(1, len(vals_pre) - 1)]
    min_neg_d2_pre = min(neg_d2_pre) if neg_d2_pre else 0.0

    # Step 2: outer-tail peeling with symmetric kernel
    peel_triples = []
    peel_events = [] if diagnose else None
    ok_peel = True
    outer_xs = sorted((x for x in q.keys() if x < lo_x or x > hi_x), key=lambda x: -abs(x - mean))
    for x in outer_xs:
        wx = q.get(x, 0.0)
        if wx <= 0:
            continue
        q[x] = 0.0
        rem = S_target - x
        a_lo = max(lo_x, rem - hi_x)
        a_hi = min(hi_x, rem - lo_x)
        if a_lo <= a_hi:
            ws = peel_weights(a_lo, a_hi, kernel)
            for idx, a in enumerate(range(a_lo, a_hi + 1)):
                wa = wx * ws[idx]
                q[a] = q.get(a, 0.0) - 2.0 * wa
                peel_triples.append((x, a, rem - a, wa))
            if diagnose:
                peel_events.append((x, wx, a_lo, a_hi, ws))
        else:
            a1 = rem // 2
            a2 = rem - a1
            if 0 <= a1 and a2 <= k and ((a1 != a2 and q.get(a1, 0.0) >= wx and q.get(a2, 0.0) >= wx) or (a1 == a2 and q.get(a1, 0.0) >= 2.0 * wx)):
                q[a1] = q.get(a1, 0.0) - wx
                q[a2] = q.get(a2, 0.0) - wx
                peel_triples.append((x, a1, a2, wx))
            elif x > hi_x and x + 2 * lo_x >= S_target:
                q[lo_x] = q.get(lo_x, 0.0) - 2.0 * wx
                peel_triples.append((x, lo_x, lo_x, wx))
            elif x < lo_x and x + 2 * hi_x >= S_target:
                q[hi_x] = q.get(hi_x, 0.0) - 2.0 * wx
                peel_triples.append((x, hi_x, hi_x, wx))
            else:
                ok_peel = False
                break

    outer_ok = ok_peel and not any(v < -1e-15 for x, v in q.items() if x < lo_x or x > hi_x)
    vals = [q.get(x, 0.0) for x in range(lo_x, hi_x + 1)]
    min_q_post_peel = min(vals)
    neg_d2_post = [2.0 * vals[i] - vals[i - 1] - vals[i + 1] for i in range(1, len(vals) - 1)]
    min_neg_d2_post = min(neg_d2_post) if neg_d2_post else 0.0
    d2_ratio = (min_neg_d2_post / min_neg_d2_pre) if min_neg_d2_pre > 0 else 0.0

    # Locate argmin of neg_d2_post
    min_d2_idx = None
    min_d2_x = None
    if neg_d2_post:
        min_d2_idx = min(range(len(neg_d2_post)), key=lambda i: neg_d2_post[i])
        min_d2_x = lo_x + 1 + min_d2_idx

    tot_q = sum(vals)
    mean_q = sum((lo_x + i) * vals[i] for i in range(len(vals))) / tot_q if tot_q > 0 else 0.0
    surplus_q_minus_k = 3.0 * mean_q - k
    S0 = max(k, int(math.floor(3.0 * mean_q)))
    N_width = hi_x - lo_x
    S_loc = S0 - 3 * lo_x
    margin_4_half = (3 * N_width) // 2 - S_loc

    metrics = {
        "k": k,
        "n": n,
        "k_mod_3": k % 3,
        "kernel": kernel,
        "j0": j0,
        "lo_x": lo_x,
        "hi_x": hi_x,
        "N_width": N_width,
        "skirt_scale": skirt_scale,
        "cap_frac": cap_frac,
        "skirt_mass": skirt_mass,
        "outer_tail_mass": outer_tail_mass,
        "core_mass": tot_q,
        "min_q_pre_peel": min_q_pre_peel,
        "min_q_post_peel": min_q_post_peel,
        "min_neg_d2_pre": min_neg_d2_pre,
        "min_neg_d2_post": min_neg_d2_post,
        "min_d2_x": min_d2_x,
        "min_d2_dist_lo": (min_d2_x - lo_x) if min_d2_x is not None else None,
        "min_d2_dist_hi": (hi_x - min_d2_x) if min_d2_x is not None else None,
        "d2_ratio": d2_ratio,
        "surplus_q_minus_k": surplus_q_minus_k,
        "S0": S0,
        "S_loc": S_loc,
        "margin_4_half": margin_4_half,
        "S_loc_over_N": S_loc / N_width if N_width > 0 else 0.0,
        "outer_ok": outer_ok,
        "step1_2_ok": outer_ok and min_q_post_peel > 0 and min_neg_d2_post >= 0 and surplus_q_minus_k >= -1e-12,
    }

    if diagnose and min_d2_x is not None:
        pre_val = neg_d2_pre[min_d2_idx]
        post_val = neg_d2_post[min_d2_idx]
        # Contribution of each outer-tail point x to delta = neg_d2_pre - neg_d2_post at min_d2_x
        contribs = []
        for x, wx, a_lo, a_hi, ws in peel_events:
            L = a_hi - a_lo + 1
            def get_s(a):
                if a_lo <= a <= a_hi:
                    return 2.0 * wx * ws[a - a_lo]
                return 0.0
            d2_sub = 2.0 * get_s(min_d2_x) - get_s(min_d2_x - 1) - get_s(min_d2_x + 1)
            if abs(d2_sub) > 1e-15:
                contribs.append({
                    "x": x,
                    "side": "left" if x < lo_x else "right",
                    "dist_to_core": (lo_x - x) if x < lo_x else (x - hi_x),
                    "wx": wx,
                    "a_lo": a_lo,
                    "a_hi": a_hi,
                    "L": L,
                    "hits_boundary": (min_d2_x == a_lo or min_d2_x == a_hi),
                    "hits_boundary_adj": (min_d2_x == a_lo + 1 or min_d2_x == a_hi - 1),
                    "d2_sub": d2_sub,
                    "frac_of_total_drop": d2_sub / (pre_val - post_val) if (pre_val - post_val) != 0 else 0.0,
                })
        contribs.sort(key=lambda c: -c["d2_sub"])
        # Summary by dist_to_core==1 vs >1 and by L <= 10 vs >10
        tot_drop = pre_val - post_val
        metrics["diagnosis"] = {
            "min_d2_x": min_d2_x,
            "dist_lo": min_d2_x - lo_x,
            "dist_hi": hi_x - min_d2_x,
            "neg_d2_pre_at_x": pre_val,
            "neg_d2_post_at_x": post_val,
            "total_d2_drop": tot_drop,
            "num_peel_events": len(peel_events),
            "num_contributing_events": len(contribs),
            "top_10_contributors": contribs[:10],
            "share_dist_le_3": sum(c["d2_sub"] for c in contribs if c["dist_to_core"] <= 3) / tot_drop if tot_drop != 0 else 0.0,
            "share_dist_eq_1": sum(c["d2_sub"] for c in contribs if c["dist_to_core"] == 1) / tot_drop if tot_drop != 0 else 0.0,
            "share_L_le_10": sum(c["d2_sub"] for c in contribs if c["L"] <= 10) / tot_drop if tot_drop != 0 else 0.0,
            "share_L_le_20": sum(c["d2_sub"] for c in contribs if c["L"] <= 20) / tot_drop if tot_drop != 0 else 0.0,
            "share_hits_boundary": sum(c["d2_sub"] for c in contribs if c["hits_boundary"]) / tot_drop if tot_drop != 0 else 0.0,
        }

    if not metrics["step1_2_ok"]:
        return False, metrics

    # Step 3: right-endpoint surplus trim
    vals_trim = list(vals)
    trim_triples = []
    surplus_num = 3.0 * sum((lo_x + i) * vals_trim[i] for i in range(len(vals_trim))) - S0 * sum(vals_trim)
    cur_hi_idx = len(vals_trim) - 1
    ok_trim = True
    while surplus_num > 1e-14:
        cur_x = lo_x + cur_hi_idx
        denom = 3.0 * cur_x - S0
        if denom <= 0 or cur_hi_idx < 1:
            ok_trim = False
            break
        need = surplus_num / denom
        if need <= vals_trim[cur_hi_idx]:
            vals_trim[cur_hi_idx] -= need
            trim_triples.append((cur_x, need / 3.0))
            surplus_num = 0.0
        else:
            take = vals_trim[cur_hi_idx]
            vals_trim[cur_hi_idx] = 0.0
            trim_triples.append((cur_x, take / 3.0))
            surplus_num -= take * denom
            cur_hi_idx -= 1
    metrics["trim_ok"] = ok_trim
    if not ok_trim:
        return False, metrics

    if not build_cert:
        ok_step4 = (cur_hi_idx <= S_loc <= 2 * cur_hi_idx) if cur_hi_idx >= 2 else True
        metrics["step4_ok"] = ok_step4
        return ok_step4, metrics

    # Build full explicit triple certificate
    cert = defaultdict(float)
    max_j = max((j for j, v in s_skirt.items() if v > 0), default=j0)
    for r in range(j0, max_j + 1):
        h_r = h0 if r == j0 else s_skirt[r]
        h_next = s_skirt.get(r + 1, 0.0)
        delta = h_r - h_next
        if delta > 1e-18:
            mass_u = delta * (2 * r + 1)
            for shift_t, wt_s in skirt_shifts:
                add_convolved_uniform(cert, r, shift_t, mass_u * wt_s)

    for a, b, c, w_t in peel_triples:
        add_triple(cert, a, b, c, w_t)

    for cur_x, w_tr in trim_triples:
        add_triple(cert, cur_x, cur_x, cur_x, w_tr)

    if not decompose_concave_core_3cm(vals_trim, lo_x, S0, cert):
        metrics["step4_ok"] = False
        return False, metrics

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
    metrics["num_triples"] = len(cert)
    metrics["min_triple_sum"] = min_sum
    metrics["l1_err"] = l1_err
    metrics["step4_ok"] = (l1_err < 1e-12)
    return l1_err < 1e-12, metrics


def build_zero_lp_certificate(k, n, p, kernels=("quartic", "sin4", "quadratic", "triangular", "box"), build_cert=True):
    mean, sig, m, w0, w1, S_target, skirt_shifts = get_setup(k, p)
    for kernel in kernels:
        for alpha in [0.80, 0.85, 0.75, 0.95, 1.05, 1.15, 0.65]:
            j0 = max(2, int(round(alpha * sig)))
            boxes = [(m - j0, m + (1 if w1 > 0 else 0) + j0)]
            if w1 > 0.7:
                boxes.append((m + 1 - j0, m + 1 + j0))
            for lo_x, hi_x in boxes:
                for skirt_scale in [0.995, 0.95]:
                    for cap_frac in [0.78, 0.82, 0.75, 0.85, 0.72, 0.96, 0.90, 0.60]:
                        ok, metrics = evaluate_params(
                            k, n, p, mean, m, w0, w1, S_target, skirt_shifts,
                            j0, lo_x, hi_x, skirt_scale, cap_frac,
                            kernel=kernel, build_cert=build_cert,
                        )
                        if ok:
                            metrics["alpha"] = alpha
                            return True, metrics
    return False, None


def fit_loglog_exponent(ks, ys):
    pts = [(math.log(k), math.log(y)) for k, y in zip(ks, ys) if y > 0]
    if len(pts) < 3:
        return None
    n = len(pts)
    mx = sum(x for x, _ in pts) / n
    my = sum(y for _, y in pts) / n
    sxx = sum((x - mx) ** 2 for x, _ in pts)
    sxy = sum((x - mx) * (y - my) for x, y in pts)
    b = sxy / sxx
    a = my - b * mx
    ss_tot = sum((y - my) ** 2 for _, y in pts)
    ss_res = sum((y - (a + b * x)) ** 2 for x, y in pts)
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
    return {"exponent": round(b, 5), "prefactor": round(math.exp(a), 6), "r2": round(r2, 4), "n_pts": n}


def main():
    t0 = time.time()

    scan_ks = [270, 300, 400, 500, 700, 1000, 1400, 2000, 3000, 4000, 5000, 7500, 10000]
    scan_probs = {}
    for k in scan_ks:
        n = frontier_n_l3(k)
        scan_probs[k] = (n, float_probs(k, n))
    t_probs = time.time() - t0
    print(f"Computed {len(scan_ks)} scan distributions up to k=10000 in {t_probs:.2f}s")

    alphas = [0.75, 0.80, 0.85]
    cap_fracs = [0.75, 0.78, 0.82, 0.85]
    skirt_scale = 0.995
    kernels = ("quadratic", "quartic", "sin4")

    fixed_scans = {}
    scaling_fits = {}
    summary_table = []

    for alpha in alphas:
        for cap_frac in cap_fracs:
            for kernel in kernels:
                key = f"{kernel}_a{alpha}_c{cap_frac}"
                rows = []
                for k in scan_ks:
                    n, p = scan_probs[k]
                    mean, sig, m_val, w0, w1, S_target, skirt_shifts = get_setup(k, p)
                    j0 = max(2, int(round(alpha * sig)))
                    lo_x = m_val - j0
                    hi_x = m_val + (1 if w1 > 0 else 0) + j0
                    ok, metrics = evaluate_params(
                        k, n, p, mean, m_val, w0, w1, S_target, skirt_shifts,
                        j0, lo_x, hi_x, skirt_scale, cap_frac,
                        kernel=kernel, build_cert=False,
                        diagnose=(k == 3000 and kernel in ("quadratic", "quartic", "sin4") and alpha in (0.75, 0.85) and cap_frac == 0.78),
                    )
                    metrics["ok_fixed"] = ok
                    rows.append(metrics)
                fixed_scans[key] = rows
                pos_ratios = [r["d2_ratio"] for r in rows if r["d2_ratio"] > 0]
                min_ratio = min(r["d2_ratio"] for r in rows)
                pass_count = sum(1 for r in rows if r["ok_fixed"])
                fit = {
                    "kernel": kernel,
                    "alpha": alpha,
                    "cap_frac": cap_frac,
                    "pass_count": pass_count,
                    "total": len(rows),
                    "min_d2_ratio": round(min_ratio, 6),
                    "max_d2_ratio": round(max(r["d2_ratio"] for r in rows), 6),
                    "d2_ratio_at_10000": round(rows[-1]["d2_ratio"], 6),
                    "d2_ratio_at_3000": round(rows[scan_ks.index(3000)]["d2_ratio"], 6),
                    "failed_ks": [r["k"] for r in rows if not r["ok_fixed"]],
                    "min_q_post_peel": fit_loglog_exponent(scan_ks, [r["min_q_post_peel"] for r in rows]),
                    "min_neg_d2_pre": fit_loglog_exponent(scan_ks, [r["min_neg_d2_pre"] for r in rows]),
                    "min_neg_d2_post": fit_loglog_exponent(scan_ks, [r["min_neg_d2_post"] for r in rows]),
                    "d2_ratio": fit_loglog_exponent(scan_ks, [r["d2_ratio"] for r in rows]),
                    "outer_tail_mass": fit_loglog_exponent(scan_ks, [r["outer_tail_mass"] for r in rows]),
                    "N_width": fit_loglog_exponent(scan_ks, [r["N_width"] for r in rows]),
                }
                scaling_fits[key] = fit
                summary_table.append(fit)

    # Extra targeted diagnosis for Round 10 exact config (0.75, 0.995, 0.72) at k=3000 and neighbors
    r10_diag = {}
    for alpha, cap_frac in [(0.85, 0.78), (0.75, 0.72)]:
        for kernel in ("quadratic", "quartic", "sin4"):
            sub = {}
            for k in [2000, 3000, 4000, 5000, 7500, 10000]:
                n, p = scan_probs[k]
                mean, sig, m_val, w0, w1, S_target, skirt_shifts = get_setup(k, p)
                j0 = max(2, int(round(alpha * sig)))
                lo_x = m_val - j0
                hi_x = m_val + (1 if w1 > 0 else 0) + j0
                ok, metrics = evaluate_params(
                    k, n, p, mean, m_val, w0, w1, S_target, skirt_shifts,
                    j0, lo_x, hi_x, skirt_scale, cap_frac,
                    kernel=kernel, build_cert=False,
                    diagnose=(k == 3000),
                )
                sub[str(k)] = {
                    "ok": ok,
                    "d2_ratio": metrics["d2_ratio"],
                    "min_neg_d2_pre": metrics["min_neg_d2_pre"],
                    "min_neg_d2_post": metrics["min_neg_d2_post"],
                    "min_d2_x": metrics["min_d2_x"],
                    "dist_lo": metrics["min_d2_dist_lo"],
                    "dist_hi": metrics["min_d2_dist_hi"],
                    "min_q_post_peel": metrics["min_q_post_peel"],
                    "diagnosis": metrics.get("diagnosis"),
                }
            r10_diag[f"{kernel}_a{alpha}_c{cap_frac}"] = sub

    # 3. Contiguous Zero-LP explicit 3-copy certificate verification for ALL 200 integers 1001 <= k <= 1200
    t_ext0 = time.time()
    ext_passed = 0
    ext_failed = []
    ext_by_mod3 = {0: 0, 1: 0, 2: 0}
    ext_by_kernel = defaultdict(int)
    ext_max_l1 = 0.0
    ext_min_q = 1e9
    ext_min_d2_post = 1e9
    ext_min_surplus = 1e9

    for k in range(1001, 1201):
        n = frontier_n_l3(k)
        p = float_probs(k, n)
        ok, m = build_zero_lp_certificate(k, n, p, build_cert=True)
        if ok:
            ext_passed += 1
            ext_by_mod3[k % 3] += 1
            ext_by_kernel[m["kernel"]] += 1
            ext_max_l1 = max(ext_max_l1, m["l1_err"])
            ext_min_q = min(ext_min_q, m["min_q_post_peel"])
            ext_min_d2_post = min(ext_min_d2_post, m["min_neg_d2_post"])
            ext_min_surplus = min(ext_min_surplus, m["surplus_q_minus_k"])
        else:
            ext_failed.append(k)
    print(f"Extended range 1001..1200: {ext_passed}/200 passed in {time.time() - t_ext0:.2f}s, max_l1={ext_max_l1:.3e}")

    # 4. Sampled high-k triples: {7500, 7501, 7502, 10000, 10001, 10002}
    t_hi0 = time.time()
    high_ks = [7500, 7501, 7502, 10000, 10001, 10002]
    high_passed = 0
    high_failed = []
    high_max_l1 = 0.0
    high_records = []
    for k in high_ks:
        if k in scan_probs:
            n, p = scan_probs[k]
        else:
            n = frontier_n_l3(k)
            p = float_probs(k, n)
        ok, m = build_zero_lp_certificate(k, n, p, build_cert=True)
        if ok:
            high_passed += 1
            high_max_l1 = max(high_max_l1, m["l1_err"])
            high_records.append({
                "k": m["k"],
                "n": m["n"],
                "k_mod_3": m["k_mod_3"],
                "kernel": m["kernel"],
                "alpha": m["alpha"],
                "cap_frac": m["cap_frac"],
                "min_q_post_peel": m["min_q_post_peel"],
                "min_neg_d2_pre": m["min_neg_d2_pre"],
                "min_neg_d2_post": m["min_neg_d2_post"],
                "d2_ratio": m["d2_ratio"],
                "surplus_q_minus_k": m["surplus_q_minus_k"],
                "margin_4_half": m["margin_4_half"],
                "num_triples": m["num_triples"],
                "l1_err": m["l1_err"],
            })
        else:
            high_failed.append(k)
    print(f"High-k triples: {high_passed}/{len(high_ks)} passed in {time.time() - t_hi0:.2f}s, max_l1={high_max_l1:.3e}")

    out = {
        "scan_ks": scan_ks,
        "skirt_scale": skirt_scale,
        "scaling_fits": scaling_fits,
        "fixed_scans": fixed_scans,
        "r10_k3000_diagnosis": r10_diag,
        "extended_range_1001_1200": {
            "k_range": [1001, 1200],
            "total_tested": 200,
            "passed": ext_passed,
            "passed_by_k_mod_3": ext_by_mod3,
            "passed_by_kernel": dict(ext_by_kernel),
            "failed_ks": ext_failed,
            "max_marginal_l1_err": ext_max_l1,
            "min_q_post_peel": ext_min_q,
            "min_neg_d2_post": ext_min_d2_post,
            "min_surplus_q_minus_k": ext_min_surplus,
            "all_passed_l1_lt_1e12": (ext_passed == 200 and ext_max_l1 < 1e-12),
        },
        "frontier_4_to_1200_total": 997 + ext_passed,
        "high_k_triples": {
            "ks": high_ks,
            "total_tested": len(high_ks),
            "passed": high_passed,
            "failed_ks": high_failed,
            "max_marginal_l1_err": high_max_l1,
            "all_passed_l1_lt_1e12": (high_passed == len(high_ks) and high_max_l1 < 1e-12),
            "records": high_records,
        },
        "seconds": round(time.time() - t0, 3),
    }

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "verify_v3_round11_c2_k3_results.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    print("\n=== SUMMARY TABLE (pass / 13, min d2_ratio, d2_ratio @10000, d2_ratio OLS exponent) ===")
    for s in summary_table:
        exp = s["d2_ratio"]["exponent"] if s["d2_ratio"] else None
        r2 = s["d2_ratio"]["r2"] if s["d2_ratio"] else None
        print(f"{s['kernel']:>9s} a={s['alpha']:.2f} c={s['cap_frac']:.2f} | "
              f"{s['pass_count']:2d}/{s['total']} | "
              f"min_d2r={s['min_d2_ratio']:+.4f} | d2r@3k={s['d2_ratio_at_3000']:+.4f} | d2r@10k={s['d2_ratio_at_10000']:+.4f} | "
              f"exp={exp} (R2={r2}) | fail={s['failed_ks']}")


if __name__ == "__main__":
    main()
