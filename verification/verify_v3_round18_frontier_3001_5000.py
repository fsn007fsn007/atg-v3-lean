#!/usr/bin/env python3
"""
ATG Version 3 — Round 18 (Arm B): Extended Contiguous Zero-Gap Frontier for l = 3
Verifies ALL 2,000 consecutive integers 3,001 <= k <= 5,000 using the Round 12/13/15
Step 1.5 far-tail opposite-tail pre-peeling Zero-LP 3-copy certificate builder.

Extends the 100% contiguous zero-gap verified l = 3 frontier from:
  4 <= k <= 3,000 (2,997/2,997)
to:
  4 <= k <= 5,000 (4,997/4,997)

Performance optimizations (all mathematically equivalent to Round 15):
  - Pre-allocated in-place NumPy buffers for exact float64 occupancy DP.
  - Cached NumPy arrays for uniform zero-3cm triples.
  - Vectorized NumPy 3-sort + int64 triple-key packing + np.unique/bincount
    for certificate assembly and independent L1 verification.
  - Multiprocessing across available CPU cores.
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import time
from collections import defaultdict
import numpy as np


_UNIFORM_CACHE = {}


def _get_uniform_zero_3cm_arrays(r):
    """Cached NumPy arrays (y1, y2, y3) for uniform_zero_3cm_triples(r)."""
    cached = _UNIFORM_CACHE.get(r)
    if cached is not None:
        return cached
    j1 = np.arange(r + 1, dtype=np.int64)
    j2 = np.arange(r, dtype=np.int64)
    y1 = np.concatenate([j1 - r, j2 + 1])
    y2 = np.concatenate([j1, j2 - r])
    y3 = np.concatenate([r - 2 * j1, r - 1 - 2 * j2])
    _UNIFORM_CACHE[r] = (y1, y2, y3)
    return y1, y2, y3


def float_probs_array(k, n):
    """Exact DP occupancy distribution via pre-allocated in-place NumPy float64.
    Returns array p_occ of length k+1 indexed by x = k - j (number of empty bins).
    """
    p = np.zeros(k + 1, dtype=np.float64)
    nxt = np.zeros(k + 1, dtype=np.float64)
    tmp = np.zeros(k + 1, dtype=np.float64)
    p[0] = 1.0
    js = np.arange(1, k + 1, dtype=np.float64)
    inv_k = 1.0 / k
    stay = js * inv_k
    grow = (k - js + 1.0) * inv_k
    for step in range(1, n + 1):
        m = step if step < k else k
        nxt[0] = 0.0
        np.multiply(stay[:m], p[1:m + 1], out=nxt[1:m + 1])
        np.multiply(grow[:m], p[:m], out=tmp[:m])
        nxt[1:m + 1] += tmp[:m]
        p, nxt = nxt, p
    # Reverse index: x = k - j
    return p[::-1].copy()


def frontier_n_l3(k):
    """Exact n = floor(ln 3 / ln(k/(k-1))) verified by exact integer powers."""
    n = int(math.log(3.0) / math.log(k / (k - 1)))
    while pow(k, n + 1) <= 3 * pow(k - 1, n + 1):
        n += 1
    while pow(k, n) > 3 * pow(k - 1, n):
        n -= 1
    assert 3 * pow(k - 1, n) >= pow(k, n), f"Lower integer-power check failed for k={k}, n={n}"
    assert 3 * pow(k - 1, n + 1) < pow(k, n + 1), f"Upper integer-power check failed for k={k}, n={n}"
    return n


def add_triple(cert, a, b, c, w):
    if w > 1e-18:
        if a > b:
            a, b = b, a
        if b > c:
            b, c = c, b
        if a > b:
            a, b = b, a
        cert[(a, b, c)] += w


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


def peel_weights(a_lo, a_hi, kernel="quadratic"):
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


def get_setup(k, p_arr):
    xs = np.arange(k + 1, dtype=np.float64)
    mean = float(np.dot(xs, p_arr))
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


def _emit_convolved_uniform_vec(key_chunks, w_chunks, B, r, shift_triple, total_weight):
    """Vectorized emission of convolved uniform zero-3cm triples as packed int64 keys."""
    if total_weight <= 1e-18:
        return
    y1, y2, y3 = _get_uniform_zero_3cm_arrays(r)
    n_rows = y1.shape[0]
    w_each = total_weight / (9.0 * n_rows)
    if w_each <= 1e-18:
        return
    z1, z2, z3 = shift_triple
    for s1, s2, s3 in ((z1, z2, z3), (z2, z3, z1), (z3, z1, z2)):
        a = y1 + s1
        b = y2 + s2
        c = y3 + s3
        # Branchless 3-element sorting network in NumPy
        t = np.minimum(a, b)
        b = np.maximum(a, b)
        a = t
        t = np.minimum(b, c)
        c = np.maximum(b, c)
        b = t
        t = np.minimum(a, b)
        b = np.maximum(a, b)
        a = t
        keys = (a * B + b) * B + c
        key_chunks.append(keys)
        w_chunks.append(np.full(n_rows, w_each, dtype=np.float64))


def evaluate_r12(k, n, p_arr, mean, m, w0, w1, S_target, skirt_shifts,
                 j0, lo_x, hi_x, skirt_scale=0.999, cap_frac=0.90,
                 s2_scale=0.999, h2_frac=0.50, use_step15=True,
                 kernel="quadratic", build_cert=True):
    q = {int(x): float(p_arr[x]) for x in np.nonzero(p_arr > 0.0)[0]}

    # Step 1: Primary symmetric convolved-uniform skirt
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

    # Step 1.5a: Second residual convolved-uniform symmetric skirt on q
    s2_shift = None
    s2_w = {}
    s2_skirt = {}
    h2_val = 0.0
    if use_step15:
        if 3 * m >= S_target:
            s2_shift = (m, m, m)
            s2_w = {m: 1.0}
        elif 3 * m + 1 == S_target:
            s2_shift = (m, m, m + 1)
            s2_w = {m: 2.0 / 3.0, m + 1: 1.0 / 3.0}
        else:
            s2_shift = (m, m + 1, m + 1)
            s2_w = {m: 1.0 / 3.0, m + 1: 2.0 / 3.0}

        cur_min = 1e9
        for j in range(j0 + 1, k + 1):
            cands = []
            for z in s2_w:
                cands.append(max(0.0, q.get(z - j, 0.0)))
                cands.append(max(0.0, q.get(z + j, 0.0)))
            val = min(cands)
            if val < cur_min:
                cur_min = val
            s2_skirt[j] = s2_scale * cur_min

        core_min_pre = min(q.get(x, 0.0) for x in range(lo_x, hi_x + 1))
        h2_val = min(s2_skirt[j0 + 1], max(0.0, h2_frac * core_min_pre))
        for j in range(j0 + 1, k + 1):
            if s2_skirt[j] > h2_val:
                s2_skirt[j] = h2_val
        if h2_val > 0:
            for z, wz in s2_w.items():
                for x in range(z - j0, z + j0 + 1):
                    q[x] = q.get(x, 0.0) - wz * h2_val
        for j in range(j0 + 1, k + 1):
            sj = s2_skirt[j]
            if sj > 0:
                for z, wz in s2_w.items():
                    q[z - j] = q.get(z - j, 0.0) - wz * sj
                    q[z + j] = q.get(z + j, 0.0) - wz * sj

    vals_pre = [q.get(x, 0.0) for x in range(lo_x, hi_x + 1)]
    min_q_pre_peel = min(vals_pre)
    tot_q_post_skirt = sum(q.values())
    skirt_mass = 1.0 - tot_q_post_skirt
    outer_tail_mass = sum(v for x, v in q.items() if (x < lo_x or x > hi_x) and v > 0)
    neg_d2_pre = [2.0 * vals_pre[i] - vals_pre[i - 1] - vals_pre[i + 1] for i in range(1, len(vals_pre) - 1)]
    min_neg_d2_pre = min(neg_d2_pre) if neg_d2_pre else 0.0

    peel_triples = []
    step15b_mass = 0.0

    # Step 1.5b: Far-tail opposite-tail pre-peeling for points where a_lo > a_hi
    if use_step15:
        outer_xs_15b = sorted(
            (x for x in q.keys() if (x < lo_x or x > hi_x) and q[x] > 0),
            key=lambda x: -abs(x - mean),
        )
        for x in outer_xs_15b:
            wx = q.get(x, 0.0)
            if wx <= 0:
                continue
            rem = S_target - x
            a_lo = max(lo_x, rem - hi_x)
            a_hi = min(hi_x, rem - lo_x)
            if a_lo <= a_hi:
                continue
            c_list = []
            for c in range(lo_x, hi_x + 1):
                y = rem - c
                if (x < lo_x and hi_x < y <= k) or (x > hi_x and 0 <= y < lo_x):
                    if q.get(y, 0.0) > 0:
                        c_list.append((c, y))
            if c_list:
                ws = [float((c - lo_x + 1) * (hi_x - c + 1)) for c, _ in c_list]
                rem_wx = wx
                active = list(zip(c_list, ws))
                while rem_wx > 0 and active:
                    sw = sum(w for _, w in active)
                    max_frac = 1.0
                    sat = False
                    for (c, y), w in active:
                        alloc = rem_wx * (w / sw)
                        qy = q.get(y, 0.0)
                        if alloc >= qy:
                            f_y = qy / alloc if alloc > 0 else 0.0
                            if f_y < max_frac:
                                max_frac = f_y
                                sat = True
                    nxt = []
                    used = 0.0
                    for (c, y), w in active:
                        alloc = rem_wx * max_frac * (w / sw)
                        qy = q.get(y, 0.0)
                        if alloc > qy:
                            alloc = qy
                        if alloc > 0:
                            q[y] -= alloc
                            q[c] -= alloc
                            peel_triples.append((x, c, y, alloc))
                            used += alloc
                            step15b_mass += alloc
                        if q.get(y, 0.0) > 1e-18:
                            nxt.append(((c, y), w))
                    rem_wx -= used
                    active = nxt
                    if not sat or used <= 0:
                        break
                q[x] = max(0.0, rem_wx)

            # Residual ultra-far-tail cleanup for left-tail points (x + 2*hi_x < S_target)
            wx = q.get(x, 0.0)
            if wx > 0 and x < lo_x:
                y_lo = max(hi_x + 1, rem - k)
                y_hi = min(k, rem - lo_x)
                for y in range(y_lo, y_hi + 1):
                    if wx <= 0:
                        break
                    c = rem - y
                    if not (0 <= c <= k) or c == x or c == y:
                        continue
                    avail = min(wx, q.get(y, 0.0), q.get(c, 0.0))
                    if avail > 0:
                        q[x] -= avail
                        q[y] -= avail
                        q[c] -= avail
                        peel_triples.append((x, c, y, avail))
                        wx -= avail
                        step15b_mass += avail

    # Step 2: Remaining outer-tail peeling with symmetric kernel
    ok_peel = True
    outer_xs = sorted((x for x in q.keys() if x < lo_x or x > hi_x), key=lambda x: -abs(x - mean))
    for x in outer_xs:
        wx = q.get(x, 0.0)
        if wx <= 0:
            continue
        rem = S_target - x
        a_lo = max(lo_x, rem - hi_x)
        a_hi = min(hi_x, rem - lo_x)
        if a_lo <= a_hi:
            q[x] = 0.0
            ws = peel_weights(a_lo, a_hi, kernel)
            for idx, a in enumerate(range(a_lo, a_hi + 1)):
                wa = wx * ws[idx]
                q[a] = q.get(a, 0.0) - 2.0 * wa
                peel_triples.append((x, a, rem - a, wa))
        else:
            a1 = rem // 2
            a2 = rem - a1
            if 0 <= a1 and a2 <= k and ((a1 != a2 and q.get(a1, 0.0) >= wx and q.get(a2, 0.0) >= wx) or (a1 == a2 and q.get(a1, 0.0) >= 2.0 * wx)):
                q[x] = 0.0
                q[a1] -= wx
                q[a2] -= wx
                peel_triples.append((x, a1, a2, wx))
            elif x > hi_x and x + 2 * lo_x >= S_target:
                q[x] = 0.0
                q[lo_x] -= 2.0 * wx
                peel_triples.append((x, lo_x, lo_x, wx))
            elif x < lo_x and x + 2 * hi_x >= S_target:
                q[x] = 0.0
                q[hi_x] -= 2.0 * wx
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

    tot_q = sum(vals)
    mean_q = sum((lo_x + i) * vals[i] for i in range(len(vals))) / tot_q if tot_q > 0 else 0.0
    surplus_q_minus_k = 3.0 * mean_q - k
    S0 = max(k, int(math.floor(3.0 * mean_q)))
    N_width = hi_x - lo_x
    S_loc = S0 - 3 * lo_x

    metrics = {
        "k": k,
        "n": n,
        "k_mod_3": k % 3,
        "kernel": kernel,
        "use_step15": use_step15,
        "j0": j0,
        "lo_x": lo_x,
        "hi_x": hi_x,
        "N_width": N_width,
        "skirt_scale": skirt_scale,
        "cap_frac": cap_frac,
        "s2_scale": s2_scale,
        "h2_frac": h2_frac,
        "skirt_mass": skirt_mass,
        "outer_tail_mass": outer_tail_mass,
        "step15b_mass": step15b_mass,
        "core_mass": tot_q,
        "min_q_pre_peel": min_q_pre_peel,
        "min_q_post_peel": min_q_post_peel,
        "min_neg_d2_pre": min_neg_d2_pre,
        "min_neg_d2_post": min_neg_d2_post,
        "d2_ratio": d2_ratio,
        "surplus_q_minus_k": surplus_q_minus_k,
        "S0": S0,
        "S_loc": S_loc,
        "outer_ok": outer_ok,
        "step1_2_ok": (
            outer_ok
            and min_q_post_peel > 0
            and min_neg_d2_post > 0
            and d2_ratio > 0
            and surplus_q_minus_k > 0
        ),
    }

    if not metrics["step1_2_ok"]:
        return False, metrics

    # Step 3: Right-endpoint surplus trim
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

    # Build full explicit triple certificate (packed int64 keys via NumPy + dict for small core)
    B = k + 1
    key_chunks = []
    w_chunks = []

    # Emit Step 1 convolved-uniform skirt
    max_j = max((j for j, v in s_skirt.items() if v > 0), default=j0)
    for r in range(j0, max_j + 1):
        h_r = h0 if r == j0 else s_skirt[r]
        h_next = s_skirt.get(r + 1, 0.0)
        delta = h_r - h_next
        if delta > 1e-18:
            mass_u = delta * (2 * r + 1)
            for shift_t, wt_s in skirt_shifts:
                _emit_convolved_uniform_vec(key_chunks, w_chunks, B, r, shift_t, mass_u * wt_s)

    # Emit Step 1.5a convolved-uniform residual skirt
    if use_step15 and h2_val > 0 and s2_shift is not None:
        max_j2 = max((j for j, v in s2_skirt.items() if v > 0), default=j0)
        for r in range(j0, max_j2 + 1):
            h_r = h2_val if r == j0 else s2_skirt[r]
            h_next = s2_skirt.get(r + 1, 0.0)
            delta = h_r - h_next
            if delta > 1e-18:
                mass_u = delta * (2 * r + 1)
                _emit_convolved_uniform_vec(key_chunks, w_chunks, B, r, s2_shift, mass_u)

    # Emit Step 1.5b + Step 2 peeling triples + Step 3 trim + Step 4 core into small dict
    small_cert = defaultdict(float)
    for a, b, c, w_t in peel_triples:
        add_triple(small_cert, a, b, c, w_t)
    for cur_x, w_tr in trim_triples:
        add_triple(small_cert, cur_x, cur_x, cur_x, w_tr)
    if not decompose_concave_core_3cm(vals_trim, lo_x, S0, small_cert):
        metrics["step4_ok"] = False
        return False, metrics

    if small_cert:
        s_keys = np.fromiter(
            ((a * B + b) * B + c for (a, b, c) in small_cert.keys()),
            dtype=np.int64,
            count=len(small_cert),
        )
        s_ws = np.fromiter(small_cert.values(), dtype=np.float64, count=len(small_cert))
        key_chunks.append(s_keys)
        w_chunks.append(s_ws)

    all_keys = np.concatenate(key_chunks)
    all_ws = np.concatenate(w_chunks)

    # Deduplicate and sum weights for identical triples
    uniq_keys, inv = np.unique(all_keys, return_inverse=True)
    uniq_ws = np.bincount(inv, weights=all_ws)

    # Unpack sorted (a, b, c)
    c_arr = uniq_keys % B
    tmp = uniq_keys // B
    b_arr = tmp % B
    a_arr = tmp // B

    # Independent certificate verification (all vectorized)
    assert bool(np.all((0 <= a_arr) & (a_arr <= b_arr) & (b_arr <= c_arr) & (c_arr <= k))), (
        f"Out-of-range triple for k={k}"
    )
    sums = a_arr + b_arr + c_arr
    min_sum = int(sums.min())
    assert min_sum >= k, f"Sum < k: min_sum={min_sum} for k={k}"
    assert bool(np.all(uniq_ws > 0.0)), f"Non-positive weight for k={k}"

    rec = (
        np.bincount(a_arr, weights=uniq_ws, minlength=k + 1)
        + np.bincount(b_arr, weights=uniq_ws, minlength=k + 1)
        + np.bincount(c_arr, weights=uniq_ws, minlength=k + 1)
    )
    l1_err = float(np.sum(np.abs(rec - p_arr)))

    metrics["num_triples"] = int(uniq_keys.shape[0])
    metrics["min_triple_sum"] = min_sum
    metrics["l1_err"] = l1_err
    metrics["step4_ok"] = (l1_err < 1e-12)
    return l1_err < 1e-12, metrics


def build_zero_lp_certificate(k, n, p_arr, build_cert=True):
    mean, sig, m, w0, w1, S_target, skirt_shifts = get_setup(k, p_arr)
    primary_grid = [
        (True, 0.75, 0.90, 0.50),
        (True, 0.75, 0.90, 0.55),
        (True, 0.80, 0.90, 0.50),
        (True, 0.70, 0.85, 0.45),
        (True, 0.75, 0.85, 0.65),
        (True, 0.80, 0.94, 0.55),
        (True, 0.75, 0.94, 0.55),
        (True, 0.85, 0.75, 0.65),
        (True, 0.80, 0.78, 0.55),
        (True, 0.85, 0.78, 0.55),
        (True, 0.70, 0.80, 0.60),
        (True, 0.65, 0.90, 0.55),
    ]
    for idx, (use_15, alpha, cap_frac, h2_frac) in enumerate(primary_grid):
        j0 = max(2, int(round(alpha * sig)))
        lo_x = m - j0
        hi_x = m + (1 if w1 > 0 else 0) + j0
        ok, metrics = evaluate_r12(
            k, n, p_arr, mean, m, w0, w1, S_target, skirt_shifts,
            j0, lo_x, hi_x, skirt_scale=0.999, cap_frac=cap_frac,
            s2_scale=0.999, h2_frac=h2_frac, use_step15=use_15,
            kernel="quadratic", build_cert=build_cert,
        )
        if ok:
            metrics["alpha"] = alpha
            metrics["used_primary_fixed"] = (idx == 0)
            metrics["config_used"] = f"s15={use_15},a={alpha:.2f},c={cap_frac:.2f},h2={h2_frac:.2f}"
            return True, metrics

    # Fallback Stage 2: pure Round 11 quadratic kernel without Step 1.5
    for alpha in [0.80, 0.85, 0.75, 0.90, 0.70]:
        j0 = max(2, int(round(alpha * sig)))
        lo_x = m - j0
        hi_x = m + (1 if w1 > 0 else 0) + j0
        for cap_frac in [0.75, 0.78, 0.82, 0.85, 0.72, 0.90]:
            ok, metrics = evaluate_r12(
                k, n, p_arr, mean, m, w0, w1, S_target, skirt_shifts,
                j0, lo_x, hi_x, skirt_scale=0.999, cap_frac=cap_frac,
                s2_scale=0.999, h2_frac=0.0, use_step15=False,
                kernel="quadratic", build_cert=build_cert,
            )
            if ok:
                metrics["alpha"] = alpha
                metrics["used_primary_fixed"] = False
                metrics["config_used"] = f"s15=False,a={alpha:.2f},c={cap_frac:.2f},h2=0.00"
                return True, metrics

    # Fallback Stage 3: extended kernel / h2_frac / skirt_scale grid for ultra-tight k % 3 == 0 cases
    stage3_grid = [
        (True, "quadratic", 0.999, 0.70, 0.90, 0.50),
        (True, "quadratic", 0.999, 0.85, 0.65, 0.75),
        (True, "quadratic", 0.999, 0.85, 0.60, 0.75),
        (True, "quadratic", 0.999, 0.80, 0.60, 0.75),
        (True, "quadratic", 0.999, 0.95, 0.30, 0.95),
        (True, "quadratic", 0.999, 0.95, 0.05, 0.95),
        (True, "quartic",   0.999, 0.95, 0.95, 0.40),
        (True, "quartic",   0.999, 0.90, 0.50, 0.75),
        (False, "quadratic", 0.900, 0.75, 0.70, 0.00),
        (True, "sin4",      0.990, 0.95, 0.30, 0.95),
    ]
    for use_15, kernel, sk_scale, alpha, cap_frac, h2_frac in stage3_grid:
        j0 = max(2, int(round(alpha * sig)))
        lo_x = m - j0
        hi_x = m + (1 if w1 > 0 else 0) + j0
        ok, metrics = evaluate_r12(
            k, n, p_arr, mean, m, w0, w1, S_target, skirt_shifts,
            j0, lo_x, hi_x, skirt_scale=sk_scale, cap_frac=cap_frac,
            s2_scale=sk_scale, h2_frac=h2_frac, use_step15=use_15,
            kernel=kernel, build_cert=build_cert,
        )
        if ok:
            metrics["alpha"] = alpha
            metrics["used_primary_fixed"] = False
            metrics["config_used"] = (
                f"s15={use_15},ker={kernel},sk={sk_scale:.3f},"
                f"a={alpha:.2f},c={cap_frac:.2f},h2={h2_frac:.2f}"
            )
            return True, metrics
    return False, None


def verify_one_k(k):
    n = frontier_n_l3(k)
    p_arr = float_probs_array(k, n)
    ok, met = build_zero_lp_certificate(k, n, p_arr, build_cert=True)
    return k, ok, met


def run_spotcheck():
    t0 = time.time()
    spot_ks = [3001, 3223, 3445, 3667, 3889, 4111, 4333, 4555, 4777, 5000]
    passed = 0
    max_l1 = 0.0
    min_d2_ratio = 1e9
    min_core_mass = 1e9
    for k in spot_ks:
        _, ok, met = verify_one_k(k)
        status = "PASS" if ok else "FAIL"
        if ok:
            passed += 1
            max_l1 = max(max_l1, met["l1_err"])
            min_d2_ratio = min(min_d2_ratio, met["d2_ratio"])
            min_core_mass = min(min_core_mass, met["core_mass"])
            print(f"k={k} n={met['n']} {status} cfg={met['config_used']} "
                  f"l1={met['l1_err']:.3e} d2r={met['d2_ratio']:.6f} "
                  f"core_m={met['core_mass']:.6f} triples={met['num_triples']}", flush=True)
        else:
            print(f"k={k} FAIL", flush=True)
    dt = time.time() - t0
    print(f"\nQuick spotcheck: {passed}/{len(spot_ks)} passed | max_L1={max_l1:.3e} | "
          f"min_d2_ratio={min_d2_ratio:.6f} | min_core_mass={min_core_mass:.6f} | {dt:.3f}s")
    assert passed == len(spot_ks) and max_l1 < 1e-12


def main():
    parser = argparse.ArgumentParser(description="Round 18 Arm B: Zero-LP l=3 frontier 3001..5000")
    parser.add_argument("--quick-spotcheck", action="store_true",
                        help="Verify 10 representative k values across [3001, 5000] and exit.")
    args = parser.parse_args()

    if args.quick_spotcheck:
        run_spotcheck()
        return

    t0 = time.time()
    k_lo, k_hi = 3001, 5000
    total_tested = k_hi - k_lo + 1
    n_workers = min(os.cpu_count() or 1, 8)
    print(f"Starting Round 18 verification for k in [{k_lo}, {k_hi}] "
          f"({total_tested} pairs) using {n_workers} worker(s)...", flush=True)

    ext_passed = 0
    ext_primary_fixed_passed = 0
    ext_failed = []
    ext_by_mod3 = {0: 0, 1: 0, 2: 0}
    ext_by_config = defaultdict(int)
    ext_fallback_ks = []

    ext_max_l1 = 0.0
    ext_max_l1_k = None
    ext_min_q = 1e9
    ext_min_q_k = None
    ext_min_d2_post = 1e9
    ext_min_d2_post_k = None
    ext_min_d2_ratio = 1e9
    ext_min_d2_ratio_k = None
    ext_min_core_mass = 1e9
    ext_min_core_mass_k = None
    ext_min_surplus = 1e9
    ext_min_surplus_k = None
    ext_min_triple_sum_gap = 10**9
    ext_max_num_triples = 0

    def record_result(k, ok, met):
        nonlocal ext_passed, ext_primary_fixed_passed
        nonlocal ext_max_l1, ext_max_l1_k, ext_min_q, ext_min_q_k
        nonlocal ext_min_d2_post, ext_min_d2_post_k
        nonlocal ext_min_d2_ratio, ext_min_d2_ratio_k
        nonlocal ext_min_core_mass, ext_min_core_mass_k
        nonlocal ext_min_surplus, ext_min_surplus_k
        nonlocal ext_min_triple_sum_gap, ext_max_num_triples
        if ok:
            ext_passed += 1
            if met["used_primary_fixed"]:
                ext_primary_fixed_passed += 1
            else:
                ext_fallback_ks.append({"k": k, "config_used": met["config_used"]})
            ext_by_mod3[k % 3] += 1
            ext_by_config[met["config_used"]] += 1

            if met["l1_err"] > ext_max_l1:
                ext_max_l1 = met["l1_err"]
                ext_max_l1_k = k
            if met["min_q_post_peel"] < ext_min_q:
                ext_min_q = met["min_q_post_peel"]
                ext_min_q_k = k
            if met["min_neg_d2_post"] < ext_min_d2_post:
                ext_min_d2_post = met["min_neg_d2_post"]
                ext_min_d2_post_k = k
            if met["d2_ratio"] < ext_min_d2_ratio:
                ext_min_d2_ratio = met["d2_ratio"]
                ext_min_d2_ratio_k = k
            if met["core_mass"] < ext_min_core_mass:
                ext_min_core_mass = met["core_mass"]
                ext_min_core_mass_k = k
            if met["surplus_q_minus_k"] < ext_min_surplus:
                ext_min_surplus = met["surplus_q_minus_k"]
                ext_min_surplus_k = k
            gap = met["min_triple_sum"] - k
            if gap < ext_min_triple_sum_gap:
                ext_min_triple_sum_gap = gap
            if met["num_triples"] > ext_max_num_triples:
                ext_max_num_triples = met["num_triples"]
        else:
            ext_failed.append(k)

    ks = list(range(k_lo, k_hi + 1))
    if n_workers > 1:
        with mp.Pool(processes=n_workers) as pool:
            iterator = pool.imap_unordered(verify_one_k, ks, chunksize=16)
            done = 0
            for k, ok, met in iterator:
                done += 1
                record_result(k, ok, met)
                if done % 200 == 0:
                    elapsed = time.time() - t0
                    print(f"[progress {done}/{total_tested}] {ext_passed}/{done} passed "
                          f"(primary_fixed={ext_primary_fixed_passed}, max_L1={ext_max_l1:.2e}, "
                          f"failed={len(ext_failed)}) in {elapsed:.2f}s",
                          flush=True)
    else:
        for done, k in enumerate(ks, start=1):
            _, ok, met = verify_one_k(k)
            record_result(k, ok, met)
            if done % 200 == 0:
                elapsed = time.time() - t0
                print(f"[progress {done}/{total_tested}] {ext_passed}/{done} passed "
                      f"(primary_fixed={ext_primary_fixed_passed}, max_L1={ext_max_l1:.2e}, "
                      f"failed={len(ext_failed)}) in {elapsed:.2f}s",
                      flush=True)

    ext_failed.sort()
    ext_fallback_ks.sort(key=lambda d: d["k"])
    runtime = round(time.time() - t0, 3)

    out = {
        "k_range": [k_lo, k_hi],
        "total_tested": total_tested,
        "passed": ext_passed,
        "failed_ks": ext_failed,
        "workers_used": n_workers,
        "primary_fixed_config": {
            "use_step15": True,
            "alpha": 0.75,
            "cap_frac": 0.90,
            "h2_frac": 0.50,
            "skirt_scale": 0.999,
            "s2_scale": 0.999,
            "kernel": "quadratic",
            "passed": ext_primary_fixed_passed,
            "total": total_tested,
            "pass_rate": round(ext_primary_fixed_passed / total_tested, 6),
        },
        "fallback_ks": ext_fallback_ks,
        "fallback_count": len(ext_fallback_ks),
        "passed_by_k_mod_3": ext_by_mod3,
        "passed_by_config": dict(ext_by_config),
        "max_marginal_l1_err": ext_max_l1,
        "max_marginal_l1_err_k": ext_max_l1_k,
        "min_q_post_peel": ext_min_q,
        "min_q_post_peel_k": ext_min_q_k,
        "min_neg_d2_post": ext_min_d2_post,
        "min_neg_d2_post_k": ext_min_d2_post_k,
        "min_d2_ratio": ext_min_d2_ratio,
        "min_d2_ratio_k": ext_min_d2_ratio_k,
        "min_core_mass": ext_min_core_mass,
        "min_core_mass_k": ext_min_core_mass_k,
        "min_surplus_q_minus_k": ext_min_surplus,
        "min_surplus_q_minus_k_at": ext_min_surplus_k,
        "min_triple_sum_minus_k": ext_min_triple_sum_gap,
        "max_num_triples": ext_max_num_triples,
        "all_passed_l1_lt_1e12": (ext_passed == total_tested and ext_max_l1 < 1e-12),
        "all_passed_strict_checks": (
            ext_passed == total_tested
            and ext_max_l1 < 1e-12
            and ext_min_q > 0
            and ext_min_d2_post > 0
            and ext_min_d2_ratio > 0
            and ext_min_core_mass > 0
            and ext_min_surplus > 0
            and ext_min_triple_sum_gap >= 0
        ),
        "frontier_4_to_3000_prior": 2997,
        "frontier_4_to_5000_total": 2997 + ext_passed,
        "seconds": runtime,
    }

    out_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "verify_v3_round18_frontier_3001_5000_results.json",
    )
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    print("\n=== ROUND 18 SUMMARY (3001 <= k <= 5000) ===")
    print(f"Passed: {ext_passed}/{total_tested} (failed={ext_failed})")
    print(f"Single-fixed config (alpha=0.75, cap_frac=0.90, h2_frac=0.50): "
          f"{ext_primary_fixed_passed}/{total_tested} ({100.0 * ext_primary_fixed_passed / total_tested:.2f}%)")
    print(f"Fallback count:      {len(ext_fallback_ks)}")
    print(f"k % 3 breakdown:     {ext_by_mod3}")
    print(f"max_marginal_l1_err: {ext_max_l1:.3e} (at k={ext_max_l1_k})")
    print(f"min_d2_ratio:        {ext_min_d2_ratio:+.6f} (at k={ext_min_d2_ratio_k})")
    print(f"min_neg_d2_post:     {ext_min_d2_post:.6e} (at k={ext_min_d2_post_k})")
    print(f"min_q_post_peel:     {ext_min_q:.6e} (at k={ext_min_q_k})")
    print(f"min_core_mass:       {ext_min_core_mass:.6f} (at k={ext_min_core_mass_k})")
    print(f"min_surplus_q_minus_k: {ext_min_surplus:+.6f} (at k={ext_min_surplus_k})")
    print(f"min_triple_sum_minus_k: {ext_min_triple_sum_gap}")
    print(f"max_num_triples:     {ext_max_num_triples}")
    print(f"Runtime:             {runtime:.3f}s")
    print(f"Frontier 4..5000:    {2997 + ext_passed}/4997")
    print(f"Results written to:  {out_path}")


if __name__ == "__main__":
    main()
