#!/usr/bin/env python3
import os
"""
ATG Version 3 — Round 09 Asymptotics & Bottleneck Analysis for l = 3 Zero-LP 3-CM Construction.

Tests the exact Zero-LP 3-copy routing construction from verify_v3_round07_explicit_3cm.py
on an extended range (k in [451, 700] consecutive + sampled up to k = 2000, all k mod 3),
and measures exact safety margins for every step as a function of k to quantify asymptotic
scaling and pinpoint the true analytic bottleneck for proving a cutoff K_3.
"""
import json
import math
import time
from collections import defaultdict


def exact_probs(k, n):
    w = [1]
    for _ in range(n):
        w = [0] + [j * (w[j] if j < len(w) else 0) + (k - j + 1) * w[j - 1] for j in range(1, min(k, len(w)) + 1)]
    N = pow(k, n)
    return {k - j: c / N for j, c in enumerate(w) if c}


def float_probs(k, n):
    p = [1.0]
    for _ in range(n):
        p = [0.0] + [(j * (p[j] if j < len(p) else 0.0) + (k - j + 1) * p[j - 1]) / k for j in range(1, min(k, len(p)) + 1)]
    return {k - j: c for j, c in enumerate(p) if c > 0.0}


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


def evaluate_params(k, n, p, mean, m, w0, w1, S_target, skirt_shifts,
                    j0, lo_x, hi_x, skirt_scale, cap_frac, build_cert=True):
    """Run Steps 1-4 for a single parameter tuple and return (ok, metrics)."""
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

    # Subtract skirt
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
    min_outer_post_skirt = min((v for x, v in q.items() if x < lo_x or x > hi_x), default=0.0)

    neg_d2_pre = [2.0 * vals_pre[i] - vals_pre[i - 1] - vals_pre[i + 1] for i in range(1, len(vals_pre) - 1)]
    min_neg_d2_pre = min(neg_d2_pre) if neg_d2_pre else 0.0

    # Step 2: outer-tail peeling
    peel_triples = []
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
            cnt = a_hi - a_lo + 1
            share = (2.0 * wx) / cnt
            for a in range(a_lo, a_hi + 1):
                q[a] = q.get(a, 0.0) - share
                peel_triples.append((x, a, rem - a, wx / cnt))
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
    peel_loss_max = max(vals_pre[i] - vals[i] for i in range(len(vals)))
    neg_d2_post = [2.0 * vals[i] - vals[i - 1] - vals[i + 1] for i in range(1, len(vals) - 1)]
    min_neg_d2_post = min(neg_d2_post) if neg_d2_post else 0.0
    min_neg_d2_idx = (1 + neg_d2_post.index(min_neg_d2_post)) if neg_d2_post else -1
    min_neg_d2_offset = (lo_x + min_neg_d2_idx - m) if min_neg_d2_idx >= 0 else 0

    tot_q = sum(vals)
    mean_q = sum((lo_x + i) * vals[i] for i in range(len(vals))) / tot_q if tot_q > 0 else 0.0
    surplus_q_minus_k = 3.0 * mean_q - k
    S0 = max(k, int(math.floor(3.0 * mean_q)))
    surplus_q_minus_S0 = 3.0 * mean_q - S0
    N_width = hi_x - lo_x
    S_loc = S0 - 3 * lo_x
    margin_4_half = (3 * N_width) // 2 - S_loc
    margin_4_lower = S_loc - N_width
    margin_4_upper = 2 * N_width - S_loc

    metrics = {
        "k": k,
        "n": n,
        "k_mod_3": k % 3,
        "j0": j0,
        "lo_x": lo_x,
        "hi_x": hi_x,
        "N_width": N_width,
        "skirt_scale": skirt_scale,
        "cap_frac": cap_frac,
        "h0": h0,
        "skirt_mass": skirt_mass,
        "outer_tail_mass": outer_tail_mass,
        "outer_tail_over_core": outer_tail_mass / tot_q if tot_q > 0 else float("inf"),
        "core_mass": tot_q,
        "min_outer_post_skirt": min_outer_post_skirt,
        "min_q_pre_peel": min_q_pre_peel,
        "min_q_post_peel": min_q_post_peel,
        "peel_loss_max": peel_loss_max,
        "min_neg_d2_pre": min_neg_d2_pre,
        "min_neg_d2_post": min_neg_d2_post,
        "min_neg_d2_offset": min_neg_d2_offset,
        "surplus_p_minus_k": 3.0 * mean - k,
        "surplus_q_minus_k": surplus_q_minus_k,
        "surplus_q_minus_S0": surplus_q_minus_S0,
        "S0": S0,
        "S_loc": S_loc,
        "margin_4_half": margin_4_half,
        "margin_4_lower": margin_4_lower,
        "margin_4_upper": margin_4_upper,
        "S_loc_over_N": S_loc / N_width if N_width > 0 else 0.0,
        "outer_ok": outer_ok,
        "step1_2_ok": outer_ok and min_q_post_peel > 0 and min_neg_d2_post >= 0 and surplus_q_minus_k >= -1e-12,
    }

    if not metrics["step1_2_ok"]:
        return False, metrics

    # Step 3: right-endpoint surplus trim
    vals_trim = list(vals)
    trim_triples = []
    surplus_num = 3.0 * sum((lo_x + i) * vals_trim[i] for i in range(len(vals_trim))) - S0 * sum(vals_trim)
    cur_hi_idx = len(vals_trim) - 1
    ok_trim = True
    trim_mass = 0.0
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
            trim_mass += need
            surplus_num = 0.0
        else:
            take = vals_trim[cur_hi_idx]
            vals_trim[cur_hi_idx] = 0.0
            trim_triples.append((cur_x, take / 3.0))
            trim_mass += take
            surplus_num -= take * denom
            cur_hi_idx -= 1

    metrics["trim_ok"] = ok_trim
    metrics["trim_mass"] = trim_mass
    metrics["trim_frac_of_core"] = trim_mass / tot_q if tot_q > 0 else 0.0
    metrics["trim_bins_touched"] = len(trim_triples)
    metrics["N_trim"] = cur_hi_idx
    metrics["margin_4_half_trim"] = (3 * cur_hi_idx) // 2 - S_loc
    neg_d2_trim = [2.0 * vals_trim[i] - vals_trim[i - 1] - vals_trim[i + 1] for i in range(1, cur_hi_idx)]
    metrics["min_neg_d2_trim"] = min(neg_d2_trim) if neg_d2_trim else 0.0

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
    metrics["step4_ok"] = (l1_err < 1e-11)
    return l1_err < 1e-11, metrics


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


def build_zero_lp_certificate(k, n, p, build_cert=True):
    mean, sig, m, w0, w1, S_target, skirt_shifts = get_setup(k, p)
    param_grid = []
    for alpha in [0.75, 0.85, 0.95, 1.05, 1.15, 1.25, 0.65]:
        j0 = max(2, int(round(alpha * sig)))
        boxes = [(m - j0, m + (1 if w1 > 0 else 0) + j0)]
        if w1 > 0.7:
            boxes.append((m + 1 - j0, m + 1 + j0))
        for lo_x, hi_x in boxes:
            for skirt_scale in [0.995, 0.95]:
                for cap_frac in [0.96, 0.90, 0.82, 0.72, 0.60, 0.45]:
                    param_grid.append((alpha, j0, lo_x, hi_x, skirt_scale, cap_frac))

    for alpha, j0, lo_x, hi_x, skirt_scale, cap_frac in param_grid:
        ok, metrics = evaluate_params(
            k, n, p, mean, m, w0, w1, S_target, skirt_shifts,
            j0, lo_x, hi_x, skirt_scale, cap_frac, build_cert=build_cert
        )
        if ok:
            metrics["alpha"] = alpha
            return True, metrics
    return False, None


def fit_loglog_exponent(ks, ys):
    """Simple OLS fit of log(y) = a + b * log(k)."""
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
    return {"exponent": b, "prefactor": math.exp(a), "n_pts": n}


def main():
    t0 = time.time()

    # 0. Cross-verify float_probs vs exact_probs at 3 anchor points
    dp_check = []
    for k in [451, 550, 700]:
        n = frontier_n_l3(k)
        pe = exact_probs(k, n)
        pf = float_probs(k, n)
        l1 = sum(abs(pe.get(x, 0.0) - pf.get(x, 0.0)) for x in set(pe) | set(pf))
        dp_check.append({"k": k, "n": n, "l1_exact_vs_float": l1})

    # 1. Extended consecutive range k in [451, 700] (250 consecutive integers, full certificate verification)
    ext_passed = 0
    ext_failed = []
    ext_by_mod3 = {0: 0, 1: 0, 2: 0}
    ext_max_l1 = 0.0
    ext_records = []
    for k in range(451, 701):
        n = frontier_n_l3(k)
        p = float_probs(k, n)
        ok, m = build_zero_lp_certificate(k, n, p, build_cert=True)
        if ok:
            ext_passed += 1
            ext_by_mod3[k % 3] += 1
            if m["l1_err"] > ext_max_l1:
                ext_max_l1 = m["l1_err"]
            ext_records.append(m)
        else:
            ext_failed.append(k)

    # 2. Sampled high-k range up to k = 2000 (all 3 residues mod 3) with full certificate verification
    high_ks = []
    for base in [800, 900, 1000, 1200, 1400, 1600, 1800, 2000]:
        high_ks.extend([base, base + 1, base + 2])
    high_passed = 0
    high_failed = []
    high_max_l1 = 0.0
    high_records = []
    for k in high_ks:
        n = frontier_n_l3(k)
        p = float_probs(k, n)
        ok, m = build_zero_lp_certificate(k, n, p, build_cert=True)
        if ok:
            high_passed += 1
            if m["l1_err"] > high_max_l1:
                high_max_l1 = m["l1_err"]
            high_records.append(m)
        else:
            high_failed.append(k)

    # 3. Fixed-parameter asymptotic scan across k in {270, 300, 400, 500, 700, 1000, 1400, 2000} (and +1, +2)
    # Using canonical fixed (alpha, skirt_scale, cap_frac) = (0.75, 0.995, 0.96) and (0.95, 0.995, 0.96)
    scan_ks = [270, 300, 400, 500, 700, 1000, 1400, 2000]
    fixed_scans = {}
    for alpha, skirt_scale, cap_frac in [(0.75, 0.995, 0.96), (0.95, 0.995, 0.96), (1.05, 0.995, 0.96)]:
        key = f"a{alpha}_s{skirt_scale}_c{cap_frac}"
        rows = []
        for k in scan_ks:
            n = frontier_n_l3(k)
            p = float_probs(k, n)
            mean, sig, m_val, w0, w1, S_target, skirt_shifts = get_setup(k, p)
            j0 = max(2, int(round(alpha * sig)))
            lo_x = m_val - j0
            hi_x = m_val + (1 if w1 > 0 else 0) + j0
            ok, metrics = evaluate_params(
                k, n, p, mean, m_val, w0, w1, S_target, skirt_shifts,
                j0, lo_x, hi_x, skirt_scale, cap_frac, build_cert=False
            )
            metrics["ok_fixed"] = ok
            rows.append(metrics)
        fixed_scans[key] = rows

    # Compute log-log scaling exponents on the primary fixed scan (a0.75_s0.995_c0.96)
    ref_rows = fixed_scans["a0.75_s0.995_c0.96"]
    rks = [r["k"] for r in ref_rows]
    scaling_fits = {
        "skirt_mass": fit_loglog_exponent(rks, [r["skirt_mass"] for r in ref_rows]),
        "core_mass": fit_loglog_exponent(rks, [r["core_mass"] for r in ref_rows]),
        "outer_tail_mass": fit_loglog_exponent(rks, [r["outer_tail_mass"] for r in ref_rows]),
        "min_q_pre_peel": fit_loglog_exponent(rks, [r["min_q_pre_peel"] for r in ref_rows]),
        "min_q_post_peel": fit_loglog_exponent(rks, [r["min_q_post_peel"] for r in ref_rows]),
        "peel_loss_max": fit_loglog_exponent(rks, [r["peel_loss_max"] for r in ref_rows]),
        "min_neg_d2_pre": fit_loglog_exponent(rks, [r["min_neg_d2_pre"] for r in ref_rows]),
        "min_neg_d2_post": fit_loglog_exponent(rks, [r["min_neg_d2_post"] for r in ref_rows]),
        "N_width": fit_loglog_exponent(rks, [r["N_width"] for r in ref_rows]),
    }

    # Summarize margin statistics on extended range [451, 700]
    def stats(records, field):
        vals = [r[field] for r in records if field in r]
        return {"min": min(vals), "max": max(vals)} if vals else None

    out = {
        "dp_cross_check": dp_check,
        "extended_range": {
            "k_range": [451, 700],
            "total_tested": 250,
            "passed": ext_passed,
            "passed_by_k_mod_3": ext_by_mod3,
            "failed_ks": ext_failed,
            "max_marginal_l1_err": ext_max_l1,
            "all_passed": (ext_passed == 250 and ext_max_l1 < 1e-11),
            "alpha_counts": {str(a): sum(1 for r in ext_records if r["alpha"] == a)
                             for a in sorted(set(r["alpha"] for r in ext_records))},
            "margin_stats": {
                "min_q_post_peel": stats(ext_records, "min_q_post_peel"),
                "min_neg_d2_pre": stats(ext_records, "min_neg_d2_pre"),
                "min_neg_d2_post": stats(ext_records, "min_neg_d2_post"),
                "surplus_q_minus_k": stats(ext_records, "surplus_q_minus_k"),
                "surplus_p_minus_k": stats(ext_records, "surplus_p_minus_k"),
                "trim_frac_of_core": stats(ext_records, "trim_frac_of_core"),
                "margin_4_half": stats(ext_records, "margin_4_half"),
                "margin_4_lower": stats(ext_records, "margin_4_lower"),
                "margin_4_upper": stats(ext_records, "margin_4_upper"),
                "margin_4_half_trim": stats(ext_records, "margin_4_half_trim"),
            },
        },
        "high_k_sample": {
            "ks": high_ks,
            "total_tested": len(high_ks),
            "passed": high_passed,
            "failed_ks": high_failed,
            "max_marginal_l1_err": high_max_l1,
            "all_passed": (high_passed == len(high_ks) and high_max_l1 < 1e-11),
            "records": [
                {
                    "k": r["k"], "n": r["n"], "k_mod_3": r["k_mod_3"],
                    "alpha": r["alpha"], "cap_frac": r["cap_frac"],
                    "N_width": r["N_width"], "S_loc": r["S_loc"],
                    "min_q_post_peel": r["min_q_post_peel"],
                    "min_neg_d2_post": r["min_neg_d2_post"],
                    "surplus_q_minus_k": r["surplus_q_minus_k"],
                    "trim_frac_of_core": r["trim_frac_of_core"],
                    "margin_4_half": r["margin_4_half"],
                    "l1_err": r["l1_err"],
                    "num_triples": r["num_triples"],
                }
                for r in high_records
            ],
        },
        "fixed_scans": fixed_scans,
        "scaling_fits_a0.75_s0.995_c0.96": scaling_fits,
        "seconds": round(time.time() - t0, 3),
    }

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "verify_v3_round09_k3_asymptotics_results.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    print(json.dumps({
        "dp_cross_check": dp_check,
        "extended_range": {k: v for k, v in out["extended_range"].items() if k != "margin_stats"},
        "extended_margin_stats": out["extended_range"]["margin_stats"],
        "high_k_summary": {
            "total_tested": high_passed + len(high_failed),
            "passed": high_passed,
            "failed_ks": high_failed,
            "max_marginal_l1_err": high_max_l1,
        },
        "scaling_fits_a0.75_s0.995_c0.96": scaling_fits,
        "seconds": out["seconds"],
    }, indent=2))


if __name__ == "__main__":
    main()
