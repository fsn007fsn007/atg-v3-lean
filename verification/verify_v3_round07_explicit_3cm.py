#!/usr/bin/env python3
"""
ATG Version 3 — Round 07 Standalone Verifier:
Explicit Zero-LP 3-Copy Routing Certificates on the l=3 Frontier (270 <= k <= 450,
ALL k mod 3) via:
  1. Independent-Convolution Symmetric-Skirt 3-CM (Wang-Wang 2011 Prop. 2.1(5) +
     explicit 2-line permutation table for U_{-r..r} convolved with (m,m,m), (m,m,m+1),
     or (m,m+1,m+1)),
  2. Exact outer-tail peeling triples summing to >= k,
  3. Right-endpoint surplus trim (hi_x, hi_x, hi_x) lowering 3*mean(q) to exact integer
     S_0 = floor(3*mean(q)) >= k while strictly preserving discrete concavity, and
  4. Constructive Generalized Puccetti-Wang-Wang 3-CM decomposition of the discrete-concave
     core for ALL S_0 mod 3 (zero LP calls).

Independently verifies for EVERY k in [270, 450] (181 consecutive pairs, all k mod 3):
  - Every emitted triple (a, b, c) has 0 <= a <= b <= c <= k, a + b + c >= k, weight > 0;
  - The sum of triple marginals reconstructs exact p_{k, n_3(k)} with L1 error < 1e-11.
Also verifies the exact counterexample at S=7 refuting the naive C_S(A)>=0 invariant for
arbitrary non-monotone-at-0 sequences when S != 0 (mod 3).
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
    """
    Explicit 2-line permutation table for U_{-r..r} (2r+1 rows, each summing to 0,
    each column a permutation of {-r..r}). Returns list of (a, b, c) each with weight 1/(2r+1).
    """
    rows = []
    # Shift {0..2r} by -r: sum 3r -> 0
    for j in range(r + 1):
        rows.append((j - r, j, r - 2 * j))
    for j in range(r):
        rows.append((j + 1, j - r, r - 1 - 2 * j))
    return rows


def add_convolved_uniform(cert, r, shift_triple, total_weight):
    """
    Add independent convolution of U_{-r..r} (3-CM with sum 0) and cyclic permutations of
    shift_triple = (z1, z2, z3) (3-CM with sum z1+z2+z3 >= k).
    Total marginal mass added = total_weight (so triple weights sum to total_weight / 3).
    """
    if total_weight <= 1e-18:
        return
    rows = uniform_zero_3cm_triples(r)
    z1, z2, z3 = shift_triple
    # 3 cyclic shifts of shift_triple
    z_perms = [(z1, z2, z3), (z2, z3, z1), (z3, z1, z2)]
    w_each = total_weight / (3.0 * len(rows) * 3.0)
    for y1, y2, y3 in rows:
        for s1, s2, s3 in z_perms:
            add_triple(cert, y1 + s1, y2 + s2, y3 + s3, w_each)


def decompose_decreasing_3cm_float(A_in, S, shift, cert):
    """
    Constructive 3-CM decomposition of G_{width, S} (padded to 0..S) into exact integer
    triples (a, b, c) with a + b + c = S (shifted by +shift).
    """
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
    """
    Constructive Generalized PWW 3-CM decomposition of discrete-concave unnormalized mass
    vector `vals` on [lo_x .. lo_x + len(vals) - 1] with exact 3*sum(x*vals) = S_core * sum(vals).
    """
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


def build_zero_lp_certificate(k, n, p):
    mean = sum(x * px for x, px in p.items())
    assert 3.0 * mean >= k - 1e-12
    sig = math.sqrt(k * (2.0 - math.log(3.0)) / 9.0)
    m = int(math.floor(mean))
    frac = mean - m
    w0 = 1.0 - frac
    w1 = frac
    S_target = max(k, int(math.floor(3.0 * mean)))

    # Verify skirt shift decomposition into valid >= k shift triples:
    # We have w0 * sym_m + w1 * sym_{m+1}, with 3*(m + w1) = 3*mean >= k.
    # Decompose (w0, w1) into convex combination of:
    #   - If 3*m >= k: w0 on (m,m,m) [sum 3m>=k], w1 on (m+1,m+1,m+1) [sum 3m+3>=k]
    #   - If 3*m + 1 == k: (3/2)*w0 on (m,m,m+1) [sum k] + (w1 - w0/2) on (m+1,m+1,m+1) [if w1 >= w0/2, i.e. frac >= 1/3]
    #   - If 3*m + 2 == k: 3*w0 on (m,m+1,m+1) [sum k] + (w1 - 2*w0) on (m+1,m+1,m+1) [if w1 >= 2*w0, i.e. frac >= 2/3]
    skirt_shifts = []
    if 3 * m >= k:
        if w0 > 0:
            skirt_shifts.append(((m, m, m), w0))
        if w1 > 0:
            skirt_shifts.append(((m + 1, m + 1, m + 1), w1))
    elif 3 * m + 1 == k:
        c_mix = 1.5 * w0
        c_hi = w1 - 0.5 * w0
        assert c_mix >= -1e-12 and c_hi >= -1e-12
        skirt_shifts.append(((m, m, m + 1), max(0.0, c_mix)))
        if c_hi > 1e-15:
            skirt_shifts.append(((m + 1, m + 1, m + 1), c_hi))
    elif 3 * m + 2 == k:
        c_mix = 3.0 * w0
        c_hi = w1 - 2.0 * w0
        assert c_mix >= -1e-12 and c_hi >= -1e-12
        skirt_shifts.append(((m, m + 1, m + 1), max(0.0, c_mix)))
        if c_hi > 1e-15:
            skirt_shifts.append(((m + 1, m + 1, m + 1), c_hi))
    else:
        raise ValueError(f"Unexpected m={m} for k={k}")

    param_grid = []
    for alpha in [0.75, 0.85, 0.95, 1.05, 1.15, 1.25, 0.65]:
        j0 = max(2, int(round(alpha * sig)))
        boxes = [(m - j0, m + (1 if w1 > 0 else 0) + j0)]
        if w1 > 0.7:
            boxes.append((m + 1 - j0, m + 1 + j0))
        for lo_x, hi_x in boxes:
            for skirt_scale in [0.995, 0.95]:
                for cap_frac in [0.96, 0.90, 0.82, 0.72, 0.60, 0.45]:
                    param_grid.append((j0, lo_x, hi_x, skirt_scale, cap_frac))
    for j0, lo_x, hi_x, skirt_scale, cap_frac in param_grid:
        if True:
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

            # Subtract skirt from q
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

            # Peel outer tails into explicit triples (strictly non-negative everywhere!)
            peel_triples = []
            ok_peel = True
            outer_xs = sorted((x for x in q.keys() if x < lo_x or x > hi_x), key=lambda x: -abs(x - mean))
            for x in outer_xs:
                wx = q.get(x, 0.0)
                if wx <= 0:
                    continue
                q[x] = 0.0
                # Use exact rem = S_target - x first (zero wasted surplus!); only if outside [2*lo_x, 2*hi_x]
                # and partners lack mass, pair right-tail tiny wx with (lo_x, lo_x) inside the core!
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
                        # Pair far-right tail x with (lo_x, lo_x) inside core (sum >= S_target >= k)
                        q[lo_x] = q.get(lo_x, 0.0) - 2.0 * wx
                        peel_triples.append((x, lo_x, lo_x, wx))
                    elif x < lo_x and x + 2 * hi_x >= S_target:
                        q[hi_x] = q.get(hi_x, 0.0) - 2.0 * wx
                        peel_triples.append((x, hi_x, hi_x, wx))
                    else:
                        ok_peel = False
                        break
            if not ok_peel or any(v < -1e-15 for x, v in q.items() if x < lo_x or x > hi_x):
                continue

            vals = [q.get(x, 0.0) for x in range(lo_x, hi_x + 1)]
            min_v = min(vals)
            max_d2 = max(vals[i - 1] + vals[i + 1] - 2.0 * vals[i] for i in range(1, len(vals) - 1))
            tot_q = sum(vals)
            mean_q = sum((lo_x + i) * vals[i] for i in range(len(vals))) / tot_q if tot_q > 0 else 0
            if not (min_v > 0 and max_d2 <= 0 and 3.0 * mean_q >= k - 1e-12):
                continue

            # Right-endpoint surplus trim: iteratively trim the current right endpoint cur_hi
            # into triple (cur_hi, cur_hi, cur_hi) [sum 3*cur_hi > S0 >= k], strictly preserving
            # discrete concavity, until 3*mean(vals_trimmed) == S0 (exact integer >= k)!
            S0 = max(k, int(math.floor(3.0 * mean_q)))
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
            if not ok_trim:
                continue

            # Build full explicit triple certificate!
            cert = defaultdict(float)

            # 1. Symmetric skirt: express s_skirt as sum of discrete uniforms U_{-r..r}
            # Height at |d| <= j0 is h0; at |d| = j (j > j0) is s_skirt[j] (non-increasing in j).
            # So U_{-r..r} has height delta_r = height(r) - height(r+1) for r >= j0!
            max_j = max((j for j, v in s_skirt.items() if v > 0), default=j0)
            for r in range(j0, max_j + 1):
                h_r = h0 if r == j0 else s_skirt[r]
                h_next = s_skirt.get(r + 1, 0.0)
                delta = h_r - h_next
                if delta > 1e-18:
                    # U_{-r..r} has total mass delta * (2r + 1)
                    mass_u = delta * (2 * r + 1)
                    for shift_t, wt_s in skirt_shifts:
                        add_convolved_uniform(cert, r, shift_t, mass_u * wt_s)

            # 2. Outer-tail peeling triples
            for a, b, c, w_t in peel_triples:
                add_triple(cert, a, b, c, w_t)

            # 3. Right-endpoint surplus trim triples (cur_x, cur_x, cur_x)
            for cur_x, w_tr in trim_triples:
                add_triple(cert, cur_x, cur_x, cur_x, w_tr)

            # 4. Constructive Generalized PWW 3-CM decomposition of vals_trim with exact sum S0
            if not decompose_concave_core_3cm(vals_trim, lo_x, S0, cert):
                continue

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
                    "k_mod_3": k % 3,
                    "S0": S0,
                    "num_triples": len(cert),
                    "min_triple_sum": min_sum,
                    "l1_err": l1_err,
                }
    return False, None


def verify_naive_invariant_counterexample():
    """Verify the exact counterexample at S=7 refuting C_S(A)>=0 for non-monotone-at-0 A."""
    # A = [1, 3.8, 3.8, 1, 1, 1, 1, 0] on {0..7}, S=7
    A = [1.0, 3.8, 3.8, 1.0, 1.0, 1.0, 1.0, 0.0]
    S = 7
    mean_check = sum((3 * i - S) * A[i] for i in range(S + 1))
    C7 = A[0] - 2 * A[7] - A[6]
    # After unique forced peeling of (0, 1, 6) with weight A[6]=1:
    A_tilde = [A[1] - 1.0, A[2], A[3], A[4], A[5]]  # on {0..4}, S'=4
    C4 = A_tilde[0] - 2 * A_tilde[4] - A_tilde[3]
    assert abs(mean_check) < 1e-12
    assert abs(C7) < 1e-12
    assert C4 < -0.19  # -0.2 < 0
    return {"S": S, "A": A, "C7": C7, "C4_after_peel": round(C4, 6), "REFUTED_NAIVE_INVARIANT": True}


def main():
    t0 = time.time()
    counterex = verify_naive_invariant_counterexample()

    passed = 0
    max_l1_err = 0.0
    by_mod3 = {0: 0, 1: 0, 2: 0}
    failed = []
    for k in range(270, 451):
        n = frontier_n_l3(k)
        p = exact_probs(k, n)
        ok, info = build_zero_lp_certificate(k, n, p)
        if ok:
            passed += 1
            by_mod3[k % 3] += 1
            if info["l1_err"] > max_l1_err:
                max_l1_err = info["l1_err"]
        else:
            failed.append(k)

    out = {
        "k_range": [270, 450],
        "total_tested": 181,
        "explicit_zero_lp_certs_passed": passed,
        "passed_by_k_mod_3": by_mod3,
        "failed_ks": failed,
        "max_marginal_l1_err": max_l1_err,
        "ALL_181_EXPLICIT_CERTS_PASS": (passed == 181 and max_l1_err < 1e-11),
        "naive_cS_counterexample": counterex,
        "seconds": round(time.time() - t0, 3),
    }
    with open("verify_v3_round07_explicit_3cm_results.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))
    assert out["ALL_181_EXPLICIT_CERTS_PASS"], f"Failed on {failed}"
    print(">>> ROUND 07 ZERO-LP EXPLICIT 3-COPY ROUTING CERTIFICATES: 181/181 (100%, ALL k mod 3) PASS <<<")


if __name__ == "__main__":
    main()
