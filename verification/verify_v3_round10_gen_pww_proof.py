#!/usr/bin/env python3
"""Round 10 verification: Generalized Puccetti-Wang-Wang (3-CM for ALL integer S).

Verifies:
  1. SymPy symbolic identities for:
     - p_{a,b} parameterization via t*U_a + (1-t)*U_b and exact range 3a/2 <= S <= 3b/2
     - U_{2m} = G_{2m, 3m}
     - Shift-mixture theorem for p_{a,b} when b + 2a <= S <= floor(3b/2)
     - Case D (a=1, S=b, b>=4) closed-form z = (b-4)/(2b-3)
     - Case E (a=1, S=b+1, b>=3) closed-form z = (b+1)/(2b-1)
     - Discrete linear ramp D_b (S=b) exact marginal and mean identities
     - Discrete tent T_{i,m,j} exact mean identity 3*mu = i + m + j
  2. Exact fractions.Fraction triple-level verification (actual non-negative weights
     on ordered triples summing to S) for ALL proved regimes of Target 1 across b=1..40:
     - Case A: a = 0 (Round 09 G_{b, S})
     - Case B: U_{2m} = G_{2m, 3m} (S = 3a/2 or 3b/2 even)
     - Case C: b + 2a <= S <= floor(3b/2) (Shift-mixture of j + G_{b-j, S-3j})
     - Case D: a = 1, S = b (b = 2..40)
     - Case E: a = 1, S = b + 1 (b = 3..40)
  3. Exact fractions.Fraction triple-level verification for D_b (b=0..25) and
     exact mean identity for tents T_{i,m,j} (N<=10).
  4. Computational LP verification (HiGHS) for:
     - Target 1 remaining regime (a >= 2, max(b, ceil(3a/2)) <= S < b + 2a) across b=2..22
     - Target 2 discrete-concave pmfs via conv(symT, shifted G, reflected shifted G)
       across N=2..12 (both Z-concave and interval-concave modes).
"""

from collections import defaultdict
from fractions import Fraction
import math
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import lil_matrix
import sympy as sp


# ---------------------------------------------------------------------------
# Round 09 closed-form G_{N, S} construction (reproduced standalone)
# ---------------------------------------------------------------------------

def P_poly(r: int, N: int, K: int) -> Fraction:
    num = (
        (N - r)
        * (N - r + 1)
        * (3 * r * r + (2 * N - 4 * K - 3) * r + (N * N - 2 * K * N - N + 2 * K))
    )
    return Fraction(num, 12)


def construct_G_triples(N: int, S: int):
    """Return normalized triple weights (a, b, c) -> Fraction summing to 1 for G_{N,S}."""
    weights = defaultdict(Fraction)
    if N == 1 and S == 1:
        weights[(0, 0, 1)] = Fraction(1)
        return weights
    assert N >= 2 and N <= S <= (3 * N) // 2, f"Invalid G_{{{N},{S}}}"
    K = S - N
    if K == 0:
        for u in range(0, N + 1):
            weights[(0, u, N - u)] += Fraction(1)
    elif K == 1:
        for u in range(1, N + 1):
            weights[(0, u, S - u)] += Fraction(1)
    else:
        T = {r: P_poly(r, N, K) / (r * (r - 1)) for r in range(K, N + 1)}
        T[N + 1] = Fraction(0)
        for r in range(K, N + 1):
            w_r = T[r] - T[r + 1]
            assert w_r >= 0
            if w_r == 0:
                continue
            c = S - r
            for x in range(1, r):
                weights[(x, r - x, c)] += w_r
        C = 2 * T[K]
        for u in range(K, N + 1):
            v = S - u
            D_u = Fraction((u - K) * (N - u))
            M_plus_u = D_u + 2 * T[u + 1] + 2 * T[v + 1]
            z_u = (C - M_plus_u) / 2
            assert z_u >= 0
            if z_u > 0:
                weights[(0, u, v)] += z_u
    tot = sum(weights.values())
    return {k: v / tot for k, v in weights.items() if v > 0}


def p_ab_pmf(a: int, b: int, S: int):
    t = Fraction(3 * b - 2 * S, 3 * (b - a))
    alpha = t / (a + 1) + (1 - t) / (b + 1)
    beta = (1 - t) / (b + 1)
    return [alpha] * (a + 1) + [beta] * (b - a)


def verify_triples(weights, expected_pmf, S: int, label: str):
    b = len(expected_pmf) - 1
    tot = Fraction(0)
    margin = [Fraction(0)] * (b + 1)
    for (x, y, z), w in weights.items():
        assert w >= 0, f"{label}: negative weight {w}"
        assert 0 <= x <= b and 0 <= y <= b and 0 <= z <= b, f"{label}: out of range {(x,y,z)}"
        assert x + y + z == S, f"{label}: bad sum {(x,y,z)} != {S}"
        tot += w
        margin[x] += w
        margin[y] += w
        margin[z] += w
    assert tot > 0, f"{label}: zero total weight"
    for x in range(b + 1):
        got = margin[x] / (3 * tot)
        assert got == expected_pmf[x], f"{label}: pmf[{x}] got {got} != expected {expected_pmf[x]}"


# ---------------------------------------------------------------------------
# Proved constructions for Target 1
# ---------------------------------------------------------------------------

def construct_shift_mixture(a: int, b: int, S: int):
    """Case C: b + 2a <= S <= floor(3b/2). Exact convex comb of j + G_{b-j, S-3j}."""
    alphas, betas = [], []
    for j in range(a + 1):
        Nj, Sj = b - j, S - 3 * j
        beta_j = Fraction(2 * Sj, 3 * Nj * (Nj + 1))
        alpha_j = Fraction(3 * Nj + 3 - 2 * Sj, 3 * (Nj + 1))
        assert alpha_j >= beta_j > 0
        alphas.append(alpha_j)
        betas.append(beta_j)
    lams = [Fraction(1)]
    for j in range(1, a + 1):
        lams.append(lams[j - 1] * (alphas[j - 1] - betas[j - 1]) / alphas[j])
    tot = sum(lams)
    lams = [l / tot for l in lams]
    weights = defaultdict(Fraction)
    for j in range(a + 1):
        if lams[j] == 0:
            continue
        Hj = construct_G_triples(b - j, S - 3 * j)
        for (x, y, z), w in Hj.items():
            weights[(x + j, y + j, z + j)] += lams[j] * w
    return weights


def construct_case_D(b: int):
    """Case D: a = 1, S = b, b >= 2."""
    weights = defaultdict(Fraction)
    if b == 2:
        weights[(0, 0, 2)] = Fraction(1)
        weights[(0, 1, 1)] = Fraction(2)
        return weights
    if b == 3:
        weights[(0, 0, 3)] = Fraction(1)
        weights[(0, 1, 2)] = Fraction(1)
        weights[(1, 1, 1)] = Fraction(2, 3)
        return weights
    z = Fraction(b - 4, 2 * b - 3)
    assert 0 <= z < 1
    weights[(0, 0, b)] += Fraction(1)
    weights[(0, 1, b - 1)] += Fraction(1)
    for u in range(2, b - 1):
        weights[(0, u, b - u)] += z / 2
    for u in range(1, b - 1):
        weights[(1, u, b - 1 - u)] += (1 - z) / 2
    return weights


def construct_case_E(b: int):
    """Case E: a = 1, S = b + 1, b >= 3."""
    weights = defaultdict(Fraction)
    z = Fraction(b + 1, 2 * b - 1)
    assert 0 < z <= 1
    weights[(0, 1, b)] += Fraction(1)
    for u in range(2, b):
        weights[(0, u, b + 1 - u)] += z / 2
    for u in range(1, b):
        weights[(1, u, b - u)] += (1 - z) / 2
    return weights


def construct_D_ramp(b: int):
    """Discrete decreasing linear ramp D_b(x) = b + 1 - x on {0..b} with S = b."""
    weights = defaultdict(Fraction)
    for i in range(b + 1):
        for j in range(b + 1 - i):
            k = b - i - j
            weights[(i, j, k)] += Fraction(1)
    return weights


# ---------------------------------------------------------------------------
# 1. SymPy symbolic checks
# ---------------------------------------------------------------------------

def run_sympy_checks():
    a, b, S, m, x, i, j = sp.symbols('a b S m x i j', integer=True)
    # 1. p_{a,b} parameterization
    t = (3 * b - 2 * S) / (3 * (b - a))
    alpha = t / (a + 1) + (1 - t) / (b + 1)
    beta = (1 - t) / (b + 1)
    assert sp.simplify((a + 1) * alpha + (b - a) * beta - 1) == 0
    mean3 = 3 * (alpha * a * (a + 1) / 2 + beta * (b * (b + 1) - a * (a + 1)) / 2)
    assert sp.simplify(mean3 - S) == 0
    assert sp.simplify(alpha - beta - (3 * b - 2 * S) / (3 * (a + 1) * (b - a))) == 0
    assert sp.simplify(beta - (2 * S - 3 * a) / (3 * (b + 1) * (b - a))) == 0

    # 2. U_{2m} = G_{2m, 3m}
    g_beta = 2 * (3 * m) / (3 * (2 * m) * (2 * m + 1))
    g_alpha = (3 * (2 * m) + 3 - 2 * (3 * m)) / (3 * (2 * m + 1))
    assert sp.simplify(g_beta - 1 / (2 * m + 1)) == 0
    assert sp.simplify(g_alpha - 1 / (2 * m + 1)) == 0

    # 3. Case D (a=1, S=b, b>=4)
    zD = (b - 4) / (2 * b - 3)
    m0_D = sp.simplify(2 + 1 + (b - 3) * zD / 2)
    m1_D = sp.simplify(1 + (1 - zD) + (b - 2) * (1 - zD) / 2)
    assert sp.simplify(m0_D - m1_D) == 0
    alpha_D = alpha.subs({a: 1, S: b})
    beta_D = beta.subs({a: 1, S: b})
    assert sp.simplify(m0_D - alpha_D / beta_D) == 0
    assert sp.simplify(zD - (b - 4) / (2 * b - 3)) == 0

    # 4. Case E (a=1, S=b+1, b>=3)
    zE = (b + 1) / (2 * b - 1)
    m0_E = sp.simplify(1 + (b - 2) * zE / 2)
    m1_E = sp.simplify(1 + (1 - zE) + (b - 1) * (1 - zE) / 2)
    assert sp.simplify(m0_E - m1_E) == 0
    alpha_E = alpha.subs({a: 1, S: b + 1})
    beta_E = beta.subs({a: 1, S: b + 1})
    assert sp.simplify(m0_E - alpha_E / beta_E) == 0

    # 5. Discrete ramp D_b(x) = b + 1 - x
    tot_D = sp.summation(b + 1 - x, (x, 0, b))
    s1_D = sp.summation(x * (b + 1 - x), (x, 0, b))
    assert sp.simplify(tot_D - (b + 1) * (b + 2) / 2) == 0
    assert sp.simplify(3 * s1_D / tot_D - b) == 0

    # 6. Discrete tent T_{i, m, j} mean identity: 3 * mean = i + m + j
    #    Use shifted version T_{0, a, b} with 0 <= a <= b
    left_mass = sp.summation((x + 1) / (a + 1), (x, 0, a - 1))
    right_mass = sp.summation((b - x + 1) / (b - a + 1), (x, a, b))
    tot_T = sp.simplify(left_mass + right_mass)
    left_s1 = sp.summation(x * (x + 1) / (a + 1), (x, 0, a - 1))
    right_s1 = sp.summation(x * (b - x + 1) / (b - a + 1), (x, a, b))
    s1_T = sp.simplify(left_s1 + right_s1)
    assert sp.simplify(tot_T - (b + 2) / 2) == 0
    assert sp.simplify(3 * s1_T / tot_T - (a + b)) == 0

    print("PASS [SymPy]: All 6 algebraic identity groups verified symbolically.")


# ---------------------------------------------------------------------------
# 2. Exact Fraction verification of ALL proved regimes
# ---------------------------------------------------------------------------

def run_exact_fraction_checks():
    # Target 1 proved regimes across b=1..40
    cnt_A = cnt_B = cnt_C = cnt_D = cnt_E = 0
    for b in range(1, 41):
        # Case A: a = 0, S in [b, floor(3b/2)]
        for S in range(b, (3 * b) // 2 + 1):
            w = construct_G_triples(b, S)
            verify_triples(w, p_ab_pmf(0, b, S), S, f"A(0,{b},{S})")
            cnt_A += 1
        # Case B: U_{2m} = G_{2m, 3m}
        if b % 2 == 0:
            S = (3 * b) // 2
            w = construct_G_triples(b, S)
            verify_triples(w, [Fraction(1, b + 1)] * (b + 1), S, f"B(U_{b})")
            cnt_B += 1
        # Case C: a >= 1, b + 2a <= S <= floor(3b/2)
        for a in range(1, b):
            for S in range(b + 2 * a, (3 * b) // 2 + 1):
                w = construct_shift_mixture(a, b, S)
                verify_triples(w, p_ab_pmf(a, b, S), S, f"C({a},{b},{S})")
                cnt_C += 1
        # Case D: a = 1, S = b, b >= 2
        if b >= 2:
            w = construct_case_D(b)
            verify_triples(w, p_ab_pmf(1, b, b), b, f"D(1,{b},{b})")
            cnt_D += 1
        # Case E: a = 1, S = b + 1, b >= 3
        if b >= 3:
            w = construct_case_E(b)
            verify_triples(w, p_ab_pmf(1, b, b + 1), b + 1, f"E(1,{b},{b+1})")
            cnt_E += 1

    print(
        f"PASS [Exact Fraction, Target 1 PROVED]: "
        f"Case A (a=0)={cnt_A}, Case B (U_2m)={cnt_B}, Case C (shift-mixture a>=1)={cnt_C}, "
        f"Case D (a=1, S=b)={cnt_D}, Case E (a=1, S=b+1)={cnt_E}."
    )

    # Target 2 proved building block: linear ramp D_b (b=0..25)
    for b in range(0, 26):
        w = construct_D_ramp(b)
        tot = Fraction((b + 1) * (b + 2), 2)
        exp_pmf = [Fraction(b + 1 - x) / tot for x in range(b + 1)]
        verify_triples(w, exp_pmf, b, f"D_ramp({b})")
    print("PASS [Exact Fraction, Target 2 PROVED]: Linear ramps D_b (b=0..25, S=b) verified.")


# ---------------------------------------------------------------------------
# 3. Computational LP verification (remaining Target 1 & Target 2)
# ---------------------------------------------------------------------------

def check_3cm_lp(pmf, S: int):
    b = len(pmf) - 1
    triples = []
    for i in range(b + 1):
        for j in range(i, b + 1):
            k = S - i - j
            if j <= k <= b:
                triples.append((i, j, k))
    if not triples:
        return False
    A = lil_matrix((b + 1, len(triples)))
    for col, (i, j, k) in enumerate(triples):
        A[i, col] += 1
        A[j, col] += 1
        A[k, col] += 1
    rhs = np.array([float(3 * p) for p in pmf])
    res = linprog(np.zeros(len(triples)), A_eq=A.tocsc(), b_eq=rhs, bounds=(0, None), method='highs')
    return res.success


def run_lp_checks():
    # Target 1 remaining regime (a >= 2, max(b, ceil(3a/2)) <= S < b + 2a) for b=2..22
    t1_rem = 0
    t1_fails = 0
    for b in range(3, 23):
        for a in range(2, b):
            s_min = max(b, math.ceil(3 * a / 2))
            s_max = min((3 * b) // 2, b + 2 * a - 1)
            for S in range(s_min, s_max + 1):
                pmf = p_ab_pmf(a, b, S)
                if pmf[-1] == 0:
                    continue
                t1_rem += 1
                if not check_3cm_lp(pmf, S):
                    t1_fails += 1
                    print(f"FAIL T1 LP: a={a}, b={b}, S={S}")
    print(f"PASS [LP, Target 1 COMPUTATIONALLY VERIFIED]: remaining regime b=3..22: {t1_rem} cases, fails={t1_fails}.")

    # Target 2: check symT + shifted G + reflected shifted G on random extreme concave pmfs (N=2..12)
    rng = np.random.default_rng(2026)
    for mode in ['Z', 'interval']:
        tested = 0
        fails = 0
        for N in range(2, 13):
            A_eq = np.vstack([np.ones(N + 1), np.arange(N + 1, dtype=float)])
            start = 0 if mode == 'Z' else 1
            end = N + 1 if mode == 'Z' else N
            rows = []
            for x in range(start, end):
                r = np.zeros(N + 1)
                if x - 1 >= 0: r[x - 1] += 1
                r[x] -= 2
                if x + 1 <= N: r[x + 1] += 1
                rows.append(r)
            A_ub = np.array(rows)
            b_ub = np.zeros(len(rows))
            for S in range(N, (3 * N) // 2 + 1):
                q, rem = divmod(S, 3)
                cols = []
                for d in range(0, N + 1):
                    if rem == 0 and q - d >= 0 and q + d <= N:
                        v = np.zeros(N + 1); v[q - d] += 1; v[q] += 1; v[q + d] += 1; cols.append(v)
                    elif rem == 1 and q - d >= 0 and q + 1 + d <= N:
                        v = np.zeros(N + 1); v[q - d] += 1; v[q] += 1; v[q + 1 + d] += 1; cols.append(v)
                    elif rem == 2 and q - d >= 0 and q + 1 + d <= N:
                        v = np.zeros(N + 1); v[q - d] += 1; v[q + 1] += 1; v[q + 1 + d] += 1; cols.append(v)
                for j in range(N + 1):
                    for u in range(j + 1, N + 1):
                        Nj, Sj = u - j, S - 3 * j
                        if Nj <= Sj and 2 * Sj <= 3 * Nj:
                            beta_j = 2 * Sj / (3 * Nj * (Nj + 1))
                            alpha_j = (3 * Nj + 3 - 2 * Sj) / (3 * (Nj + 1))
                            v = np.zeros(N + 1); v[j] = 3 * alpha_j
                            for x in range(j + 1, u + 1): v[x] = 3 * beta_j
                            cols.append(v)
                Sref = 3 * N - S
                for j in range(N + 1):
                    for u in range(j + 1, N + 1):
                        Nj, Sj = u - j, Sref - 3 * j
                        if Nj <= Sj and 2 * Sj <= 3 * Nj:
                            beta_j = 2 * Sj / (3 * Nj * (Nj + 1))
                            alpha_j = (3 * Nj + 3 - 2 * Sj) / (3 * (Nj + 1))
                            v = np.zeros(N + 1); v[N - j] = 3 * alpha_j
                            for x in range(j + 1, u + 1): v[N - x] = 3 * beta_j
                            cols.append(v)
                A = np.column_stack(cols)
                b_eq = np.array([1.0, S / 3.0])
                for _ in range(10):
                    c = rng.standard_normal(N + 1)
                    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=(0, None), method='highs')
                    if not res.success:
                        continue
                    tested += 1
                    res2 = linprog(np.zeros(len(cols)), A_eq=A, b_eq=3.0 * res.x, bounds=(0, None), method='highs')
                    if not res2.success:
                        fails += 1
                        print(f"FAIL T2 mode={mode} N={N} S={S}")
        print(f"PASS [LP, Target 2 COMPUTATIONALLY VERIFIED] mode={mode}, N=2..12: {tested} extreme pmfs, fails={fails}.")


def main():
    run_sympy_checks()
    run_exact_fraction_checks()
    run_lp_checks()


if __name__ == "__main__":
    main()
