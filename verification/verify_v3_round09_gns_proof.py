#!/usr/bin/env python3
"""Exact rational verification of the closed-form 3-CM construction for G_{N, S}.

Proves and checks in exact fractions.Fraction for all integers 2 <= N <= 80
and all integers N <= S <= floor(3N/2) that the two-level distribution G_{N, S}
on {0, 1, ..., N} with:
    g(1) = g(2) = ... = g(N) = beta = 2S / (3 N (N + 1)),
    g(0) = alpha = (3N + 3 - 2S) / (3 (N + 1)) >= beta,
    mean = S / 3
is 3-completely mixable (3-CM) on Z.
"""

from collections import defaultdict
from fractions import Fraction


def P_poly(r: int, N: int, K: int) -> Fraction:
    """Closed-form quartic for sum_{j=r}^{N} j * (j - K) * (N - j)."""
    num = (
        (N - r)
        * (N - r + 1)
        * (3 * r * r + (2 * N - 4 * K - 3) * r + (N * N - 2 * K * N - N + 2 * K))
    )
    return Fraction(num, 12)


def construct_triples(N: int, S: int):
    """Return a dict mapping ordered triples (a, b, c) -> Fraction weight >= 0.

    All triples satisfy 0 <= a, b, c <= N and a + b + c = S.
    The sum of coordinate marginals M(x) = sum_{(a,b,c)} w(a,b,c) * (# coords == x)
    is strictly positive and constant on {1, ..., N}.
    """
    assert N >= 2, f"N must be >= 2, got {N}"
    assert N <= S <= (3 * N) // 2, f"S={S} out of range [{N}, {(3*N)//2}]"

    K = S - N
    weights = defaultdict(Fraction)

    # Case K == 0 (S == N): zero-containing triples only.
    if K == 0:
        for u in range(0, N + 1):
            weights[(0, u, N - u)] += Fraction(1)
        return weights

    # Case K == 1 (S == N + 1): zero-containing triples only.
    if K == 1:
        for u in range(1, N + 1):
            weights[(0, u, S - u)] += Fraction(1)
        return weights

    # Case K >= 2 (N >= 4, 2 <= K <= floor(N/2)):
    #   D(r) = (r - K) * (N - r) for r = K..N
    #   T(r) = P(r) / (r * (r - 1)) for r = K..N, T(N + 1) = 0
    #   w_r  = T(r) - T(r + 1) = (D(r) + 2 T(r + 1)) / (r - 1) >= 0
    T = {}
    for r in range(K, N + 1):
        T[r] = P_poly(r, N, K) / (r * (r - 1))
    T[N + 1] = Fraction(0)

    # Positive triple families B(r) = sum_{a=1}^{r-1} (a, r - a, S - r)
    for r in range(K, N + 1):
        w_r = T[r] - T[r + 1]
        assert w_r >= 0, f"Negative weight w_{r}={w_r} for N={N}, S={S}"
        if w_r == 0:
            continue
        c = S - r
        for a in range(1, r):
            weights[(a, r - a, c)] += w_r

    C = 2 * T[K]
    assert C > 0, f"Non-positive C={C} for N={N}, S={S}"

    # Zero-containing top-up triples (0, u, S - u) for u in {K, ..., N}.
    # Exact marginal of positive part at u in [K, N]:
    #   M_+(u) = D(u) + 2 T(u + 1) + 2 T(S - u + 1)
    # Adding weight (C - M_+(u)) / 2 on ordered triple (0, u, S - u)
    # contributes (C - M_+(u))/2 to u and (C - M_+(S-u))/2 to u (from (0, S-u, u)),
    # giving exact total C - M_+(u) at every u in {K, ..., N}.
    for u in range(K, N + 1):
        v = S - u
        D_u = Fraction((u - K) * (N - u))
        M_plus_u = D_u + 2 * T[u + 1] + 2 * T[v + 1]
        z_u = (C - M_plus_u) / 2
        assert z_u >= 0, f"Negative zero-triple weight z_{u}={z_u} for N={N}, S={S}"
        if z_u > 0:
            weights[(0, u, v)] += z_u

    return weights


def verify_pair(N: int, S: int):
    K = S - N
    weights = construct_triples(N, S)

    total_w = Fraction(0)
    margin = [Fraction(0)] * (N + 1)
    for (a, b, c), w in weights.items():
        assert w >= 0
        assert 0 <= a <= N and 0 <= b <= N and 0 <= c <= N
        assert a + b + c == S
        total_w += w
        margin[a] += w
        margin[b] += w
        margin[c] += w

    assert total_w > 0
    C = margin[1]
    assert C > 0

    expected_beta = Fraction(2 * S, 3 * N * (N + 1))
    expected_alpha = Fraction(3 * N + 3 - 2 * S, 3 * (N + 1))
    assert expected_alpha >= expected_beta > 0

    # Check exact normalized pmf
    pmf = [m / (3 * total_w) for m in margin]
    assert sum(pmf) == Fraction(1)
    assert pmf[0] == expected_alpha
    for x in range(1, N + 1):
        assert pmf[x] == expected_beta, f"pmf[{x}] mismatch at N={N}, S={S}"

    mean = sum(x * pmf[x] for x in range(N + 1))
    assert mean == Fraction(S, 3)

    # Also verify exact algebraic identities for K >= 2
    if K >= 2:
        assert P_poly(N + 1, N, K) == 0
        for r in range(K, N + 1):
            assert P_poly(r, N, K) - P_poly(r + 1, N, K) == r * (r - K) * (N - r)

        T = {r: P_poly(r, N, K) / (r * (r - 1)) for r in range(K, N + 1)}
        T[N + 1] = Fraction(0)
        for u in range(K, S // 2):
            v = S - u
            lhs = (
                Fraction((u - K) * (N - u)) + 2 * T[u + 1] + 2 * T[v + 1]
                - (Fraction((u + 1 - K) * (N - u - 1)) + 2 * T[u + 2] + 2 * T[v])
            )
            num = (
                N
                * (N - 1)
                * (N + 1)
                * (N - 2 * K)
                * (S - 2 * u - 1)
                * (u * u + u * v + v * v + 2 * u + v)
            )
            den = 3 * u * (u + 1) * (u + 2) * (v - 1) * v * (v + 1)
            rhs = Fraction(num, den)
            assert lhs == rhs, f"Identity mismatch at N={N}, S={S}, u={u}"
            assert lhs >= 0


def main():
    count = 0
    for N in range(2, 81):
        for S in range(N, (3 * N) // 2 + 1):
            verify_pair(N, S)
            count += 1
    print(f"PASS: Verified {count} (N, S) pairs across N=2..80, S in [N, floor(3N/2)] in exact fractions.Fraction.")


if __name__ == "__main__":
    main()
