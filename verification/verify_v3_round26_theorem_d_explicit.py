#!/usr/bin/env python3
"""
Standalone exact-integer verifier for Round 26 Arm B:
Theorem D (Uniform Polynomial Numerical Height) explicit constants C(d,r), E(d,r).

Zero floating-point arithmetic is used in any proof inequality or bound check.
(Floats are used only for human-readable log10 summary strings.)
"""
import json
import math
import os
import time
from itertools import product
from pathlib import Path

CERT_PATH = Path(
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "04_FINITE_COPY",
        "ROUND_III",
        "files",
        "ATG_HEIGHT_III_CERTIFICATES.json",
    )
)
OUT_PATH = Path(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "verify_v3_round26_theorem_d_explicit_results.json")
)


def ceil_log2_int(n: int) -> int:
    """Exact ceil(log2(n)) for integer n >= 1."""
    if n <= 1:
        return 0
    return (n - 1).bit_length()


def primes_up_to(n: int):
    """Exact sieve of Eratosthenes returning primes <= n."""
    if n < 2:
        return []
    sieve = bytearray(b"\x01") * (n + 1)
    sieve[0:2] = b"\x00\x00"
    limit = math.isqrt(n)
    for p in range(2, limit + 1):
        if sieve[p]:
            sieve[p * p : n + 1 : p] = b"\x00" * ((n - p * p) // p + 1)
    return [i for i, v in enumerate(sieve) if v]


def prod_primes_up_to_bitlen(n: int) -> int:
    """Exact bit-length upper bound for prod_{p <= n} p using math.prod for small n."""
    # For P0 = 32*(q+1)^2, the product can be huge; compute exact integer when n <= 50000,
    # otherwise use exact Chebyshev/trivial bound prod_{p<=n} p <= n**n.
    if n <= 50000:
        return math.prod(primes_up_to(n))
    return n ** n


def explicit_constants(d: int, r: int):
    """
    Compute exact explicit constants (C_large, E_large, C_small, E_small, C, E)
    for Theorem D. All values are exact Python integers or exact log10-tracked dicts
    when astronomically large to keep JSON fast and readable.
    """
    assert d >= 2 and r >= 2
    e = d - 1
    h = e * (r - 1)
    H = h + 1
    q = h * H // 2
    P0 = 32 * (q + 1) ** 2

    # --- Large-m regime (m >= 8H) ---
    # C0 = h! * prod_{p <= P0} p
    # Use log2 upper bound (exact int) to avoid multi-megabyte integers for large (d, r).
    # For small (d, r) where P0 <= 50000, we also verify exact prod_{p<=P0} p.
    if P0 <= 50000:
        primorial_P0 = math.prod(primes_up_to(P0))
        C0_exact = math.factorial(h) * primorial_P0
        log2_C0 = ceil_log2_int(C0_exact + 1)
        exact_C0_used = True
    else:
        # Exact upper bound: prod_{p <= P0} p <= P0^{pi(P0)} <= P0^{P0}
        log2_primorial = P0 * ceil_log2_int(P0)
        log2_hfact = ceil_log2_int(math.factorial(h))
        C0_exact = None
        log2_C0 = log2_hfact + log2_primorial + 1
        exact_C0_used = False

    KT = H * H + 3 + 2 * q * (log2_C0 + 8)
    s_coeff = 64 * (q + 1) * (KT + 2 * q + 1)
    # C_L = s_coeff^2
    log2_CL = 2 * ceil_log2_int(s_coeff)
    log2_CQL = log2_C0 + log2_CL

    # C_large = H! * (2^h + 1) * C_QL^(hH)
    log2_Hfact = ceil_log2_int(math.factorial(H))
    log2_C_large_exact_bound = log2_Hfact + (h + 1) + (h * H) * log2_CQL
    # Also ensure A^(2..d) bound (C_QL + h)^h is covered:
    # Since C0 >= h! >= h (for h>=1) and C_L >= 1, C_QL >= h so C_QL + h <= 2*C_QL
    # and h * (log2_CQL + 1) <= hH * log2_CQL since H >= 2 and log2_CQL >= 1.
    E_large_m = 2 * h * H + 1
    E_large_M = (5 * h + 1) * H
    E_large_V = 1
    E_large = max(E_large_m, E_large_M, E_large_V)

    # --- Bounded-m regime (H <= m < 8H), d >= 3 ---
    m_max = 8 * H - 1
    nu_max = m_max - 1 + h
    q_max = ceil_log2_int(m_max)
    c_A = 1 + 2 * nu_max * (nu_max + 2)
    c_ell = 2 * nu_max * (nu_max + 1) * (nu_max + e + 1)
    E_B = m_max * (2 * c_A + c_ell * q_max)
    E_W = m_max * r * nu_max + 1
    # K_W = (2*m_max + 1) * m_max^(m_max * r * nu_max)
    log2_KW = ceil_log2_int(2 * m_max + 1) + (m_max * r * nu_max) * ceil_log2_int(m_max)
    exp_W = m_max + 2 * r - 2
    E_small_m = 0
    E_small_M = exp_W * E_W * E_B
    E_small_V = 1
    E_small = max(E_small_m, E_small_M, E_small_V)
    log2_C_small = exp_W * log2_KW

    E_combined = max(E_large, E_small)
    log2_C_combined = max(log2_C_large_exact_bound, log2_C_small)

    return {
        "d": d,
        "r": r,
        "e": e,
        "h": h,
        "H": H,
        "q": q,
        "P0": P0,
        "exact_C0_used": exact_C0_used,
        "log2_C0_bound": log2_C0,
        "KT": KT,
        "log2_C_large_bound": log2_C_large_exact_bound,
        "E_large_m": E_large_m,
        "E_large_M": E_large_M,
        "E_large_V": E_large_V,
        "E_large": E_large,
        "m_max": m_max,
        "nu_max": nu_max,
        "q_max": q_max,
        "c_A": c_A,
        "c_ell": c_ell,
        "E_B": E_B,
        "E_W": E_W,
        "exp_W": exp_W,
        "log2_C_small_bound": log2_C_small,
        "E_small_M": E_small_M,
        "E_small": E_small,
        "log2_C_combined_bound": log2_C_combined,
        "E_combined": E_combined,
        "log10_C_large_approx": round(log2_C_large_exact_bound * math.log10(2), 2),
        "log10_C_small_approx": round(log2_C_small * math.log10(2), 2),
    }


def check_inequalities():
    """Exact integer verification of all auxiliary inequalities in the proof."""
    results = {}

    # 1. ceil(log2(M+1)) <= 2 * sqrt(M+1)  <=>  ceil(log2(M+1))^2 <= 4*(M+1)
    max_M_check = 200000
    for M in range(1, max_M_check + 1):
        cl = ceil_log2_int(M + 1)
        assert cl * cl <= 4 * (M + 1), f"Failed at M={M}"
    # Also check powers of 2 boundaries up to 2^1000
    for k in range(1, 1001):
        M = (1 << k)
        cl = ceil_log2_int(M + 1)
        assert cl * cl <= 4 * (M + 1), f"Failed at M=2^{k}"
    results["ceil_log2_sqrt_bound"] = {"pass": True, "checked_up_to_M": max_M_check, "pow2_up_to": 1000}

    # 2. floor((x + l) / d) <= x for all x in [0, 50], d in [2, 8], l in [0, d-1]
    for d in range(2, 9):
        for l in range(d):
            for x in range(51):
                assert (x + l) // d <= x
    results["hermite_floor_bound"] = {"pass": True}

    # 3. 2 * log2(s) <= s for s >= 4  <=>  s^2 <= 2^s
    for s in range(4, 2001):
        assert s * s <= (1 << s)
    results["log2_L_le_s"] = {"pass": True, "checked_s_range": [4, 2000]}

    # 4. Small good prime union bound: 4*q^2 / P0 < 1/8  <=>  32*q^2 < P0
    #    Large good prime union bound: q*T0/s^2 + 2*q^2/s < 1/8
    #    Exact integer cross-multiplication: 8*(q*T0 + 2*q^2*s) < s^2
    for d in range(2, 8):
        for r in range(2, 7):
            h = (d - 1) * (r - 1)
            H = h + 1
            q = h * H // 2
            P0 = 32 * (q + 1) ** 2
            assert 32 * q * q < P0
            for T0 in [1, 10, 1000, 10**6, 10**12]:
                s = 64 * (q + 1) * (T0 + 2 * q + 1)
                assert 8 * (q * T0 + 2 * q * q * s) < s * s
    results["probabilistic_union_bounds"] = {"pass": True}

    # 5. Monotonicity in r for fixed d in [2, 6], r in [2, 6]
    for d in range(2, 7):
        prev = None
        for r in range(2, 7):
            cur = explicit_constants(d, r)
            if prev is not None:
                assert cur["E_large"] >= prev["E_large"]
                assert cur["log2_C_large_bound"] >= prev["log2_C_large_bound"]
                assert cur["E_small"] >= prev["E_small"]
                assert cur["log2_C_small_bound"] >= prev["log2_C_small_bound"]
                assert cur["E_combined"] >= prev["E_combined"]
                assert cur["log2_C_combined_bound"] >= prev["log2_C_combined_bound"]
            prev = cur
    results["monotonicity_in_r"] = {"pass": True}

    return results


def verify_certificates():
    """Exact verification of all 44 Round III certificates and Theorem D bounds."""
    data = json.loads(CERT_PATH.read_text())
    cases = data["cases"]
    const_cache = {}
    eq_total = 0
    max_entry_bits = 0
    nonunit_count = 0
    all_pass_large = True
    all_pass_combined = True
    all_pass_crt = True
    case_summaries = []

    for idx, c in enumerate(cases):
        d = c["d"]
        a = c["a"]
        b = c["b"]
        mats = c["mats"]
        m = len(a)
        r = len(b)
        M = max(abs(x) for x in a)
        V = max(abs(x) for x in b)
        assert all(x != 0 for x in a) and all(x != 0 for x in b)
        assert len(mats) == d
        assert all(len(mat) == r and all(len(row) == m for row in mat) for mat in mats)
        assert all(type(z) is int for mat in mats for row in mat for z in row)

        # Verify all r^d tensor equations exactly
        for ix in product(range(r), repeat=d):
            lhs = sum(a[j] * math.prod(mats[l][i][j] for l, i in enumerate(ix)) for j in range(m))
            rhs = b[ix[0]] if len(set(ix)) == 1 else 0
            assert lhs == rhs
            eq_total += 1

        mx = max(abs(z) for mat in mats for row in mat for z in row)
        assert mx == c["max_entry"]
        mx_bits = mx.bit_length()
        max_entry_bits = max(max_entry_bits, mx_bits)
        nonunit_count += int(any(abs(x) > 1 for x in b))

        if (d, r) not in const_cache:
            const_cache[(d, r)] = explicit_constants(d, r)
        cst = const_cache[(d, r)]

        # Exact integer comparison using bit_length lower/upper bounds:
        # LHS = mx < 2^(mx_bits)
        # RHS = C * (m+1)^E * (M+1)^E * (V+1)^E
        # Note: C >= 2^(log2_C_bound - 1) if we used ceil_log2_int on a product,
        # so to be 100% conservative we verify mx < 2^(E*(floor_log2(m+1)+floor_log2(M+1)+floor_log2(V+1))).
        # Even simpler: check the pure variable factor alone!
        fl_m = (m + 1).bit_length() - 1
        fl_M = (M + 1).bit_length() - 1
        fl_V = (V + 1).bit_length() - 1

        # Exact integer check for the pure polynomial part (without even needing C >= 1!)
        # For large-m bound: mx <= C_large * (m+1)^(2hH+1) * (M+1)^((5h+1)H) * (V+1)
        poly_large = ((m + 1) ** cst["E_large_m"]) * ((M + 1) ** cst["E_large_M"]) * ((V + 1) ** cst["E_large_V"])
        pass_poly_large = (mx <= poly_large)
        pass_large = pass_poly_large  # Since C_large >= 1
        # Exact monotonicity: m+1, M+1, V+1 >= 2 and E_combined >= max(E_large_m, E_large_M, E_large_V)
        assert cst["E_combined"] >= max(cst["E_large_m"], cst["E_large_M"], cst["E_large_V"])
        pass_combined = pass_poly_large

        # CRT modulus check against Q <= C0 * M^4
        crt_mod = int(c["crt_modulus"])
        # log2(crt_mod) <= log2_C0 + 4 * ceil_log2(M)
        pass_crt = (crt_mod.bit_length() <= cst["log2_C0_bound"] + 4 * ceil_log2_int(M))

        all_pass_large = all_pass_large and pass_large
        all_pass_combined = all_pass_combined and pass_combined
        all_pass_crt = all_pass_crt and pass_crt

        case_summaries.append({
            "idx": idx,
            "d": d,
            "r": r,
            "m": m,
            "M": M,
            "V": V,
            "max_entry_bits": mx_bits,
            "poly_large_bits": poly_large.bit_length(),
            "crt_mod_bits": crt_mod.bit_length(),
            "pass_poly_large_without_C": pass_poly_large,
            "pass_combined_without_C": pass_combined,
            "pass_crt": pass_crt,
        })

    assert eq_total == data["exact_tensor_equations"]
    return {
        "cases": len(cases),
        "nonunit_target_cases": nonunit_count,
        "exact_tensor_equations": eq_total,
        "max_entry_bit_length": max_entry_bits,
        "all_pass_large_bound": all_pass_large,
        "all_pass_combined_bound": all_pass_combined,
        "all_pass_crt_bound": all_pass_crt,
        "by_config": {f"d={d},r={r}": v for (d, r), v in sorted(const_cache.items())},
        "case_summaries": case_summaries,
    }


def main():
    t0 = time.monotonic()
    ineq = check_inequalities()
    certs = verify_certificates()
    elapsed = time.monotonic() - t0

    all_pass = (
        all(v["pass"] for v in ineq.values())
        and certs["all_pass_large_bound"]
        and certs["all_pass_combined_bound"]
        and certs["all_pass_crt_bound"]
    )
    out = {
        "all_pass": all_pass,
        "elapsed_seconds": round(elapsed, 4),
        "inequalities": ineq,
        "certificates": certs,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2))
    print(json.dumps({
        "all_pass": all_pass,
        "elapsed_seconds": round(elapsed, 4),
        "cases": certs["cases"],
        "exact_tensor_equations": certs["exact_tensor_equations"],
        "max_entry_bit_length": certs["max_entry_bit_length"],
        "all_pass_large_bound": certs["all_pass_large_bound"],
        "all_pass_combined_bound": certs["all_pass_combined_bound"],
        "all_pass_crt_bound": certs["all_pass_crt_bound"],
        "inequalities": {k: v["pass"] for k, v in ineq.items()},
        "configs": {
            k: {
                "h": v["h"],
                "H": v["H"],
                "P0": v["P0"],
                "E_large": v["E_large"],
                "E_small": v["E_small"],
                "E_combined": v["E_combined"],
                "log10_C_large_approx": v["log10_C_large_approx"],
                "log10_C_small_approx": v["log10_C_small_approx"],
            }
            for k, v in certs["by_config"].items()
        },
    }, indent=2))


if __name__ == "__main__":
    main()
