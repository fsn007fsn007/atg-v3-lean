#!/usr/bin/env python3
"""
Round 26 Arm A: Perturbation / Absorption Lemma & Exact Theorem G Audit.

1. Aggregates exact global worst-case margins across ALL 15 frontier result JSONs
   covering 451 <= k <= 146,000 (145,550/145,550 contiguous integers).
2. Measures the TRUE IEEE-754 double occupancy-DP rounding error
   (double, DP_THRESH=1e-60) vs hardware 80-bit long double (u=5.42e-20, thresh=1e-80)
   on all 25 critical k values spanning every round's worst-case margins,
   and compares against the deterministic contractive L1 bound 4*n*u.
3. Re-checks all 25 critical k values with the round 25 C pipeline to record
   their exact per-k L1_err, min_neg_d2_post, min_q_post_peel, surplus, and config.
4. Independently encloses the exact occupancy pmf for small k (451, 500) using
   50-dps mpmath.iv interval arithmetic.
5. Evaluates rigorously whether a Perturbation / Absorption Lemma upgrades
   451 <= k <= 146,000 to PROVED from the stored double-precision JSONs alone.
"""

import ctypes
import decimal
import json
import os
import subprocess
import sys
import tempfile
import time

import mpmath

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_JSON = os.path.join(OUT_DIR, "verify_v3_round26_perturbation_lemma_results.json")

CRITICAL_KS = [
    (451, "R09 start of 451..146000 range"),
    (1696, "R13 max_L1=1.395e-13"),
    (1843, "R13 min_neg_d2=8.924e-8"),
    (2359, "R15 min_neg_d2=8.038e-8"),
    (3416, "R18 min_neg_d2=2.207e-8"),
    (9480, "R19 max_L1=9.075e-13"),
    (9633, "R19 min_neg_d2=3.555e-8"),
    (23816, "R20 min_neg_d2=2.557e-9"),
    (32980, "R21 GLOBAL max_L1=9.9999e-13"),
    (37648, "R21 GLOBAL min_surplus=6.036e-7"),
    (49499, "R21 min_neg_d2=1.780e-10"),
    (70717, "R22 min_neg_d2=8.655e-11"),
    (75295, "R23 min_q_post=6.652e-9"),
    (81802, "R23 GLOBAL min_d2_ratio=3.445e-4"),
    (97671, "R23 min_neg_d2=3.590e-11"),
    (101942, "R24 GLOBAL min_q_post=6.826e-10"),
    (112872, "R24 min_neg_d2=5.996e-11"),
    (127966, "R25a max_L1=9.9997e-13"),
    (130610, "R25a min_q_post=3.290e-9"),
    (133269, "R25a GLOBAL min_core_mass=0.06631"),
    (136577, "R25b GLOBAL min_neg_d2=2.509e-11"),
    (137296, "R25b min_q_post=1.899e-8"),
    (142298, "R25b max_L1=9.9916e-13"),
    (145937, "R25b analytic overlap K3_full"),
    (146000, "R25b top of frontier"),
]

C_FAST = r"""
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static void dp_double(int32_t k, int32_t n, double thresh, double *p_out) {
    int32_t cap = k + 2;
    double *p = (double *)calloc((size_t)cap, sizeof(double));
    double *nxt = (double *)calloc((size_t)cap, sizeof(double));
    double inv_k = 1.0 / (double)k;
    p[1] = 1.0;
    int32_t lo = 1, hi = 1;
    for (int32_t t = 1; t < n; ++t) {
        int32_t nlo = lo, nhi = (hi + 1 <= k) ? (hi + 1) : k;
        for (int32_t x = nlo; x <= nhi; ++x) nxt[x] = 0.0;
        for (int32_t x = lo; x <= hi; ++x) {
            double px = p[x];
            if (px == 0.0) continue;
            double stay = (double)x * inv_k;
            nxt[x] += px * stay;
            if (x < k) nxt[x + 1] += px * (1.0 - stay);
        }
        while (nlo <= nhi && nxt[nlo] < thresh) { nxt[nlo] = 0.0; ++nlo; }
        while (nhi >= nlo && nxt[nhi] < thresh) { nxt[nhi] = 0.0; --nhi; }
        double *tmp = p; p = nxt; nxt = tmp;
        lo = nlo; hi = nhi;
    }
    memcpy(p_out, p, (size_t)(k + 1) * sizeof(double));
    free(p); free(nxt);
}

static void dp_ld(int32_t k, int32_t n, long double thresh, long double *p_out) {
    int32_t cap = k + 2;
    long double *p = (long double *)calloc((size_t)cap, sizeof(long double));
    long double *nxt = (long double *)calloc((size_t)cap, sizeof(long double));
    long double inv_k = 1.0L / (long double)k;
    p[1] = 1.0L;
    int32_t lo = 1, hi = 1;
    for (int32_t t = 1; t < n; ++t) {
        int32_t nlo = lo, nhi = (hi + 1 <= k) ? (hi + 1) : k;
        for (int32_t x = nlo; x <= nhi; ++x) nxt[x] = 0.0L;
        for (int32_t x = lo; x <= hi; ++x) {
            long double px = p[x];
            if (px == 0.0L) continue;
            long double stay = (long double)x * inv_k;
            nxt[x] += px * stay;
            if (x < k) nxt[x + 1] += px * (1.0L - stay);
        }
        while (nlo <= nhi && nxt[nlo] < thresh) { nxt[nlo] = 0.0L; ++nlo; }
        while (nhi >= nlo && nxt[nhi] < thresh) { nxt[nhi] = 0.0L; --nhi; }
        long double *tmp = p; p = nxt; nxt = tmp;
        lo = nlo; hi = nhi;
    }
    memcpy(p_out, p, (size_t)(k + 1) * sizeof(long double));
    free(p); free(nxt);
}

void compare_dp_ld(int32_t k, int32_t n, double *out_stats) {
    double *pd = (double *)calloc((size_t)(k + 1), sizeof(double));
    long double *pl = (long double *)calloc((size_t)(k + 1), sizeof(long double));
    dp_double(k, n, 1e-60, pd);
    dp_ld(k, n, 1e-80L, pl);
    long double l1 = 0.0L, linf = 0.0L, max_d2 = 0.0L;
    long double sd = 0.0L, sl = 0.0L, md = 0.0L, ml = 0.0L;
    for (int32_t x = 0; x <= k; ++x) {
        long double diff = fabsl((long double)pd[x] - pl[x]);
        l1 += diff;
        if (diff > linf) linf = diff;
        sd += (long double)pd[x]; sl += pl[x];
        md += (long double)x * (long double)pd[x];
        ml += (long double)x * pl[x];
    }
    for (int32_t x = 1; x < k; ++x) {
        long double d2d = 2.0L * (long double)pd[x] - (long double)pd[x - 1] - (long double)pd[x + 1];
        long double d2l = 2.0L * pl[x] - pl[x - 1] - pl[x + 1];
        long double dd = fabsl(d2d - d2l);
        if (dd > max_d2) max_d2 = dd;
    }
    out_stats[0] = (double)l1;
    out_stats[1] = (double)linf;
    out_stats[2] = (double)fabsl(sd - 1.0L);
    out_stats[3] = (double)fabsl(sl - 1.0L);
    out_stats[4] = (double)fabsl(md / sd - ml / sl);
    out_stats[5] = (double)(3.0L * (ml / sl) - (long double)k);
    out_stats[6] = (double)max_d2;
    free(pd); free(pl);
}
"""


def frontier_n_l3(k):
    with decimal.localcontext() as ctx:
        ctx.prec = 80
        kd = decimal.Decimal(k)
        n = int((decimal.Decimal(3).ln() / (kd / (kd - 1)).ln()))
    while (k ** (n + 1)) <= 3 * ((k - 1) ** (n + 1)):
        n += 1
    while (k ** n) > 3 * ((k - 1) ** n):
        n -= 1
    return n


def aggregate_margins():
    rows = []
    with open(os.path.join(BASE_DIR, "verify_v3_round09_k3_asymptotics_results.json")) as fh:
        d = json.load(fh)["extended_range"]
        ms = d["margin_stats"]
        rows.append({
            "round": "R09", "range": [451, 700], "n_k": d["total_tested"], "passed": d["passed"],
            "max_L1": d["max_marginal_l1_err"], "max_L1_k": None,
            "min_q_post": ms["min_q_post_peel"]["min"], "min_q_post_k": None,
            "min_neg_d2": ms["min_neg_d2_post"]["min"], "min_neg_d2_k": None,
            "min_d2_ratio": None, "min_d2_ratio_k": None,
            "min_core_mass": None, "min_core_mass_k": None,
            "min_surplus": ms["surplus_q_minus_k"]["min"], "min_surplus_k": None,
            "dp_thresh": "dense",
        })
    with open(os.path.join(BASE_DIR, "verify_v3_round10_tapered_k3_results.json")) as fh:
        d = json.load(fh)["extended_range_701_1000"]
        rows.append({
            "round": "R10", "range": [701, 1000], "n_k": d["total_tested"], "passed": d["passed"],
            "max_L1": d["max_marginal_l1_err"], "max_L1_k": None,
            "min_q_post": d["min_q_post_peel"], "min_q_post_k": None,
            "min_neg_d2": d["min_neg_d2_post"], "min_neg_d2_k": None,
            "min_d2_ratio": None, "min_d2_ratio_k": None,
            "min_core_mass": None, "min_core_mass_k": None,
            "min_surplus": d["min_surplus_q_minus_k"], "min_surplus_k": None,
            "dp_thresh": "dense",
        })
    with open(os.path.join(BASE_DIR, "verify_v3_round11_c2_k3_results.json")) as fh:
        d = json.load(fh)["extended_range_1001_1200"]
        rows.append({
            "round": "R11", "range": [1001, 1200], "n_k": d["total_tested"], "passed": d["passed"],
            "max_L1": d["max_marginal_l1_err"], "max_L1_k": None,
            "min_q_post": d["min_q_post_peel"], "min_q_post_k": None,
            "min_neg_d2": d["min_neg_d2_post"], "min_neg_d2_k": None,
            "min_d2_ratio": None, "min_d2_ratio_k": None,
            "min_core_mass": None, "min_core_mass_k": None,
            "min_surplus": d["min_surplus_q_minus_k"], "min_surplus_k": None,
            "dp_thresh": "dense",
        })
    with open(os.path.join(BASE_DIR, "verify_v3_round12_fartail_k3_results.json")) as fh:
        d = json.load(fh)["extended_range_1201_1500"]
        rows.append({
            "round": "R12", "range": [1201, 1500], "n_k": d["total_tested"], "passed": d["passed"],
            "max_L1": d["max_marginal_l1_err"], "max_L1_k": None,
            "min_q_post": d["min_q_post_peel"], "min_q_post_k": None,
            "min_neg_d2": d["min_neg_d2_post"], "min_neg_d2_k": None,
            "min_d2_ratio": d["min_d2_ratio"], "min_d2_ratio_k": None,
            "min_core_mass": None, "min_core_mass_k": None,
            "min_surplus": d["min_surplus_q_minus_k"], "min_surplus_k": None,
            "dp_thresh": "dense",
        })
    for rnd, fname in [
        ("R13", "verify_v3_round13_frontier_1501_2000_results.json"),
        ("R15", "verify_v3_round15_frontier_2001_3000_results.json"),
        ("R18", "verify_v3_round18_frontier_3001_5000_results.json"),
        ("R19", "verify_v3_round19_frontier_5001_10000_results.json"),
        ("R20", "verify_v3_round20_frontier_10001_25000_results.json"),
        ("R21", "verify_v3_round21_frontier_25001_50000_results.json"),
        ("R22", "verify_v3_round22_frontier_50001_75000_results.json"),
        ("R23", "verify_v3_round23_frontier_75001_100000_results.json"),
        ("R24", "verify_v3_round24_frontier_100001_125000_results.json"),
        ("R25a", "verify_v3_round25_frontier_125001_135500_results.json"),
        ("R25b", "verify_v3_round25_frontier_135501_146000_results.json"),
    ]:
        with open(os.path.join(BASE_DIR, fname)) as fh:
            d = json.load(fh)
        rows.append({
            "round": rnd,
            "range": d["k_range"],
            "n_k": d["total_tested"],
            "passed": d["passed"],
            "max_L1": d.get("max_marginal_l1_err"),
            "max_L1_k": d.get("max_marginal_l1_err_k"),
            "min_q_post": d.get("min_q_post_peel"),
            "min_q_post_k": d.get("min_q_post_peel_k"),
            "min_neg_d2": d.get("min_neg_d2_post"),
            "min_neg_d2_k": d.get("min_neg_d2_post_k"),
            "min_d2_ratio": d.get("min_d2_ratio"),
            "min_d2_ratio_k": d.get("min_d2_ratio_k"),
            "min_core_mass": d.get("min_core_mass"),
            "min_core_mass_k": d.get("min_core_mass_k"),
            "min_surplus": d.get("min_surplus_q_minus_k"),
            "min_surplus_k": d.get("min_surplus_q_minus_k_at"),
            "dp_thresh": str(d.get("dp_threshold", "1e-300" if rnd in ("R19", "R20") else "dense")),
            "dp_thresh_vs_1e300": d.get("dp_threshold_accuracy_vs_1e300"),
        })

    global_worst = {
        "total_k": sum(r["n_k"] for r in rows),
        "total_passed": sum(r["passed"] for r in rows),
        "max_L1": max((r["max_L1"], r["round"], r["max_L1_k"]) for r in rows),
        "min_q_post_peel": min((r["min_q_post"], r["round"], r["min_q_post_k"]) for r in rows),
        "min_neg_d2_post": min((r["min_neg_d2"], r["round"], r["min_neg_d2_k"]) for r in rows),
        "min_d2_ratio": min((r["min_d2_ratio"], r["round"], r["min_d2_ratio_k"]) for r in rows if r["min_d2_ratio"] is not None),
        "min_core_mass": min((r["min_core_mass"], r["round"], r["min_core_mass_k"]) for r in rows if r["min_core_mass"] is not None),
        "min_surplus_q_minus_k": min((r["min_surplus"], r["round"], r["min_surplus_k"]) for r in rows),
    }
    return rows, global_worst


def main():
    t0 = time.time()
    sys.path.insert(0, BASE_DIR)
    import verify_v3_round25_frontier_135501_146000 as r25

    rows, global_worst = aggregate_margins()
    u_d = 2.0 ** -53
    u_ld = 2.0 ** -64
    u_q128 = 2.0 ** -113
    n_max = frontier_n_l3(146000)

    dp_audit = []
    r25_recheck = []
    with tempfile.TemporaryDirectory() as tmpdir:
        cp = os.path.join(tmpdir, "fast_dp.c")
        sp = os.path.join(tmpdir, "fast_dp.so")
        with open(cp, "w") as fh:
            fh.write(C_FAST)
        subprocess.check_call(["gcc", "-O3", "-march=native", "-ffp-contract=off", "-shared", "-fPIC", cp, "-o", sp, "-lm"])
        lib = ctypes.CDLL(sp)
        lib.compare_dp_ld.argtypes = [ctypes.c_int32, ctypes.c_int32, ctypes.POINTER(ctypes.c_double)]

        print("=== FAST HARDWARE AUDIT: double(1e-60) vs long double(1e-80) DP ===", flush=True)
        hdr = f"{'k':>7} {'n':>7} {'dp_L1':>10} {'dp_Linf':>10} {'dp_d2':>10} {'4nu_d':>10} {'4nu_ld':>10} {'r25_ok':>6} {'r25_L1':>10} {'r25_d2':>10} {'r25_qmin':>10} {'ld':>3}  note"
        print(hdr, flush=True)
        print("-" * len(hdr), flush=True)
        for k, note in CRITICAL_KS:
            n = frontier_n_l3(k)
            st = (ctypes.c_double * 7)()
            lib.compare_dp_ld(k, n, st)
            dp_audit.append({
                "k": k, "n": n, "note": note,
                "dp_double_vs_ld80_l1": st[0],
                "dp_double_vs_ld80_linf": st[1],
                "dp_double_sum_err": st[2],
                "dp_ld80_sum_err": st[3],
                "dp_double_mean_err": st[4],
                "ld80_3mu_minus_k": st[5],
                "dp_double_max_d2_err": st[6],
                "apriori_4nu_double": 4.0 * n * u_d,
                "apriori_4nu_ld80": 4.0 * n * u_ld,
                "apriori_4nu_q128": 4.0 * n * u_q128,
            })
            _, ok, met = r25.verify_one_k_c(k)
            rec = {
                "k": k, "n": n, "ok": bool(ok),
                "config_used": met["config_used"] if ok else None,
                "used_ld_fallback": bool(met["used_ld_fallback"]) if ok else None,
                "l1_err": met["l1_err"] if ok else None,
                "min_q_post_peel": met["min_q_post_peel"] if ok else None,
                "min_neg_d2_post": met["min_neg_d2_post"] if ok else None,
                "d2_ratio": met["d2_ratio"] if ok else None,
                "core_mass": met["core_mass"] if ok else None,
                "surplus_q_minus_k": met["surplus_q_minus_k"] if ok else None,
                "min_triple_sum_minus_k": (met["min_triple_sum"] - k) if ok else None,
                "N_width": met["N_width"] if ok else None,
                "num_emitted": met["num_emitted"] if ok else None,
            }
            r25_recheck.append(rec)
            l1_s = f"{rec['l1_err']:.2e}" if ok else "-"
            d2_s = f"{rec['min_neg_d2_post']:.2e}" if ok else "-"
            qm_s = f"{rec['min_q_post_peel']:.2e}" if ok else "-"
            ld_s = "LD" if (ok and rec["used_ld_fallback"]) else "D"
            print(f"{k:>7} {n:>7} {st[0]:>10.2e} {st[1]:>10.2e} {st[6]:>10.2e} {4*n*u_d:>10.2e} {4*n*u_ld:>10.2e} {str(bool(ok)):>6} {l1_s:>10} {d2_s:>10} {qm_s:>10} {ld_s:>3}  {note}", flush=True)

    mpmath.mp.dps = 50
    mpmath.iv.dps = 50
    iv_checks = []
    print("\n=== 50-dps mpmath.iv EXACT OCCUPANCY PMF CHECK ===", flush=True)
    for ks in (451, 500):
        ns = frontier_n_l3(ks)
        k_iv = mpmath.iv.mpf(ks)
        p = [mpmath.iv.mpf(0)] * (ks + 1)
        p[1] = mpmath.iv.mpf(1)
        hi = 1
        for _ in range(1, ns):
            nxt = [mpmath.iv.mpf(0)] * (ks + 1)
            nhi = min(hi + 1, ks)
            for x in range(1, hi + 1):
                px = p[x]
                stay = mpmath.iv.mpf(x) / k_iv
                nxt[x] += px * stay
                if x < ks:
                    nxt[x + 1] += px * (mpmath.iv.mpf(ks - x) / k_iv)
            p = nxt
            hi = nhi
        max_w = max(float(p[x].delta) for x in range(ks + 1))
        s_iv = sum(p)
        m_iv = sum(mpmath.iv.mpf(x) * p[x] for x in range(ks + 1))
        entry = {
            "k": ks, "n": ns, "max_interval_width": max_w,
            "sum_contains_1": mpmath.iv.mpf(1) in s_iv,
            "surplus_3mu_minus_k_lo": float((3 * m_iv - k_iv).a),
            "surplus_3mu_minus_k_hi": float((3 * m_iv - k_iv).b),
        }
        iv_checks.append(entry)
        print(f"  k={ks}, n={ns}: max_width={max_w:.3e}, 1 in sum={entry['sum_contains_1']}, 3mu-k=[{entry['surplus_3mu_minus_k_lo']:.6e}, {entry['surplus_3mu_minus_k_hi']:.6e}]", flush=True)

    max_dp_l1 = max(e["dp_double_vs_ld80_l1"] for e in dp_audit)
    max_dp_linf = max(e["dp_double_vs_ld80_linf"] for e in dp_audit)
    max_dp_d2 = max(e["dp_double_max_d2_err"] for e in dp_audit)
    all_r25_ok = all(r["ok"] for r in r25_recheck)

    out = {
        "audit_date": "2026-12-30",
        "range_audited": [451, 146000],
        "segment_table": rows,
        "global_worst_margins": global_worst,
        "apriori_bounds_at_146000": {
            "n": n_max,
            "double_4nu": 4.0 * n_max * u_d,
            "ld80_4nu": 4.0 * n_max * u_ld,
            "q128_4nu": 4.0 * n_max * u_q128,
            "min_neg_d2_post_over_4": global_worst["min_neg_d2_post"][0] / 4.0,
            "double_4nu_exceeds_min_neg_d2_over_4": (4.0 * n_max * u_d) > (global_worst["min_neg_d2_post"][0] / 4.0),
            "ld80_4nu_below_min_neg_d2_over_4_factor": (global_worst["min_neg_d2_post"][0] / 4.0) / (4.0 * n_max * u_ld),
        },
        "mpmath_iv_small_checks": iv_checks,
        "dp_double_vs_ld80_audit": dp_audit,
        "r25_critical_k_recheck": r25_recheck,
        "summary": {
            "num_critical_k_tested": len(CRITICAL_KS),
            "all_critical_k_r25_ok": all_r25_ok,
            "max_measured_dp_double_l1_err_vs_ld80": max_dp_l1,
            "max_measured_dp_double_linf_err_vs_ld80": max_dp_linf,
            "max_measured_dp_double_d2_err_vs_ld80": max_dp_d2,
            "ratio_min_neg_d2_post_to_4_max_L1": global_worst["min_neg_d2_post"][0] / (4.0 * global_worst["max_L1"][0]),
            "ratio_min_neg_d2_post_to_4_1e12": global_worst["min_neg_d2_post"][0] / 4e-12,
            "can_upgrade_451_to_146000_to_PROVED_from_stored_JSONs_alone": False,
            "recommended_status_in_main_v3": "COMPUTATIONALLY VERIFIED",
        },
        "seconds": round(time.time() - t0, 3),
    }
    with open(OUT_JSON, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nDONE in {out['seconds']}s -> {OUT_JSON}", flush=True)
    print(f"max_dp_L1(double vs ld80) = {max_dp_l1:.3e}", flush=True)
    print(f"max_dp_Linf               = {max_dp_linf:.3e}", flush=True)
    print(f"max_dp_d2                 = {max_dp_d2:.3e}", flush=True)
    print(f"all_critical_k_r25_ok     = {all_r25_ok}", flush=True)


if __name__ == "__main__":
    main()
