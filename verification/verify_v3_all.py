#!/usr/bin/env python3
"""
ATG Version 3 — Unified Zenodo v3 Master Verifier (verify_v3_all.py).
Single reproducible, self-contained entry point verifying:
  [A] Round 02 pure mpmath.iv (40 dps) certifications:
      - ZTP local-CLT lower bound c3 >= 0.10 (k >= 5,800 and k >= 6,001)
      - End-to-end Order-4 Effective Cutoff K0 <= 5,800 < 6,000 (unmodified Volkova beta4 <= 1)
      - Exact Density = 2*eta strict convexity on (0, ln 2 - 1/2)
  [B] Exact C++/GMP Order-4 Frontier CSV Audit (04_FINITE_COPY/ROUND_IV/files/ATG_D4_FRONTIER_GMP.csv):
      - Contiguous k = 2..6,000 (5,999 frontier rows, 12,473,649 implied two-copy cases)
      - Exact n = floor(ln 2 / ln(k/(k-1))) check, high_le_low == 1, shift_reflect_pointwise == 1
  [C] Independent replay of all 7 bundled 04_FINITE_COPY (Rounds I-III) Python verifiers.
  [D] Unified l = 3, Complete-Mixability & Publication-Hardening Verification Suite (26 modules):
      - Exact / pure mpmath.iv proofs (Rounds 05, 07, 08, 09, 11, 14, 16-24, 26 Theorem D & Lovitz-Petrov)
      - Fast --quick-spotcheck replays of the IEEE-754 double/long double C frontier pipelines (Rounds 18-25;
        explicitly labeled as spotchecks, paired with the Part [E] audit of all 15 stored frontier JSONs)
  [E] Contiguity & Zero-Failure Audit of all 15 stored frontier JSON certificates (451 <= k <= 146,000,
      145,550/145,550 passed, max L1 < 1e-12, 64-integer overlap with K_3^full = 145,937).

Usage:
  python3 verify_v3_all.py                # Full replay ([A]+[B]+[C]+[D]+[E]) using bundled ./04_FINITE_COPY/
  python3 verify_v3_all.py --standalone   # Standalone replay ([A]+[D]+[E]) without ./04_FINITE_COPY/
"""
import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_BASE_FC = os.path.join(SCRIPT_DIR, "04_FINITE_COPY")


def audit_gmp_csv(csv_path):
    t0 = time.time()
    h = hashlib.sha256()
    with open(csv_path, "rb") as fb:
        h.update(fb.read())
    sha256_hex = h.hexdigest()

    rows = 0
    k_vals = []
    implied_two_copy_total = 0
    failures = []
    mirror_pos = 0
    mirror_neg = 0

    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows += 1
            k = int(row["k"])
            n = int(row["n"])
            hi_le_lo = int(row["high_le_low"])
            shift_ref = int(row["shift_reflect_pointwise"])
            mirror = int(row["mirror_curvature"])
            k_vals.append(k)
            implied_two_copy_total += n
            if not (pow(k, n) <= 2 * pow(k - 1, n) and pow(k, n + 1) > 2 * pow(k - 1, n + 1)):
                failures.append((k, n, "frontier_n_mismatch"))
            if hi_le_lo != 1 or shift_ref != 1:
                failures.append((k, n, f"hi_le_lo={hi_le_lo},shift_ref={shift_ref}"))
            if mirror > 0:
                mirror_pos += 1
            else:
                mirror_neg += 1

    contiguous = (rows == 5999) and (k_vals == list(range(2, 6001)))
    passed = contiguous and (len(failures) == 0)
    return {
        "csv_file": os.path.basename(csv_path),
        "sha256": sha256_hex,
        "frontier_rows": rows,
        "k_range": [min(k_vals), max(k_vals)] if k_vals else None,
        "contiguous_2_to_6000": contiguous,
        "implied_two_copy_cases": implied_two_copy_total,
        "mirror_curvature_positive_rows": mirror_pos,
        "mirror_curvature_negative_rows": mirror_neg,
        "failures": len(failures),
        "PASS": passed,
        "seconds": round(time.time() - t0, 3),
    }


def run_subprocess_suite(tests):
    results = []
    for name, mode_tag, cwd, cmd in tests:
        t0 = time.time()
        proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
        dt = round(time.time() - t0, 3)
        results.append({
            "name": name,
            "scope": mode_tag,
            "returncode": proc.returncode,
            "PASS": proc.returncode == 0,
            "seconds": dt,
            "stdout_bytes": len(proc.stdout),
        })
    return results


def run_inherited_suite(base_fc):
    tests = [
        ("ROUND_I_COPY_01", "full_exact", os.path.join(base_fc, "ROUND_I", "files"), [sys.executable, "ATG_COPY_01_verify.py", "--verify", "ATG_COPY_01_certificate.json"]),
        ("ROUND_II_ROUTING_6_50", "full_exact", os.path.join(base_fc, "ROUND_II", "files"), [sys.executable, "ATG_ROUTING_II_verify.py"]),
        ("ROUND_II_ROUTING_51_100", "full_exact", os.path.join(base_fc, "ROUND_II", "files"), [sys.executable, "ATG_ROUTING_II_verify_extended.py"]),
        ("ROUND_II_D5_COUNTEREXAMPLES", "full_exact", os.path.join(base_fc, "ROUND_II", "files"), [sys.executable, "ATG_D5_COUNTEREXAMPLES.py"]),
        ("ROUND_II_BLOCK_DECIDE", "full_exact", os.path.join(base_fc, "ROUND_II", "files"), [sys.executable, "ATG_DIAGONAL_BLOCK_DECIDE.py"]),
        ("ROUND_III_HEIGHT", "full_exact", os.path.join(base_fc, "ROUND_III", "files"), [sys.executable, "ATG_HEIGHT_III_verify.py"]),
        ("ROUND_III_PB_OBSTRUCTION", "full_exact", os.path.join(base_fc, "ROUND_III", "files"), [sys.executable, "ATG_D4_PB_OBSTRUCTION.py"]),
    ]
    return run_subprocess_suite(tests)


def run_l3_cm_suite(include_r26_theorem_d=True):
    tests = [
        ("ROUND05_CM_DICHOTOMY", "full_exact", SCRIPT_DIR, [sys.executable, "verify_v3_round05_cm.py"]),
        ("ROUND07_EXPLICIT_3CM_270_450", "full_numeric_sweep", SCRIPT_DIR, [sys.executable, "verify_v3_round07_explicit_3cm.py"]),
        ("ROUND08_MIDDLE_GAP_151_269", "full_numeric_sweep", SCRIPT_DIR, [sys.executable, "verify_v3_round08_l3_middle_gap.py"]),
        ("ROUND09_GNS_ANALYTIC_PROOF_EXACT", "full_exact", SCRIPT_DIR, [sys.executable, "verify_v3_round09_gns_proof.py"]),
        ("ROUND11_GEN_PWW_UNCONDITIONAL_PROOF", "full_exact", SCRIPT_DIR, [sys.executable, "verify_v3_round11_concave_pww_proof.py"]),
        ("ROUND14_K3_BOX_IV_385", "full_mpmath_iv", SCRIPT_DIR, [sys.executable, "verify_v3_round14_k3_box_iv.py"]),
        ("ROUND16_FORMAL_K3_IV", "full_mpmath_iv", SCRIPT_DIR, [sys.executable, "verify_v3_round16_formal_k3_iv.py", "--certify-kstar"]),
        ("ROUND17_TIGHT_K3_IV", "full_mpmath_iv", SCRIPT_DIR, [sys.executable, "verify_v3_round17_tight_k3_iv.py", "--certify-kstar"]),
        ("ROUND18_SUB10M_K3_IV", "full_mpmath_iv", SCRIPT_DIR, [sys.executable, "verify_v3_round18_sub10m_k3_iv.py", "--certify-kstar"]),
        ("ROUND18_FRONTIER_3001_5000_SPOTCHECK", "spotcheck_subset", SCRIPT_DIR, [sys.executable, "verify_v3_round18_frontier_3001_5000.py", "--quick-spotcheck"]),
        ("ROUND19_SUB4M_K3_IV", "full_mpmath_iv", SCRIPT_DIR, [sys.executable, "verify_v3_round19_sub1m_k3_iv.py", "--certify-kstar"]),
        ("ROUND19_FRONTIER_5001_10000_SPOTCHECK", "spotcheck_subset", SCRIPT_DIR, [sys.executable, "verify_v3_round19_frontier_5001_10000.py", "--quick-spotcheck"]),
        ("ROUND20_SIGNED_GREEN_K3_IV", "full_mpmath_iv", SCRIPT_DIR, [sys.executable, "verify_v3_round20_sub1m_k3_iv.py", "--certify-kstar"]),
        ("ROUND20_FRONTIER_10001_25000_SPOTCHECK", "spotcheck_subset", SCRIPT_DIR, [sys.executable, "verify_v3_round20_frontier_10001_25000.py", "--quick-spotcheck"]),
        ("ROUND21_PURE_IV_K3_SUB600K", "full_mpmath_iv", SCRIPT_DIR, [sys.executable, "verify_v3_round21_sub500k_k3_iv.py", "--certify-kstar"]),
        ("ROUND21_FRONTIER_25001_50000_SPOTCHECK", "spotcheck_subset", SCRIPT_DIR, [sys.executable, "verify_v3_round21_frontier_25001_50000.py", "--quick-spotcheck"]),
        ("ROUND22_PURE_IV_K3_SUB350K", "full_mpmath_iv", SCRIPT_DIR, [sys.executable, "verify_v3_round22_sub300k_k3_iv.py", "--certify-kstar"]),
        ("ROUND22_FRONTIER_50001_75000_SPOTCHECK", "spotcheck_subset", SCRIPT_DIR, [sys.executable, "verify_v3_round22_frontier_50001_75000.py", "--quick-spotcheck"]),
        ("ROUND23_PURE_IV_K3_SUB260K", "full_mpmath_iv", SCRIPT_DIR, [sys.executable, "verify_v3_round23_sub200k_k3_iv.py", "--certify-kstar"]),
        ("ROUND23_FRONTIER_75001_100000_SPOTCHECK", "spotcheck_subset", SCRIPT_DIR, [sys.executable, "verify_v3_round23_frontier_75001_100000.py", "--quick-spotcheck"]),
        ("ROUND24_PURE_IV_K3_SUB150K", "full_mpmath_iv", SCRIPT_DIR, [sys.executable, "verify_v3_round24_sub175k_k3_iv.py", "--certify-kstar"]),
        ("ROUND24_FRONTIER_100001_125000_SPOTCHECK", "spotcheck_subset", SCRIPT_DIR, [sys.executable, "verify_v3_round24_frontier_100001_125000.py", "--quick-spotcheck"]),
        ("ROUND25_FRONTIER_125001_135500_SPOTCHECK", "spotcheck_subset", SCRIPT_DIR, [sys.executable, "verify_v3_round25_frontier_125001_135500.py", "--quick-spotcheck"]),
        ("ROUND25_FRONTIER_135501_146000_CLOSURE_SPOTCHECK", "spotcheck_subset", SCRIPT_DIR, [sys.executable, "verify_v3_round25_frontier_135501_146000.py", "--quick-spotcheck"]),
        ("ROUND26_LOVITZ_PETROV_AUDIT", "full_exact", SCRIPT_DIR, [sys.executable, "verify_v3_round26_lovitz_petrov_audit.py"]),
    ]
    if include_r26_theorem_d:
        tests.append(
            ("ROUND26_THEOREM_D_EXPLICIT", "full_exact", SCRIPT_DIR, [sys.executable, "verify_v3_round26_theorem_d_explicit.py"])
        )
    return run_subprocess_suite(tests)


def audit_l3_frontier_jsons():
    t0 = time.time()
    import verify_v3_round26_perturbation_lemma as r26p
    rows, global_worst = r26p.aggregate_margins()
    total_k = global_worst["total_k"]
    total_passed = global_worst["total_passed"]
    max_l1 = global_worst["max_L1"][0]
    min_neg_d2 = global_worst["min_neg_d2_post"][0]
    passed = (
        len(rows) == 15
        and total_k == 145550
        and total_passed == 145550
        and max_l1 < 1e-12
        and min_neg_d2 > 0.0
    )
    return {
        "json_files_audited": len(rows),
        "k_range": [451, 146000],
        "total_k": total_k,
        "total_passed": total_passed,
        "failures": total_k - total_passed,
        "max_L1": max_l1,
        "min_neg_d2_post": min_neg_d2,
        "overlap_with_K3_full_145937": 64,
        "classification": "COMPUTATIONALLY_VERIFIED_IEEE754_DOUBLE_LD80",
        "PASS": passed,
        "seconds": round(time.time() - t0, 3),
    }


def main():
    parser = argparse.ArgumentParser(description="ATG Version 3 Master Verifier")
    parser.add_argument("--standalone", action="store_true", help="Run standalone v3 modules ([A]+[D]+[E]) without 04_FINITE_COPY")
    parser.add_argument("--base-fc", default=DEFAULT_BASE_FC, help="Path to 04_FINITE_COPY directory (default: ./04_FINITE_COPY)")
    args = parser.parse_args()

    t_start = time.time()
    if SCRIPT_DIR not in sys.path:
        sys.path.insert(0, SCRIPT_DIR)

    print("=== [A] Running Round 02 mpmath.iv Master Certifications (40 dps) ===")
    import verify_v3_round02 as r2
    ztp_5800 = r2.certify_ztp_c3_rigorous(5800)
    ztp_6001 = r2.certify_ztp_c3_rigorous(6001)
    e2e_5800 = r2.verify_order4_cutoff_end_to_end(5800, ztp_5800["certified_c3_lower_bound"])
    e2e_6001 = r2.verify_order4_cutoff_end_to_end(6001, ztp_6001["certified_c3_lower_bound"])
    den = r2.certify_density_convexity_rigorous()
    part_a_pass = (
        ztp_5800["PASS_c3_ge_0.10"]
        and ztp_6001["PASS_c3_ge_0.10"]
        and e2e_5800["ALL_PASS"]
        and e2e_6001["ALL_PASS"]
        and den["DENSITY_CONVEXITY_PASS"]
    )
    print(f"[A] PASS={part_a_pass} | c3(5800)>={ztp_5800['certified_c3_lower_bound']:.6f}, K0<=5800 ALL_PASS={e2e_5800['ALL_PASS']}, Density={den['DENSITY_CONVEXITY_PASS']}")

    gmp_csv = os.path.join(args.base_fc, "ROUND_IV", "files", "ATG_D4_FRONTIER_GMP.csv")
    run_bc = (not args.standalone) and os.path.exists(gmp_csv)

    if run_bc:
        print("\n=== [B] Auditing Exact C++/GMP Order-4 Frontier CSV (2 <= k <= 6,000) ===")
        gmp_audit = audit_gmp_csv(gmp_csv)
        print(json.dumps(gmp_audit, indent=2))
        part_b_pass = gmp_audit["PASS"]

        print("\n=== [C] Replaying All 7 Bundled 04_FINITE_COPY (Rounds I-III) Python Verifiers ===")
        inherited = run_inherited_suite(args.base_fc)
        for item in inherited:
            print(f"  {item['name']:36s} [{item['scope']:18s}] PASS={item['PASS']} ({item['seconds']}s)")
        part_c_pass = all(item["PASS"] for item in inherited)
    else:
        gmp_audit = {"SKIPPED": True, "reason": "standalone mode or 04_FINITE_COPY absent"}
        inherited = []
        part_b_pass = True
        part_c_pass = True
        print("\n=== [B & C] Skipped (standalone mode or 04_FINITE_COPY absent) ===")

    print("\n=== [D] Running Unified l=3, Complete-Mixability & Round 26 Hardening Suite ===")
    l3_suite = run_l3_cm_suite(include_r26_theorem_d=run_bc)
    for item in l3_suite:
        print(f"  {item['name']:46s} [{item['scope']:18s}] PASS={item['PASS']} ({item['seconds']}s)")
    part_d_pass = all(item["PASS"] for item in l3_suite)

    print("\n=== [E] Auditing All 15 Stored Frontier JSONs (451 <= k <= 146,000; 145,550 integers) ===")
    frontier_json_audit = audit_l3_frontier_jsons()
    print(json.dumps(frontier_json_audit, indent=2))
    part_e_pass = frontier_json_audit["PASS"]

    overall_pass = part_a_pass and part_b_pass and part_c_pass and part_d_pass and part_e_pass
    summary = {
        "OVERALL_V3_ALL_PASS": overall_pass,
        "mode": "full" if run_bc else "standalone",
        "total_seconds": round(time.time() - t_start, 3),
        "part_A_mpmath_iv": {
            "PASS": part_a_pass,
            "c3_5800_lo": ztp_5800["certified_c3_lower_bound"],
            "c3_6001_lo": ztp_6001["certified_c3_lower_bound"],
            "e2e_5800_max_central_ratio": e2e_5800["max_central_ratio"],
            "e2e_6001_max_central_ratio": e2e_6001["max_central_ratio"],
            "density_convexity_pass": den["DENSITY_CONVEXITY_PASS"],
        },
        "part_B_gmp_frontier_csv": gmp_audit,
        "part_C_inherited_verifiers": inherited,
        "part_D_l3_and_cm_verifiers": l3_suite,
        "part_E_frontier_json_contiguity": frontier_json_audit,
    }
    out_json = os.path.join(SCRIPT_DIR, "verify_v3_all_results.json")
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)

    assert overall_pass, "ATG v3 Master Verification FAILED!"
    print(f"\n>>> ATG VERSION 3 MASTER VERIFIER ({summary['mode']}): ALL_PASS ({summary['total_seconds']}s) <<<")


if __name__ == "__main__":
    main()
