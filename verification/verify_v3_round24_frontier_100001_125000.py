#!/usr/bin/env python3
"""
ATG Version 3 — Round 24 (Arm B): Extended Contiguous Zero-Gap Frontier for l = 3
Verifies ALL 25,000 consecutive integers 100,001 <= k <= 125,000 using the
Round 12/13/15/18/19/20/21/22 Step 1.5 far-tail opposite-tail pre-peeling Zero-LP
3-copy certificate builder.

Extends the 100% contiguous zero-gap verified l = 3 frontier from:
  4 <= k <= 100,000 (99,997/99,997)
to:
  4 <= k <= 125,000 (124,997/124,997)

Performance & rigor architecture (Round 23):
  - Self-contained runtime-compiled C (-O3 -march=native -ffp-contract=off -shared -fPIC -lm):
      1. Banded exact float64 occupancy DP with restrict pointers (active band p >= 1e-60,
         cross-checked against 1e-300 at k = 112,500 and k = 125,000).
      2. Preserves Round 22 exact 2-point width==1 base-case fix in
         decompose_concave_core_3cm (both double and long double paths).
      3. Two-pass config evaluation: Pass 1 runs double fast-path across all configs
         (s15=True first, with Round 22 top-hit config (0.80, 0.75, 0.95) promoted to slot 4);
         Pass 2 runs 80-bit long double ONLY on candidates that reached Step 4/5/6 if Pass 1
         did not certify.
      4. Independent per-triple assertion & marginal-L1 verifier (< 1e-12).
  - Exact n = floor(ln 3 / ln(k/(k-1))) verified via 80-digit Decimal ln() with
    1e-40 margin and exact arbitrary-precision integer-power fallback.
  - Cross-checked against Round 23 certified output at k = 100,000.
  - Multiprocessing across 2 CPU cores.
"""
import argparse
import ctypes
import importlib.util
import json
import math
import multiprocessing as mp
import os
import subprocess
import time
from collections import defaultdict
from decimal import Decimal, localcontext

# ---------------------------------------------------------------------------
# Exact config table (Round 21 including Stage 7, reordered: s15=True first)
# ---------------------------------------------------------------------------
KERNEL_QUADRATIC = 0
KERNEL_QUARTIC = 1
KERNEL_SIN4 = 2

_KERNEL_NAMES = {
    KERNEL_QUADRATIC: "quadratic",
    KERNEL_QUARTIC: "quartic",
    KERNEL_SIN4: "sin4",
}


def _build_configs():
    """Return configs with Round 21 top-6 first, all s15=True (incl. Stage 7) before s15=False."""
    configs_s15 = []
    configs_no15 = []

    # Stage 1: Primary grid (12 configs; idx 0 is the single primary fixed config;
    # top-6 from Round 21 occupy indices 0..5).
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
        configs_s15.append({
            "use_step15": int(use_15),
            "kernel": KERNEL_QUADRATIC,
            "sk_scale": 0.999,
            "s2_scale": 0.999,
            "alpha": alpha,
            "cap_frac": cap_frac,
            "h2_frac": h2_frac,
            "used_primary_fixed": (idx == 0),
            "label": f"s15={use_15},a={alpha:.2f},c={cap_frac:.2f},h2={h2_frac:.2f}",
        })
        if idx == 3:
            configs_s15.append({
                "use_step15": 1,
                "kernel": KERNEL_QUADRATIC,
                "sk_scale": 0.999,
                "s2_scale": 0.999,
                "alpha": 0.80,
                "cap_frac": 0.75,
                "h2_frac": 0.95,
                "used_primary_fixed": False,
                "label": "s15=True,ker=quadratic,sk=0.999,a=0.80,c=0.75,h2=0.95",
            })

    # Stage 3 + Stage 4 (Round 19 additions)
    stage3_grid = [
        (True, KERNEL_QUADRATIC, 0.999, 0.70, 0.90, 0.50),
        (True, KERNEL_QUADRATIC, 0.999, 0.85, 0.65, 0.75),
        (True, KERNEL_QUADRATIC, 0.999, 0.85, 0.60, 0.75),
        (True, KERNEL_QUADRATIC, 0.999, 0.80, 0.60, 0.75),
        (True, KERNEL_QUADRATIC, 0.999, 0.95, 0.30, 0.95),
        (True, KERNEL_QUADRATIC, 0.999, 0.95, 0.05, 0.95),
        (True, KERNEL_QUARTIC,   0.999, 0.95, 0.95, 0.40),
        (True, KERNEL_QUARTIC,   0.999, 0.90, 0.50, 0.75),
        (False, KERNEL_QUADRATIC, 0.900, 0.75, 0.70, 0.00),
        (True, KERNEL_SIN4,      0.990, 0.95, 0.30, 0.95),
        (True, KERNEL_QUADRATIC, 0.999, 0.90, 0.30, 0.90),
        (True, KERNEL_QUADRATIC, 0.999, 0.95, 0.15, 0.95),
        (True, KERNEL_QUARTIC,   0.999, 0.95, 0.30, 0.95),
        (True, KERNEL_SIN4,      0.990, 0.90, 0.50, 0.85),
        (True, KERNEL_QUADRATIC, 0.999, 0.65, 0.90, 0.50),
        (True, KERNEL_QUADRATIC, 0.999, 0.65, 0.85, 0.50),
        (True, KERNEL_QUADRATIC, 0.999, 0.65, 0.80, 0.55),
        (True, KERNEL_QUADRATIC, 0.999, 0.60, 0.90, 0.50),
        (True, KERNEL_QUADRATIC, 0.999, 0.60, 0.85, 0.55),
        (True, KERNEL_QUADRATIC, 0.999, 0.90, 0.85, 0.50),
    ]
    for use_15, kernel, sk_scale, alpha, cap_frac, h2_frac in stage3_grid:
        kname = _KERNEL_NAMES[kernel]
        entry = {
            "use_step15": int(use_15),
            "kernel": kernel,
            "sk_scale": sk_scale,
            "s2_scale": sk_scale,
            "alpha": alpha,
            "cap_frac": cap_frac,
            "h2_frac": h2_frac,
            "used_primary_fixed": False,
            "label": (
                f"s15={use_15},ker={kname},sk={sk_scale:.3f},"
                f"a={alpha:.2f},c={cap_frac:.2f},h2={h2_frac:.2f}"
            ),
        }
        (configs_s15 if use_15 else configs_no15).append(entry)

    # Stage 5: Round 20 extended fallback grid
    stage5_grid = [
        (True, KERNEL_QUADRATIC, 0.999, 0.60, 0.80, 0.55),
        (True, KERNEL_QUADRATIC, 0.999, 0.60, 0.90, 0.60),
        (True, KERNEL_QUADRATIC, 0.999, 0.58, 0.90, 0.50),
        (True, KERNEL_QUADRATIC, 0.999, 0.55, 0.90, 0.55),
        (True, KERNEL_QUADRATIC, 0.999, 0.70, 0.75, 0.75),
        (True, KERNEL_QUADRATIC, 0.999, 0.75, 0.70, 0.80),
        (True, KERNEL_QUADRATIC, 0.999, 0.85, 0.55, 0.85),
        (True, KERNEL_QUADRATIC, 0.999, 0.90, 0.40, 0.90),
        (True, KERNEL_QUADRATIC, 0.999, 0.92, 0.25, 0.95),
        (True, KERNEL_QUADRATIC, 0.999, 0.97, 0.15, 0.95),
        (True, KERNEL_QUADRATIC, 0.999, 0.98, 0.05, 0.95),
        (True, KERNEL_QUADRATIC, 0.999, 1.00, 0.15, 0.95),
        (True, KERNEL_QUARTIC,   0.999, 0.85, 0.60, 0.75),
        (True, KERNEL_QUARTIC,   0.999, 0.80, 0.70, 0.70),
        (True, KERNEL_QUARTIC,   0.999, 0.75, 0.80, 0.60),
        (True, KERNEL_QUARTIC,   0.999, 0.95, 0.15, 0.95),
        (True, KERNEL_SIN4,      0.995, 0.90, 0.40, 0.90),
        (True, KERNEL_SIN4,      0.995, 0.85, 0.55, 0.80),
        (True, KERNEL_SIN4,      0.990, 0.95, 0.15, 0.95),
        (True, KERNEL_QUADRATIC, 0.995, 0.90, 0.30, 0.92),
        (True, KERNEL_QUADRATIC, 0.995, 0.65, 0.90, 0.55),
        (True, KERNEL_QUADRATIC, 0.990, 0.75, 0.85, 0.60),
        (True, KERNEL_QUADRATIC, 0.990, 0.85, 0.65, 0.75),
        (True, KERNEL_QUADRATIC, 0.990, 0.95, 0.20, 0.95),
    ]
    for use_15, kernel, sk_scale, alpha, cap_frac, h2_frac in stage5_grid:
        kname = _KERNEL_NAMES[kernel]
        configs_s15.append({
            "use_step15": int(use_15),
            "kernel": kernel,
            "sk_scale": sk_scale,
            "s2_scale": sk_scale,
            "alpha": alpha,
            "cap_frac": cap_frac,
            "h2_frac": h2_frac,
            "used_primary_fixed": False,
            "label": (
                f"s15={use_15},ker={kname},sk={sk_scale:.3f},"
                f"a={alpha:.2f},c={cap_frac:.2f},h2={h2_frac:.2f}"
            ),
        })

    # Stage 6: Round 20 ultra-tight boundary configs
    stage6_grid = [
        (True, KERNEL_QUADRATIC, 0.990, 0.90, 0.85, 0.70),
        (True, KERNEL_QUADRATIC, 0.990, 0.70, 0.85, 0.70),
        (True, KERNEL_QUADRATIC, 0.990, 0.90, 0.85, 0.50),
        (True, KERNEL_QUADRATIC, 0.990, 0.75, 0.95, 0.50),
        (True, KERNEL_QUADRATIC, 0.999, 0.85, 0.75, 0.70),
        (True, KERNEL_QUADRATIC, 0.990, 0.90, 0.85, 0.85),
        (True, KERNEL_QUADRATIC, 0.999, 0.90, 0.75, 0.85),
        (True, KERNEL_QUADRATIC, 0.999, 1.00, 0.95, 0.50),
        (True, KERNEL_QUARTIC,   0.990, 0.95, 0.45, 0.85),
        (True, KERNEL_QUADRATIC, 0.990, 0.90, 0.45, 0.95),
        (True, KERNEL_QUADRATIC, 0.999, 0.85, 0.05, 0.95),
        (True, KERNEL_QUADRATIC, 0.990, 0.85, 0.75, 0.85),
        (True, KERNEL_QUADRATIC, 0.999, 0.95, 0.75, 0.85),
        (True, KERNEL_QUADRATIC, 0.990, 0.75, 0.75, 0.85),
        (True, KERNEL_QUADRATIC, 0.999, 0.93, 0.01, 0.95),
    ]
    for use_15, kernel, sk_scale, alpha, cap_frac, h2_frac in stage6_grid:
        kname = _KERNEL_NAMES[kernel]
        configs_s15.append({
            "use_step15": int(use_15),
            "kernel": kernel,
            "sk_scale": sk_scale,
            "s2_scale": sk_scale,
            "alpha": alpha,
            "cap_frac": cap_frac,
            "h2_frac": h2_frac,
            "used_primary_fixed": False,
            "label": (
                f"s15={use_15},ker={kname},sk={sk_scale:.3f},"
                f"a={alpha:.2f},c={cap_frac:.2f},h2={h2_frac:.2f}"
            ),
        })

    # Stage 7: Round 21 ultra-tight boundary configs (24 configs, directly in main table)
    stage7_grid = [
        (True, KERNEL_QUADRATIC, 0.990, 0.80, 0.85, 0.70),
        (True, KERNEL_QUADRATIC, 0.985, 0.90, 0.85, 0.85),
        (True, KERNEL_QUADRATIC, 0.985, 0.95, 0.85, 0.70),
        (True, KERNEL_QUADRATIC, 0.990, 0.70, 0.85, 0.85),
        (True, KERNEL_QUADRATIC, 0.990, 0.80, 0.85, 0.85),
        (True, KERNEL_QUADRATIC, 0.985, 0.90, 0.85, 0.70),
        (True, KERNEL_QUADRATIC, 0.985, 0.95, 0.95, 0.50),
        (True, KERNEL_QUADRATIC, 0.980, 0.85, 0.95, 0.50),
        (True, KERNEL_QUADRATIC, 0.980, 0.85, 0.95, 0.85),
        (True, KERNEL_QUADRATIC, 0.980, 0.90, 0.85, 0.85),
        (True, KERNEL_QUADRATIC, 0.985, 0.90, 0.75, 0.85),
        (True, KERNEL_QUADRATIC, 0.985, 0.90, 0.85, 0.95),
        (True, KERNEL_QUADRATIC, 0.985, 0.90, 0.95, 0.85),
        (True, KERNEL_QUADRATIC, 0.985, 0.92, 0.85, 0.95),
        (True, KERNEL_QUADRATIC, 0.990, 0.80, 0.85, 0.50),
        (True, KERNEL_QUADRATIC, 0.990, 0.80, 0.85, 0.95),
        (True, KERNEL_QUADRATIC, 0.990, 0.80, 0.95, 0.70),
        (True, KERNEL_QUADRATIC, 0.990, 0.90, 0.85, 0.80),
        (True, KERNEL_QUADRATIC, 0.990, 0.92, 0.85, 0.70),
        (True, KERNEL_QUADRATIC, 0.990, 0.95, 0.85, 0.70),
        (True, KERNEL_QUADRATIC, 0.990, 0.95, 0.85, 0.95),
        (True, KERNEL_QUADRATIC, 0.990, 1.00, 0.95, 0.50),
        (True, KERNEL_QUARTIC,   0.980, 0.95, 0.45, 0.85),
        (True, KERNEL_QUARTIC,   0.990, 0.80, 0.85, 0.50),
    ]
    for use_15, kernel, sk_scale, alpha, cap_frac, h2_frac in stage7_grid:
        kname = _KERNEL_NAMES[kernel]
        configs_s15.append({
            "use_step15": int(use_15),
            "kernel": kernel,
            "sk_scale": sk_scale,
            "s2_scale": sk_scale,
            "alpha": alpha,
            "cap_frac": cap_frac,
            "h2_frac": h2_frac,
            "used_primary_fixed": False,
            "label": (
                f"s15={use_15},ker={kname},sk={sk_scale:.3f},"
                f"a={alpha:.2f},c={cap_frac:.2f},h2={h2_frac:.2f}"
            ),
        })

    # Stage 8: Round 23 ultra-tight boundary configs (certified k = 82,186 in pure double)
    stage8_grid = [
        (True, KERNEL_QUADRATIC, 0.985, 0.97, 0.90, 0.70),
        (True, KERNEL_QUADRATIC, 0.985, 0.95, 0.90, 0.80),
        (True, KERNEL_QUADRATIC, 0.985, 0.95, 0.95, 0.70),
        (True, KERNEL_QUADRATIC, 0.985, 0.93, 0.95, 0.70),
        (True, KERNEL_QUADRATIC, 0.985, 0.93, 0.95, 0.60),
    ]
    for use_15, kernel, sk_scale, alpha, cap_frac, h2_frac in stage8_grid:
        kname = _KERNEL_NAMES[kernel]
        configs_s15.append({
            "use_step15": int(use_15),
            "kernel": kernel,
            "sk_scale": sk_scale,
            "s2_scale": sk_scale,
            "alpha": alpha,
            "cap_frac": cap_frac,
            "h2_frac": h2_frac,
            "used_primary_fixed": False,
            "label": (
                f"s15={use_15},ker={kname},sk={sk_scale:.3f},"
                f"a={alpha:.2f},c={cap_frac:.2f},h2={h2_frac:.2f}"
            ),
        })

    # Stage 2: Pure Round 11 quadratic kernel without Step 1.5 (placed last since 0 hits in R21)
    for alpha in [0.80, 0.85, 0.75, 0.90, 0.70]:
        for cap_frac in [0.75, 0.78, 0.82, 0.85, 0.72, 0.90]:
            configs_no15.append({
                "use_step15": 0,
                "kernel": KERNEL_QUADRATIC,
                "sk_scale": 0.999,
                "s2_scale": 0.999,
                "alpha": alpha,
                "cap_frac": cap_frac,
                "h2_frac": 0.0,
                "used_primary_fixed": False,
                "label": f"s15=False,a={alpha:.2f},c={cap_frac:.2f},h2=0.00",
            })

    # Round 23 hit-count table for config promotion (primary fixed stays at idx 0)
    r23_hits = {'s15=True,a=0.75,c=0.90,h2=0.50': 10687, 's15=True,a=0.75,c=0.90,h2=0.55': 4588, 's15=True,ker=quadratic,sk=0.999,a=0.80,c=0.75,h2=0.95': 2779, 's15=True,a=0.80,c=0.90,h2=0.50': 2139, 's15=True,a=0.70,c=0.85,h2=0.45': 1831, 's15=True,a=0.75,c=0.85,h2=0.65': 522, 's15=True,a=0.80,c=0.94,h2=0.55': 224, 's15=True,a=0.85,c=0.75,h2=0.65': 163, 's15=True,ker=quadratic,sk=0.999,a=0.75,c=0.70,h2=0.80': 148, 's15=True,a=0.80,c=0.78,h2=0.55': 138, 's15=True,a=0.75,c=0.94,h2=0.55': 131, 's15=True,ker=quadratic,sk=0.990,a=0.80,c=0.85,h2=0.95': 116, 's15=True,ker=quadratic,sk=0.999,a=0.60,c=0.90,h2=0.50': 114, 's15=True,ker=quadratic,sk=0.999,a=0.70,c=0.75,h2=0.75': 108, 's15=True,a=0.70,c=0.80,h2=0.60': 108, 's15=True,ker=quadratic,sk=0.999,a=0.70,c=0.90,h2=0.50': 77, 's15=True,a=0.85,c=0.78,h2=0.55': 76, 's15=True,ker=quadratic,sk=0.980,a=0.85,c=0.95,h2=0.85': 71, 's15=True,a=0.65,c=0.90,h2=0.55': 70, 's15=True,ker=quadratic,sk=0.990,a=0.90,c=0.85,h2=0.85': 63, 's15=True,ker=quartic,sk=0.999,a=0.95,c=0.95,h2=0.40': 55, 's15=True,ker=quadratic,sk=0.999,a=0.85,c=0.55,h2=0.85': 55, 's15=True,ker=quadratic,sk=0.990,a=0.95,c=0.85,h2=0.95': 54, 's15=True,ker=quadratic,sk=0.999,a=0.95,c=0.30,h2=0.95': 50, 's15=True,ker=quadratic,sk=0.990,a=0.75,c=0.85,h2=0.60': 39, 's15=True,ker=quartic,sk=0.999,a=0.85,c=0.60,h2=0.75': 38, 's15=True,ker=quadratic,sk=0.999,a=0.60,c=0.90,h2=0.60': 36, 's15=True,ker=quadratic,sk=0.985,a=0.90,c=0.85,h2=0.70': 31, 's15=True,ker=quadratic,sk=0.990,a=0.80,c=0.85,h2=0.85': 29, 's15=True,ker=quadratic,sk=0.999,a=0.85,c=0.65,h2=0.75': 28, 's15=True,ker=quadratic,sk=0.999,a=0.90,c=0.85,h2=0.50': 27, 's15=True,ker=quadratic,sk=0.999,a=0.95,c=0.05,h2=0.95': 26, 's15=True,ker=quadratic,sk=0.999,a=0.60,c=0.85,h2=0.55': 26, 's15=True,ker=quadratic,sk=0.999,a=0.65,c=0.90,h2=0.50': 26, 's15=True,ker=quadratic,sk=0.999,a=0.95,c=0.15,h2=0.95': 23, 's15=True,ker=quadratic,sk=0.985,a=0.95,c=0.85,h2=0.70': 20, 's15=True,ker=quadratic,sk=0.999,a=0.85,c=0.60,h2=0.75': 20, 's15=True,ker=quadratic,sk=0.990,a=0.70,c=0.85,h2=0.70': 18, 's15=True,ker=quadratic,sk=0.990,a=0.75,c=0.75,h2=0.85': 18, 's15=True,ker=quadratic,sk=0.985,a=0.90,c=0.85,h2=0.85': 17, 's15=True,ker=quadratic,sk=0.995,a=0.65,c=0.90,h2=0.55': 16, 's15=True,ker=quartic,sk=0.999,a=0.75,c=0.80,h2=0.60': 16, 's15=True,ker=quadratic,sk=0.980,a=0.90,c=0.85,h2=0.85': 15, 's15=True,ker=quartic,sk=0.999,a=0.90,c=0.50,h2=0.75': 14, 's15=True,ker=quadratic,sk=0.990,a=0.85,c=0.65,h2=0.75': 10, 's15=True,ker=quadratic,sk=0.999,a=0.80,c=0.60,h2=0.75': 9, 's15=True,ker=quadratic,sk=0.999,a=0.90,c=0.75,h2=0.85': 9, 's15=True,ker=quadratic,sk=0.990,a=0.80,c=0.85,h2=0.70': 9, 's15=True,ker=quadratic,sk=0.999,a=0.85,c=0.75,h2=0.70': 9, 's15=True,ker=quadratic,sk=0.999,a=0.90,c=0.30,h2=0.90': 9, 's15=True,ker=quadratic,sk=0.990,a=0.70,c=0.85,h2=0.85': 7, 's15=True,ker=quartic,sk=0.999,a=0.80,c=0.70,h2=0.70': 7, 's15=True,ker=quartic,sk=0.999,a=0.95,c=0.30,h2=0.95': 6, 's15=True,ker=quadratic,sk=0.999,a=0.95,c=0.75,h2=0.85': 6, 's15=True,ker=quadratic,sk=0.990,a=0.75,c=0.95,h2=0.50': 6, 's15=True,ker=quadratic,sk=0.985,a=0.95,c=0.95,h2=0.50': 5, 's15=True,ker=quadratic,sk=0.999,a=0.97,c=0.15,h2=0.95': 5, 's15=True,ker=quadratic,sk=0.999,a=0.93,c=0.01,h2=0.95': 5, 's15=True,ker=quadratic,sk=0.985,a=0.90,c=0.75,h2=0.85': 4, 's15=True,ker=quadratic,sk=0.985,a=0.90,c=0.85,h2=0.95': 4, 's15=True,ker=quadratic,sk=0.985,a=0.92,c=0.85,h2=0.95': 4, 's15=True,ker=quartic,sk=0.999,a=0.95,c=0.15,h2=0.95': 4, 's15=True,ker=quadratic,sk=0.990,a=0.90,c=0.45,h2=0.95': 4, 's15=True,ker=quartic,sk=0.990,a=0.80,c=0.85,h2=0.50': 3, 's15=True,ker=quadratic,sk=0.990,a=0.80,c=0.85,h2=0.50': 3, 's15=True,ker=quadratic,sk=0.999,a=0.65,c=0.85,h2=0.50': 3, 's15=True,ker=quadratic,sk=0.990,a=0.90,c=0.85,h2=0.70': 3, 's15=True,ker=quadratic,sk=0.999,a=1.00,c=0.95,h2=0.50': 3, 's15=True,ker=quadratic,sk=0.985,a=0.90,c=0.95,h2=0.85': 2, 's15=True,ker=quadratic,sk=0.999,a=0.92,c=0.25,h2=0.95': 2, 's15=True,ker=quadratic,sk=0.990,a=0.90,c=0.85,h2=0.50': 2, 's15=True,ker=quadratic,sk=0.990,a=0.90,c=0.85,h2=0.80': 2, 's15=True,ker=quadratic,sk=0.999,a=0.85,c=0.05,h2=0.95': 1, 's15=True,ker=quadratic,sk=0.999,a=0.58,c=0.90,h2=0.50': 1, 's15=True,ker=quadratic,sk=0.999,a=0.90,c=0.40,h2=0.90': 1, 's15=True,ker=quartic,sk=0.980,a=0.95,c=0.45,h2=0.85': 1, 's15=True,ker=quadratic,sk=0.985,a=0.97,c=0.90,h2=0.70': 1}
    configs_s15.sort(key=lambda c: (0 if c['used_primary_fixed'] else 1, -r23_hits.get(c['label'], 0)))
    return configs_s15 + configs_no15


CONFIGS = _build_configs()


# ---------------------------------------------------------------------------
# Self-contained C (-O3 -march=native -ffp-contract=off -shared -fPIC -lm)
# ---------------------------------------------------------------------------
_C_SOURCE = r"""
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

typedef struct {
    int32_t k;
    int32_t n;
    int32_t j0;
    int32_t lo_x;
    int32_t hi_x;
    int32_t N_width;
    int32_t S0;
    int32_t S_loc;
    int32_t min_triple_sum;
    int32_t num_emitted;
    int32_t ok;
    int32_t fail_stage;
    int32_t used_ld_fallback;
    double skirt_mass;
    double outer_tail_mass;
    double step15b_mass;
    double core_mass;
    double min_q_pre_peel;
    double min_q_post_peel;
    double min_neg_d2_pre;
    double min_neg_d2_post;
    double d2_ratio;
    double surplus_q_minus_k;
    double l1_err;
} EvalResult;

typedef struct {
    int32_t cap;
    double *p_orig;
    double *buf_a;
    double *buf_b;
    double *q;
    double *marg_d;
    long double *marg_ld;
    double *s_skirt;
    double *s2_skirt;
    double *vals_trim;
    double *peel_ws;
    int32_t *outer_xs;
    double *A_work;
    double *T_work;
    int32_t *tri_a;
    int32_t *tri_b;
    int32_t *tri_c;
    int32_t *c_list_c;
    int32_t *c_list_y;
    double *c_list_w;
    int32_t *act_c;
    int32_t *act_y;
    double *act_w;
    double *trim_x_w;
    int32_t *trim_x;
} Workspace;

static double g_mean_for_sort = 0.0;

static int cmp_outer_x(const void *pa, const void *pb) {
    int32_t a = *(const int32_t *)pa;
    int32_t b = *(const int32_t *)pb;
    double da = fabs((double)a - g_mean_for_sort);
    double db = fabs((double)b - g_mean_for_sort);
    if (da > db) return -1;
    if (da < db) return 1;
    if (a < b) return -1;
    if (a > b) return 1;
    return 0;
}

Workspace *ws_create(int32_t max_k) {
    Workspace *ws = (Workspace *)calloc(1, sizeof(Workspace));
    if (!ws) return NULL;
    int32_t cap = max_k + 16;
    ws->cap = cap;
    ws->p_orig    = (double *)aligned_alloc(64, (((size_t)cap * sizeof(double) + 63) & ~(size_t)63));
    ws->buf_a     = (double *)aligned_alloc(64, (((size_t)cap * sizeof(double) + 63) & ~(size_t)63));
    ws->buf_b     = (double *)aligned_alloc(64, (((size_t)cap * sizeof(double) + 63) & ~(size_t)63));
    ws->q         = (double *)malloc((size_t)cap * sizeof(double));
    ws->marg_d    = (double *)malloc((size_t)cap * sizeof(double));
    ws->marg_ld   = (long double *)malloc((size_t)cap * sizeof(long double));
    ws->s_skirt   = (double *)malloc((size_t)cap * sizeof(double));
    ws->s2_skirt  = (double *)malloc((size_t)cap * sizeof(double));
    ws->vals_trim = (double *)malloc((size_t)cap * sizeof(double));
    ws->peel_ws   = (double *)malloc((size_t)cap * sizeof(double));
    ws->outer_xs  = (int32_t *)malloc((size_t)cap * sizeof(int32_t));
    ws->A_work    = (double *)malloc((size_t)(cap * 4) * sizeof(double));
    ws->T_work    = (double *)malloc((size_t)(cap * 4) * sizeof(double));
    ws->tri_a     = (int32_t *)malloc((size_t)cap * sizeof(int32_t));
    ws->tri_b     = (int32_t *)malloc((size_t)cap * sizeof(int32_t));
    ws->tri_c     = (int32_t *)malloc((size_t)cap * sizeof(int32_t));
    ws->c_list_c  = (int32_t *)malloc((size_t)cap * sizeof(int32_t));
    ws->c_list_y  = (int32_t *)malloc((size_t)cap * sizeof(int32_t));
    ws->c_list_w  = (double *)malloc((size_t)cap * sizeof(double));
    ws->act_c     = (int32_t *)malloc((size_t)cap * sizeof(int32_t));
    ws->act_y     = (int32_t *)malloc((size_t)cap * sizeof(int32_t));
    ws->act_w     = (double *)malloc((size_t)cap * sizeof(double));
    ws->trim_x    = (int32_t *)malloc((size_t)cap * sizeof(int32_t));
    ws->trim_x_w  = (double *)malloc((size_t)cap * sizeof(double));
    return ws;
}

void ws_free(Workspace *ws) {
    if (!ws) return;
    free(ws->p_orig);
    free(ws->buf_a);
    free(ws->buf_b);
    free(ws->q);
    free(ws->marg_d);
    free(ws->marg_ld);
    free(ws->s_skirt);
    free(ws->s2_skirt);
    free(ws->vals_trim);
    free(ws->peel_ws);
    free(ws->outer_xs);
    free(ws->A_work);
    free(ws->T_work);
    free(ws->tri_a);
    free(ws->tri_b);
    free(ws->tri_c);
    free(ws->c_list_c);
    free(ws->c_list_y);
    free(ws->c_list_w);
    free(ws->act_c);
    free(ws->act_y);
    free(ws->act_w);
    free(ws->trim_x);
    free(ws->trim_x_w);
    free(ws);
}

void occupancy_dp_banded(int32_t k, int32_t n, double thresh,
                         double * restrict p_out,
                         double * restrict buf_a,
                         double * restrict buf_b) {
    double * restrict p = buf_a;
    double * restrict nxt = buf_b;
    const double inv_k = 1.0 / (double)k;
    const double kp1 = (double)k + 1.0;
    int32_t lo = 0, hi = 0;

    p[0] = 1.0;

    for (int32_t step = 1; step <= n; ++step) {
        int32_t nlo = lo;
        int32_t nhi = (hi + 1 < k) ? (hi + 1) : k;
        if (step < nhi) nhi = step;
        if (nlo == 0) {
            nxt[0] = 0.0;
            nlo = 1;
        } else {
            nxt[nlo - 1] = 0.0;
        }
        p[hi + 1] = 0.0;
        if (lo > 0) p[lo - 1] = 0.0;

        for (int32_t j = nlo; j <= nhi; ++j) {
            double j_d = (double)j;
            nxt[j] = (j_d * p[j] + (kp1 - j_d) * p[j - 1]) * inv_k;
        }

        int32_t new_lo = nlo;
        while (new_lo <= nhi && nxt[new_lo] < thresh) {
            nxt[new_lo] = 0.0;
            ++new_lo;
        }
        int32_t new_hi = nhi;
        while (new_hi >= new_lo && nxt[new_hi] < thresh) {
            nxt[new_hi] = 0.0;
            --new_hi;
        }
        lo = new_lo;
        hi = new_hi;

        double * restrict tmp = p;
        p = nxt;
        nxt = tmp;
    }

    memset(p_out, 0, (size_t)(k + 1) * sizeof(double));
    for (int32_t j = lo; j <= hi; ++j) {
        p_out[k - j] = p[j];
    }
}

void compute_dp_and_setup(
    Workspace *ws, int32_t k, int32_t n, double thresh,
    double *out_mean, double *out_sig,
    int32_t *out_m, double *out_w0, double *out_w1,
    int32_t *out_S_target,
    int32_t *out_nz_lo, int32_t *out_nz_hi
) {
    occupancy_dp_banded(k, n, thresh, ws->p_orig, ws->buf_a, ws->buf_b);
    double mean = 0.0;
    int32_t nz_lo = -1, nz_hi = -1;
    for (int32_t x = 0; x <= k; ++x) {
        double px = ws->p_orig[x];
        if (px > 0.0) {
            if (nz_lo < 0) nz_lo = x;
            nz_hi = x;
            mean += (double)x * px;
        }
    }
    double sig = sqrt((double)k * (2.0 - log(3.0)) / 9.0);
    int32_t m = (int32_t)floor(mean);
    double frac = mean - (double)m;
    *out_mean = mean;
    *out_sig = sig;
    *out_m = m;
    *out_w0 = 1.0 - frac;
    *out_w1 = frac;
    int32_t S_target = (int32_t)floor(3.0 * mean);
    if (S_target < k) S_target = k;
    *out_S_target = S_target;
    *out_nz_lo = nz_lo;
    *out_nz_hi = nz_hi;
}

static void compute_peel_weights(double *ws_out, int32_t L, int32_t kernel) {
    double s = 0.0;
    if (kernel == 0) { /* quadratic */
        for (int32_t i = 0; i < L; ++i) {
            double v = (double)(i + 1) * (double)(L - i);
            ws_out[i] = v;
            s += v;
        }
    } else if (kernel == 1) { /* quartic */
        for (int32_t i = 0; i < L; ++i) {
            double t = (double)(i + 1) * (double)(L - i);
            double v = t * t;
            ws_out[i] = v;
            s += v;
        }
    } else { /* sin4 */
        double denom = (double)(L + 1);
        for (int32_t i = 0; i < L; ++i) {
            double sn = sin(M_PI * (double)(i + 1) / denom);
            double sn2 = sn * sn;
            double v = sn2 * sn2;
            ws_out[i] = v;
            s += v;
        }
    }
    double inv_s = 1.0 / s;
    for (int32_t i = 0; i < L; ++i) {
        ws_out[i] *= inv_s;
    }
}

/* ================= DOUBLE FAST-PATH VERIFIER ================= */
typedef struct {
    int32_t k;
    double * restrict marg;
    int32_t min_triple_sum;
    int32_t num_emitted;
    int32_t valid;
} VerifierD;

static inline void emit_triple_d(VerifierD *vf, int32_t a, int32_t b, int32_t c, double w) {
    if (w <= 1e-18) return;
    int32_t t;
    if (a > b) { t = a; a = b; b = t; }
    if (b > c) { t = b; b = c; c = t; }
    if (a > b) { t = a; a = b; b = t; }
    if (a < 0 || c > vf->k || !(a <= b && b <= c)) { vf->valid = 0; return; }
    int32_t s = a + b + c;
    if (s < vf->k || !(w > 0.0)) { vf->valid = 0; return; }
    if (s < vf->min_triple_sum) vf->min_triple_sum = s;
    vf->marg[a] += w;
    vf->marg[b] += w;
    vf->marg[c] += w;
    vf->num_emitted += 1;
}

static inline void emit_convolved_uniform_d(
    VerifierD *vf, int32_t r,
    int32_t z1, int32_t z2, int32_t z3,
    double total_weight
) {
    if (total_weight <= 1e-18) return;
    int32_t n_rows = 2 * r + 1;
    double w_each = total_weight / (9.0 * (double)n_rows);
    if (w_each <= 1e-18) return;

    int32_t shifts[3][3] = {{z1, z2, z3}, {z2, z3, z1}, {z3, z1, z2}};
    for (int sh = 0; sh < 3; ++sh) {
        int32_t s1 = shifts[sh][0];
        int32_t s2 = shifts[sh][1];
        int32_t s3 = shifts[sh][2];
        for (int32_t j = 0; j <= r; ++j) {
            emit_triple_d(vf, j - r + s1, j + s2, r - 2 * j + s3, w_each);
        }
        for (int32_t j = 0; j < r; ++j) {
            emit_triple_d(vf, j + 1 + s1, j - r + s2, r - 1 - 2 * j + s3, w_each);
        }
    }
}

static int decompose_decreasing_3cm_d(
    Workspace *ws, VerifierD *vf,
    const double *A_in, int32_t S, int32_t shift,
    int32_t reflect_mode, int32_t ref_base
) {
    double *A = ws->A_work;
    double *T = ws->T_work;
    int32_t *ta = ws->tri_a;
    int32_t *tb = ws->tri_b;
    int32_t *tc = ws->tri_c;

    memcpy(A, A_in, (size_t)(S + 1) * sizeof(double));
    int32_t cur_S = S;
    int32_t cur_shift = shift;

    while (1) {
        double tot = 0.0;
        for (int32_t i = 0; i <= cur_S; ++i) tot += A[i];
        if (tot <= 1e-16) break;
        if (cur_S == 0) {
            int32_t a = reflect_mode ? (ref_base - cur_shift) : cur_shift;
            emit_triple_d(vf, a, a, a, A[0] / 3.0);
            break;
        }
        if (cur_S == 1) {
            int32_t a = cur_shift, b = cur_shift, c = cur_shift + 1;
            if (reflect_mode) emit_triple_d(vf, ref_base - c, ref_base - b, ref_base - a, A[1]);
            else emit_triple_d(vf, a, b, c, A[1]);
            break;
        }
        if (cur_S == 2) {
            if (reflect_mode) {
                emit_triple_d(vf, ref_base - (cur_shift + 2), ref_base - cur_shift, ref_base - cur_shift, A[2]);
                emit_triple_d(vf, ref_base - (cur_shift + 1), ref_base - (cur_shift + 1), ref_base - cur_shift, A[1] / 2.0);
            } else {
                emit_triple_d(vf, cur_shift, cur_shift, cur_shift + 2, A[2]);
                emit_triple_d(vf, cur_shift, cur_shift + 1, cur_shift + 1, A[1] / 2.0);
            }
            break;
        }

        double C_val = A[0] - 2.0 * A[cur_S] - A[cur_S - 1];
        if (C_val < -1e-13 * tot) return 0;
        if (C_val <= 1e-15 * tot) {
            double b0 = A[cur_S];
            double b1 = A[cur_S - 1];
            if (reflect_mode) {
                emit_triple_d(vf, ref_base - (cur_shift + cur_S), ref_base - cur_shift, ref_base - cur_shift, b0);
                emit_triple_d(vf, ref_base - (cur_shift + cur_S - 1), ref_base - (cur_shift + 1), ref_base - cur_shift, b1);
            } else {
                emit_triple_d(vf, cur_shift, cur_shift, cur_shift + cur_S, b0);
                emit_triple_d(vf, cur_shift, cur_shift + 1, cur_shift + cur_S - 1, b1);
            }
            A[0] -= 2.0 * b0 + b1;
            A[1] -= b1;
            A[cur_S - 1] = 0.0;
            A[cur_S] = 0.0;
            memmove(A, A + 1, (size_t)(cur_S - 2) * sizeof(double));
            cur_shift += 1;
            cur_S -= 3;
            continue;
        }

        int32_t M = -1;
        double thresh_M = 1e-16 * tot;
        for (int32_t i = cur_S; i >= 0; --i) {
            if (A[i] > thresh_M) { M = i; break; }
        }
        if (M <= 0) break;

        memset(T, 0, (size_t)(cur_S + 1) * sizeof(double));
        int32_t cnt = 0;
        if (cur_S < 2 * M) {
            int32_t r = cur_S - M;
            cnt = M - r + 1;
            for (int32_t i = 0; i < cnt; ++i) {
                int32_t a = 0, b = r + i, c = M - i;
                ta[i] = a; tb[i] = b; tc[i] = c;
                T[a] += 1.0; T[b] += 1.0; T[c] += 1.0;
            }
        } else {
            int32_t r = cur_S - 2 * M;
            cnt = M - r + 1;
            for (int32_t i = 0; i < cnt; ++i) {
                int32_t a = r + i, b = M - i, c = M;
                ta[i] = a; tb[i] = b; tc[i] = c;
                T[a] += 1.0; T[b] += 1.0; T[c] += 1.0;
            }
        }

        double C_T = T[0] - 2.0 * T[cur_S] - T[cur_S - 1];
        double b_A = (C_T > 0.0) ? fmin(A[M] / T[M], C_val / C_T) : (A[M] / T[M]);
        if (b_A <= 0.0) return 0;
        for (int32_t i = 0; i < cnt; ++i) {
            if (reflect_mode) {
                emit_triple_d(vf, ref_base - (cur_shift + tc[i]), ref_base - (cur_shift + tb[i]), ref_base - (cur_shift + ta[i]), b_A);
            } else {
                emit_triple_d(vf, cur_shift + ta[i], cur_shift + tb[i], cur_shift + tc[i], b_A);
            }
        }
        double thresh_z = 1e-17 * tot;
        for (int32_t idx = 0; idx <= cur_S; ++idx) {
            A[idx] -= b_A * T[idx];
            if (fabs(A[idx]) < thresh_z) A[idx] = 0.0;
        }
    }
    return 1;
}

static int decompose_concave_core_3cm_d(
    Workspace *ws, VerifierD *vf,
    double *f, int32_t len, int32_t lo_x, int32_t S_core
) {
    int32_t lo = 0, hi = len - 1;
    int32_t S = S_core - 3 * lo_x;
    double *g = ws->buf_b;
    double *g_pad = ws->buf_a;

    while (1) {
        double tot = 0.0;
        for (int32_t i = lo; i <= hi; ++i) tot += f[i];
        if (tot <= 1e-16) break;
        double thresh = 1e-16 * tot;
        while (lo <= hi && f[lo] <= thresh) { f[lo] = 0.0; ++lo; }
        while (hi >= lo && f[hi] <= thresh) { f[hi] = 0.0; --hi; }
        if (lo > hi) break;
        int32_t width = hi - lo;
        if (width == 0) {
            emit_triple_d(vf, lo_x + lo, lo_x + lo, lo_x + lo, f[lo] / 3.0);
            break;
        }
        if (width == 1) {
            int32_t x = lo_x + lo;
            double f0 = f[lo], f1 = f[lo + 1];
            if (f0 >= 2.0 * f1 && 3 * x >= vf->k) {
                emit_triple_d(vf, x, x, x + 1, f1);
                emit_triple_d(vf, x, x, x, (f0 - 2.0 * f1) / 3.0);
            } else if (f1 >= 2.0 * f0 && 3 * (x + 1) >= vf->k) {
                emit_triple_d(vf, x, x + 1, x + 1, f0);
                emit_triple_d(vf, x + 1, x + 1, x + 1, (f1 - 2.0 * f0) / 3.0);
            } else if (2.0 * f0 >= f1 && 2.0 * f1 >= f0 && 3 * x + 1 >= vf->k) {
                emit_triple_d(vf, x, x, x + 1, (2.0 * f0 - f1) / 3.0);
                emit_triple_d(vf, x, x + 1, x + 1, (2.0 * f1 - f0) / 3.0);
            } else {
                int32_t rem_S = S - 3 * lo;
                double tot_loc = f0 + f1;
                if (rem_S == 1) emit_triple_d(vf, x, x, x + 1, tot_loc / 3.0);
                else if (rem_S == 2) emit_triple_d(vf, x, x + 1, x + 1, tot_loc / 3.0);
                else if (rem_S == 0) emit_triple_d(vf, x, x, x, tot_loc / 3.0);
                else emit_triple_d(vf, x + 1, x + 1, x + 1, tot_loc / 3.0);
            }
            break;
        }

        int32_t S_loc = S - 3 * lo;
        if (S_loc < width || S_loc > 2 * width) return 0;

        if (2 * S_loc <= 3 * width) {
            double beta = (2.0 * (double)S_loc) / (3.0 * (double)width * (double)(width + 1));
            double alpha = 1.0 - (double)width * beta;
            g[0] = alpha;
            for (int32_t i = 1; i <= width; ++i) g[i] = beta;
            double k1 = fmin(f[lo] / g[0], f[hi] / g[width]);
            for (int32_t i = 0; i <= width; ++i) g_pad[i] = k1 * g[i];
            for (int32_t i = width + 1; i <= S_loc; ++i) g_pad[i] = 0.0;
            if (!decompose_decreasing_3cm_d(ws, vf, g_pad, S_loc, lo_x + lo, 0, 0)) return 0;
            for (int32_t i = 0; i <= width; ++i) f[lo + i] -= k1 * g[i];
        } else {
            int32_t S_ref = 3 * width - S_loc;
            double beta = (2.0 * (double)S_ref) / (3.0 * (double)width * (double)(width + 1));
            double alpha = 1.0 - (double)width * beta;
            for (int32_t i = 0; i < width; ++i) g[i] = beta;
            g[width] = alpha;
            double k1 = fmin(f[lo] / g[0], f[hi] / g[width]);
            g_pad[0] = k1 * alpha;
            for (int32_t i = 1; i <= width; ++i) g_pad[i] = k1 * beta;
            for (int32_t i = width + 1; i <= S_ref; ++i) g_pad[i] = 0.0;
            int32_t ref_base = lo_x + lo + width;
            if (!decompose_decreasing_3cm_d(ws, vf, g_pad, S_ref, 0, 1, ref_base)) return 0;
            for (int32_t i = 0; i <= width; ++i) f[lo + i] -= k1 * g[i];
        }
    }
    return 1;
}

/* ================= LONG DOUBLE FALLBACK VERIFIER ================= */
typedef struct {
    int32_t k;
    long double *marg;
    int32_t min_triple_sum;
    int32_t num_emitted;
    int32_t valid;
} VerifierLD;

static inline void emit_triple_ld(VerifierLD *vf, int32_t a, int32_t b, int32_t c, double w) {
    if (w <= 1e-18) return;
    int32_t t;
    if (a > b) { t = a; a = b; b = t; }
    if (b > c) { t = b; b = c; c = t; }
    if (a > b) { t = a; a = b; b = t; }
    if (a < 0 || c > vf->k || !(a <= b && b <= c)) { vf->valid = 0; return; }
    int32_t s = a + b + c;
    if (s < vf->k || !(w > 0.0)) { vf->valid = 0; return; }
    if (s < vf->min_triple_sum) vf->min_triple_sum = s;
    long double wl = (long double)w;
    vf->marg[a] += wl;
    vf->marg[b] += wl;
    vf->marg[c] += wl;
    vf->num_emitted += 1;
}

static inline void emit_convolved_uniform_ld(
    VerifierLD *vf, int32_t r,
    int32_t z1, int32_t z2, int32_t z3,
    double total_weight
) {
    if (total_weight <= 1e-18) return;
    int32_t n_rows = 2 * r + 1;
    double w_each = total_weight / (9.0 * (double)n_rows);
    if (w_each <= 1e-18) return;

    int32_t shifts[3][3] = {{z1, z2, z3}, {z2, z3, z1}, {z3, z1, z2}};
    for (int sh = 0; sh < 3; ++sh) {
        int32_t s1 = shifts[sh][0];
        int32_t s2 = shifts[sh][1];
        int32_t s3 = shifts[sh][2];
        for (int32_t j = 0; j <= r; ++j) {
            emit_triple_ld(vf, j - r + s1, j + s2, r - 2 * j + s3, w_each);
        }
        for (int32_t j = 0; j < r; ++j) {
            emit_triple_ld(vf, j + 1 + s1, j - r + s2, r - 1 - 2 * j + s3, w_each);
        }
    }
}

static int decompose_decreasing_3cm_ld(
    Workspace *ws, VerifierLD *vf,
    const long double *A_in, int32_t S, int32_t shift,
    int32_t reflect_mode, int32_t ref_base
) {
    long double *A = (long double *)ws->A_work;
    long double *T = (long double *)ws->T_work;
    int32_t *ta = ws->tri_a;
    int32_t *tb = ws->tri_b;
    int32_t *tc = ws->tri_c;

    memcpy(A, A_in, (size_t)(S + 1) * sizeof(long double));
    int32_t cur_S = S;
    int32_t cur_shift = shift;

    while (1) {
        long double tot = 0.0L;
        for (int32_t i = 0; i <= cur_S; ++i) tot += A[i];
        if (tot <= 1e-16L) break;
        if (cur_S == 0) {
            int32_t a = reflect_mode ? (ref_base - cur_shift) : cur_shift;
            emit_triple_ld(vf, a, a, a, (double)(A[0] / 3.0L));
            break;
        }
        if (cur_S == 1) {
            int32_t a = cur_shift, b = cur_shift, c = cur_shift + 1;
            if (reflect_mode) emit_triple_ld(vf, ref_base - c, ref_base - b, ref_base - a, (double)A[1]);
            else emit_triple_ld(vf, a, b, c, (double)A[1]);
            break;
        }
        if (cur_S == 2) {
            if (reflect_mode) {
                emit_triple_ld(vf, ref_base - (cur_shift + 2), ref_base - cur_shift, ref_base - cur_shift, (double)A[2]);
                emit_triple_ld(vf, ref_base - (cur_shift + 1), ref_base - (cur_shift + 1), ref_base - cur_shift, (double)(A[1] / 2.0L));
            } else {
                emit_triple_ld(vf, cur_shift, cur_shift, cur_shift + 2, (double)A[2]);
                emit_triple_ld(vf, cur_shift, cur_shift + 1, cur_shift + 1, (double)(A[1] / 2.0L));
            }
            break;
        }

        long double C_val = A[0] - 2.0L * A[cur_S] - A[cur_S - 1];
        if (C_val < -1e-13L * tot) return 0;
        if (C_val <= 1e-15L * tot) {
            long double b0 = A[cur_S];
            long double b1 = A[cur_S - 1];
            if (reflect_mode) {
                emit_triple_ld(vf, ref_base - (cur_shift + cur_S), ref_base - cur_shift, ref_base - cur_shift, (double)b0);
                emit_triple_ld(vf, ref_base - (cur_shift + cur_S - 1), ref_base - (cur_shift + 1), ref_base - cur_shift, (double)b1);
            } else {
                emit_triple_ld(vf, cur_shift, cur_shift, cur_shift + cur_S, (double)b0);
                emit_triple_ld(vf, cur_shift, cur_shift + 1, cur_shift + cur_S - 1, (double)b1);
            }
            A[0] -= 2.0L * b0 + b1;
            A[1] -= b1;
            A[cur_S - 1] = 0.0L;
            A[cur_S] = 0.0L;
            memmove(A, A + 1, (size_t)(cur_S - 2) * sizeof(long double));
            cur_shift += 1;
            cur_S -= 3;
            continue;
        }

        int32_t M = -1;
        long double thresh_M = 1e-16L * tot;
        for (int32_t i = cur_S; i >= 0; --i) {
            if (A[i] > thresh_M) { M = i; break; }
        }
        if (M <= 0) break;

        memset(T, 0, (size_t)(cur_S + 1) * sizeof(long double));
        int32_t cnt = 0;
        if (cur_S < 2 * M) {
            int32_t r = cur_S - M;
            cnt = M - r + 1;
            for (int32_t i = 0; i < cnt; ++i) {
                int32_t a = 0, b = r + i, c = M - i;
                ta[i] = a; tb[i] = b; tc[i] = c;
                T[a] += 1.0L; T[b] += 1.0L; T[c] += 1.0L;
            }
        } else {
            int32_t r = cur_S - 2 * M;
            cnt = M - r + 1;
            for (int32_t i = 0; i < cnt; ++i) {
                int32_t a = r + i, b = M - i, c = M;
                ta[i] = a; tb[i] = b; tc[i] = c;
                T[a] += 1.0L; T[b] += 1.0L; T[c] += 1.0L;
            }
        }

        long double C_T = T[0] - 2.0L * T[cur_S] - T[cur_S - 1];
        long double b_A = (C_T > 0.0L) ? fminl(A[M] / T[M], C_val / C_T) : (A[M] / T[M]);
        if (b_A <= 0.0L) return 0;
        double b_Ad = (double)b_A;
        for (int32_t i = 0; i < cnt; ++i) {
            if (reflect_mode) {
                emit_triple_ld(vf, ref_base - (cur_shift + tc[i]), ref_base - (cur_shift + tb[i]), ref_base - (cur_shift + ta[i]), b_Ad);
            } else {
                emit_triple_ld(vf, cur_shift + ta[i], cur_shift + tb[i], cur_shift + tc[i], b_Ad);
            }
        }
        long double thresh_z = 1e-17L * tot;
        for (int32_t idx = 0; idx <= cur_S; ++idx) {
            A[idx] -= b_A * T[idx];
            if (fabsl(A[idx]) < thresh_z) A[idx] = 0.0L;
        }
    }
    return 1;
}

static int decompose_concave_core_3cm_ld(
    Workspace *ws, VerifierLD *vf,
    double *f, int32_t len, int32_t lo_x, int32_t S_core
) {
    int32_t lo = 0, hi = len - 1;
    int32_t S = S_core - 3 * lo_x;
    long double *g = (long double *)ws->buf_b;
    long double *g_pad = (long double *)ws->buf_a;

    while (1) {
        double tot = 0.0;
        for (int32_t i = lo; i <= hi; ++i) tot += f[i];
        if (tot <= 1e-16) break;
        double thresh = 1e-16 * tot;
        while (lo <= hi && f[lo] <= thresh) { f[lo] = 0.0; ++lo; }
        while (hi >= lo && f[hi] <= thresh) { f[hi] = 0.0; --hi; }
        if (lo > hi) break;
        int32_t width = hi - lo;
        if (width == 0) {
            emit_triple_ld(vf, lo_x + lo, lo_x + lo, lo_x + lo, f[lo] / 3.0);
            break;
        }
        if (width == 1) {
            int32_t x = lo_x + lo;
            double f0 = f[lo], f1 = f[lo + 1];
            if (f0 >= 2.0 * f1 && 3 * x >= vf->k) {
                emit_triple_ld(vf, x, x, x + 1, f1);
                emit_triple_ld(vf, x, x, x, (f0 - 2.0 * f1) / 3.0);
            } else if (f1 >= 2.0 * f0 && 3 * (x + 1) >= vf->k) {
                emit_triple_ld(vf, x, x + 1, x + 1, f0);
                emit_triple_ld(vf, x + 1, x + 1, x + 1, (f1 - 2.0 * f0) / 3.0);
            } else if (2.0 * f0 >= f1 && 2.0 * f1 >= f0 && 3 * x + 1 >= vf->k) {
                emit_triple_ld(vf, x, x, x + 1, (2.0 * f0 - f1) / 3.0);
                emit_triple_ld(vf, x, x + 1, x + 1, (2.0 * f1 - f0) / 3.0);
            } else {
                int32_t rem_S = S - 3 * lo;
                double tot_loc = f0 + f1;
                if (rem_S == 1) emit_triple_ld(vf, x, x, x + 1, tot_loc / 3.0);
                else if (rem_S == 2) emit_triple_ld(vf, x, x + 1, x + 1, tot_loc / 3.0);
                else if (rem_S == 0) emit_triple_ld(vf, x, x, x, tot_loc / 3.0);
                else emit_triple_ld(vf, x + 1, x + 1, x + 1, tot_loc / 3.0);
            }
            break;
        }

        int32_t S_loc = S - 3 * lo;
        if (S_loc < width || S_loc > 2 * width) return 0;

        if (2 * S_loc <= 3 * width) {
            long double beta = (2.0L * (long double)S_loc) / (3.0L * (long double)width * (long double)(width + 1));
            long double alpha = 1.0L - (long double)width * beta;
            g[0] = alpha;
            for (int32_t i = 1; i <= width; ++i) g[i] = beta;
            long double k1 = fminl((long double)f[lo] / g[0], (long double)f[hi] / g[width]);
            for (int32_t i = 0; i <= width; ++i) g_pad[i] = k1 * g[i];
            for (int32_t i = width + 1; i <= S_loc; ++i) g_pad[i] = 0.0L;
            if (!decompose_decreasing_3cm_ld(ws, vf, g_pad, S_loc, lo_x + lo, 0, 0)) return 0;
            for (int32_t i = 0; i <= width; ++i) f[lo + i] -= (double)(k1 * g[i]);
        } else {
            int32_t S_ref = 3 * width - S_loc;
            long double beta = (2.0L * (long double)S_ref) / (3.0L * (long double)width * (long double)(width + 1));
            long double alpha = 1.0L - (long double)width * beta;
            for (int32_t i = 0; i < width; ++i) g[i] = beta;
            g[width] = alpha;
            long double k1 = fminl((long double)f[lo] / g[0], (long double)f[hi] / g[width]);
            g_pad[0] = k1 * alpha;
            for (int32_t i = 1; i <= width; ++i) g_pad[i] = k1 * beta;
            for (int32_t i = width + 1; i <= S_ref; ++i) g_pad[i] = 0.0L;
            int32_t ref_base = lo_x + lo + width;
            if (!decompose_decreasing_3cm_ld(ws, vf, g_pad, S_ref, 0, 1, ref_base)) return 0;
            for (int32_t i = 0; i <= width; ++i) f[lo + i] -= (double)(k1 * g[i]);
        }
    }
    return 1;
}

static int eval_impl(
    Workspace *ws, int32_t k, int32_t n,
    double mean, int32_t m, double w0, double w1,
    int32_t S_target, int32_t q_nz_lo, int32_t q_nz_hi,
    int32_t j0, int32_t lo_x, int32_t hi_x,
    double skirt_scale, double cap_frac,
    double s2_scale, double h2_frac,
    int32_t use_step15, int32_t kernel,
    int32_t use_ld,
    EvalResult *res
) {
    memset(res, 0, sizeof(EvalResult));
    res->k = k;
    res->n = n;
    res->j0 = j0;
    res->lo_x = lo_x;
    res->hi_x = hi_x;
    res->N_width = hi_x - lo_x;
    res->used_ld_fallback = use_ld;

    double *q = ws->q;
    double *s_skirt = ws->s_skirt;
    double *s2_skirt = ws->s2_skirt;
    memcpy(q, ws->p_orig, (size_t)(k + 1) * sizeof(double));
    memset(s_skirt, 0, (size_t)(k + 1) * sizeof(double));
    memset(s2_skirt, 0, (size_t)(k + 1) * sizeof(double));

    int32_t n_shifts = 0;
    int32_t shift_t[2][3];
    double shift_wt[2];
    if (3 * m >= k) {
        if (w0 > 0.0) {
            shift_t[n_shifts][0] = m; shift_t[n_shifts][1] = m; shift_t[n_shifts][2] = m;
            shift_wt[n_shifts++] = w0;
        }
        if (w1 > 0.0) {
            shift_t[n_shifts][0] = m + 1; shift_t[n_shifts][1] = m + 1; shift_t[n_shifts][2] = m + 1;
            shift_wt[n_shifts++] = w1;
        }
    } else if (3 * m + 1 == k) {
        double c_mix = 1.5 * w0;
        double c_hi = w1 - 0.5 * w0;
        shift_t[n_shifts][0] = m; shift_t[n_shifts][1] = m; shift_t[n_shifts][2] = m + 1;
        shift_wt[n_shifts++] = (c_mix > 0.0) ? c_mix : 0.0;
        if (c_hi > 1e-15) {
            shift_t[n_shifts][0] = m + 1; shift_t[n_shifts][1] = m + 1; shift_t[n_shifts][2] = m + 1;
            shift_wt[n_shifts++] = c_hi;
        }
    } else if (3 * m + 2 == k) {
        double c_mix = 3.0 * w0;
        double c_hi = w1 - 2.0 * w0;
        shift_t[n_shifts][0] = m; shift_t[n_shifts][1] = m + 1; shift_t[n_shifts][2] = m + 1;
        shift_wt[n_shifts++] = (c_mix > 0.0) ? c_mix : 0.0;
        if (c_hi > 1e-15) {
            shift_t[n_shifts][0] = m + 1; shift_t[n_shifts][1] = m + 1; shift_t[n_shifts][2] = m + 1;
            shift_wt[n_shifts++] = c_hi;
        }
    } else {
        res->fail_stage = -1;
        return 0;
    }

    VerifierD vfd;
    VerifierLD vfld;
    if (!use_ld) {
        memset(ws->marg_d, 0, (size_t)(k + 1) * sizeof(double));
        vfd.k = k; vfd.marg = ws->marg_d; vfd.min_triple_sum = 3 * k + 10; vfd.num_emitted = 0; vfd.valid = 1;
    } else {
        memset(ws->marg_ld, 0, (size_t)(k + 1) * sizeof(long double));
        vfld.k = k; vfld.marg = ws->marg_ld; vfld.min_triple_sum = 3 * k + 10; vfld.num_emitted = 0; vfld.valid = 1;
    }

    /* Step 1: Primary symmetric convolved-uniform skirt */
    double cur_min = 1e9;
    int32_t max_j = j0;
    for (int32_t j = j0 + 1; j <= k; ++j) {
        double val = cur_min;
        if (w0 > 0.0) {
            int32_t i1 = m - j;
            double v1 = (0 <= i1 && i1 <= k) ? q[i1] : 0.0;
            if (v1 < val) val = v1;
            int32_t i2 = m + j;
            double v2 = (0 <= i2 && i2 <= k) ? q[i2] : 0.0;
            if (v2 < val) val = v2;
        }
        if (w1 > 0.0) {
            int32_t i1 = m + 1 - j;
            double v1 = (0 <= i1 && i1 <= k) ? q[i1] : 0.0;
            if (v1 < val) val = v1;
            int32_t i2 = m + 1 + j;
            double v2 = (0 <= i2 && i2 <= k) ? q[i2] : 0.0;
            if (v2 < val) val = v2;
        }
        if (val <= 0.0) break;
        cur_min = val;
        s_skirt[j] = skirt_scale * cur_min;
        max_j = j;
    }
    double h0 = cap_frac * s_skirt[j0 + 1];
    for (int32_t j = j0 + 1; j <= max_j; ++j) {
        if (s_skirt[j] > h0) s_skirt[j] = h0;
    }
    if (h0 > 0.0) {
        double dw0 = w0 * h0;
        for (int32_t x = m - j0; x <= m + j0; ++x) q[x] -= dw0;
        if (w1 > 0.0) {
            double dw1 = w1 * h0;
            for (int32_t x = m + 1 - j0; x <= m + 1 + j0; ++x) q[x] -= dw1;
        }
    }
    for (int32_t j = j0 + 1; j <= max_j; ++j) {
        double sj = s_skirt[j];
        if (sj > 0.0) {
            if (w0 > 0.0) { double ws0 = w0 * sj; q[m - j] -= ws0; q[m + j] -= ws0; }
            if (w1 > 0.0) { double ws1 = w1 * sj; q[m + 1 - j] -= ws1; q[m + 1 + j] -= ws1; }
        }
    }

    /* Step 1.5a */
    int32_t s2_z1 = m, s2_z2 = m, s2_z3 = m, s2_n = 0, s2_zs[2];
    double s2_wz[2], h2_val = 0.0;
    int32_t max_j2 = j0;
    if (use_step15) {
        if (3 * m >= S_target) {
            s2_z1 = m; s2_z2 = m; s2_z3 = m;
            s2_zs[0] = m; s2_wz[0] = 1.0; s2_n = 1;
        } else if (3 * m + 1 == S_target) {
            s2_z1 = m; s2_z2 = m; s2_z3 = m + 1;
            s2_zs[0] = m; s2_wz[0] = 2.0 / 3.0;
            s2_zs[1] = m + 1; s2_wz[1] = 1.0 / 3.0;
            s2_n = 2;
        } else {
            s2_z1 = m; s2_z2 = m + 1; s2_z3 = m + 1;
            s2_zs[0] = m; s2_wz[0] = 1.0 / 3.0;
            s2_zs[1] = m + 1; s2_wz[1] = 2.0 / 3.0;
            s2_n = 2;
        }

        cur_min = 1e9;
        for (int32_t j = j0 + 1; j <= k; ++j) {
            double val = cur_min;
            for (int32_t iz = 0; iz < s2_n; ++iz) {
                int32_t z = s2_zs[iz];
                int32_t i1 = z - j;
                double v1 = (0 <= i1 && i1 <= k) ? q[i1] : 0.0;
                if (v1 < 0.0) v1 = 0.0;
                if (v1 < val) val = v1;
                int32_t i2 = z + j;
                double v2 = (0 <= i2 && i2 <= k) ? q[i2] : 0.0;
                if (v2 < 0.0) v2 = 0.0;
                if (v2 < val) val = v2;
            }
            if (val <= 0.0) break;
            cur_min = val;
            s2_skirt[j] = s2_scale * cur_min;
            max_j2 = j;
        }
        double core_min_pre = q[lo_x];
        for (int32_t x = lo_x + 1; x <= hi_x; ++x) if (q[x] < core_min_pre) core_min_pre = q[x];
        double h2_cand = (core_min_pre > 0.0) ? (h2_frac * core_min_pre) : 0.0;
        h2_val = fmin(s2_skirt[j0 + 1], h2_cand);
        for (int32_t j = j0 + 1; j <= max_j2; ++j) if (s2_skirt[j] > h2_val) s2_skirt[j] = h2_val;
        if (h2_val > 0.0) {
            for (int32_t iz = 0; iz < s2_n; ++iz) {
                int32_t z = s2_zs[iz];
                double dw = s2_wz[iz] * h2_val;
                for (int32_t x = z - j0; x <= z + j0; ++x) q[x] -= dw;
            }
        }
        for (int32_t j = j0 + 1; j <= max_j2; ++j) {
            double sj = s2_skirt[j];
            if (sj > 0.0) {
                for (int32_t iz = 0; iz < s2_n; ++iz) {
                    int32_t z = s2_zs[iz];
                    double wsz = s2_wz[iz] * sj;
                    q[z - j] -= wsz; q[z + j] -= wsz;
                }
            }
        }
    }

    double min_q_pre_peel = q[lo_x];
    for (int32_t x = lo_x + 1; x <= hi_x; ++x) if (q[x] < min_q_pre_peel) min_q_pre_peel = q[x];
    double tot_q_post_skirt = 0.0;
    for (int32_t x = q_nz_lo; x <= q_nz_hi; ++x) tot_q_post_skirt += q[x];
    res->skirt_mass = 1.0 - tot_q_post_skirt;

    double outer_tail_mass = 0.0;
    for (int32_t x = q_nz_lo; x < lo_x; ++x) if (q[x] > 0.0) outer_tail_mass += q[x];
    for (int32_t x = hi_x + 1; x <= q_nz_hi; ++x) if (q[x] > 0.0) outer_tail_mass += q[x];
    res->outer_tail_mass = outer_tail_mass;

    double min_neg_d2_pre = 0.0;
    if (hi_x - lo_x >= 2) {
        min_neg_d2_pre = 2.0 * q[lo_x + 1] - q[lo_x] - q[lo_x + 2];
        for (int32_t x = lo_x + 2; x <= hi_x - 1; ++x) {
            double d2 = 2.0 * q[x] - q[x - 1] - q[x + 1];
            if (d2 < min_neg_d2_pre) min_neg_d2_pre = d2;
        }
    }
    res->min_q_pre_peel = min_q_pre_peel;
    res->min_neg_d2_pre = min_neg_d2_pre;

    double step15b_mass = 0.0;
    g_mean_for_sort = mean;

    /* Step 1.5b */
    if (use_step15) {
        int32_t n_out = 0;
        for (int32_t x = q_nz_lo; x < lo_x; ++x) if (q[x] > 0.0) ws->outer_xs[n_out++] = x;
        for (int32_t x = hi_x + 1; x <= q_nz_hi; ++x) if (q[x] > 0.0) ws->outer_xs[n_out++] = x;
        qsort(ws->outer_xs, (size_t)n_out, sizeof(int32_t), cmp_outer_x);

        for (int32_t io = 0; io < n_out; ++io) {
            int32_t x = ws->outer_xs[io];
            double wx = q[x];
            if (wx <= 0.0) continue;
            int32_t rem = S_target - x;
            int32_t a_lo = (lo_x > rem - hi_x) ? lo_x : (rem - hi_x);
            int32_t a_hi = (hi_x < rem - lo_x) ? hi_x : (rem - lo_x);
            if (a_lo <= a_hi) continue;

            int32_t nc = 0;
            for (int32_t c = lo_x; c <= hi_x; ++c) {
                int32_t y = rem - c;
                if ((x < lo_x && hi_x < y && y <= k) || (x > hi_x && 0 <= y && y < lo_x)) {
                    if (q[y] > 0.0) {
                        ws->c_list_c[nc] = c;
                        ws->c_list_y[nc] = y;
                        ws->c_list_w[nc] = (double)(c - lo_x + 1) * (double)(hi_x - c + 1);
                        ++nc;
                    }
                }
            }
            if (nc > 0) {
                double rem_wx = wx;
                int32_t nact = nc;
                memcpy(ws->act_c, ws->c_list_c, (size_t)nc * sizeof(int32_t));
                memcpy(ws->act_y, ws->c_list_y, (size_t)nc * sizeof(int32_t));
                memcpy(ws->act_w, ws->c_list_w, (size_t)nc * sizeof(double));
                while (rem_wx > 0.0 && nact > 0) {
                    double sw = 0.0;
                    for (int32_t i = 0; i < nact; ++i) sw += ws->act_w[i];
                    double inv_sw = 1.0 / sw;
                    double max_frac = 1.0;
                    int sat = 0;
                    for (int32_t i = 0; i < nact; ++i) {
                        double alloc = rem_wx * (ws->act_w[i] * inv_sw);
                        double qy = q[ws->act_y[i]];
                        if (alloc >= qy) {
                            double f_y = (alloc > 0.0) ? (qy / alloc) : 0.0;
                            if (f_y < max_frac) { max_frac = f_y; sat = 1; }
                        }
                    }
                    int32_t nnxt = 0;
                    double used = 0.0;
                    double scale = rem_wx * max_frac * inv_sw;
                    for (int32_t i = 0; i < nact; ++i) {
                        int32_t c = ws->act_c[i];
                        int32_t y = ws->act_y[i];
                        double w = ws->act_w[i];
                        double alloc = scale * w;
                        double qy = q[y];
                        if (alloc > qy) alloc = qy;
                        if (alloc > 0.0) {
                            q[y] -= alloc; q[c] -= alloc;
                            if (!use_ld) emit_triple_d(&vfd, x, c, y, alloc);
                            else emit_triple_ld(&vfld, x, c, y, alloc);
                            used += alloc;
                            step15b_mass += alloc;
                        }
                        if (q[y] > 1e-18) {
                            ws->act_c[nnxt] = c; ws->act_y[nnxt] = y; ws->act_w[nnxt] = w;
                            ++nnxt;
                        }
                    }
                    rem_wx -= used;
                    nact = nnxt;
                    if (!sat || used <= 0.0) break;
                }
                q[x] = (rem_wx > 0.0) ? rem_wx : 0.0;
            }

            wx = q[x];
            if (wx > 0.0 && x < lo_x) {
                int32_t y_lo = (hi_x + 1 > rem - k) ? (hi_x + 1) : (rem - k);
                int32_t y_hi = (k < rem - lo_x) ? k : (rem - lo_x);
                for (int32_t y = y_lo; y <= y_hi; ++y) {
                    if (wx <= 0.0) break;
                    int32_t c = rem - y;
                    if (c < 0 || c > k || c == x || c == y) continue;
                    double qy = q[y], qc = q[c];
                    double avail = (wx < qy) ? wx : qy;
                    if (qc < avail) avail = qc;
                    if (avail > 0.0) {
                        q[x] -= avail; q[y] -= avail; q[c] -= avail;
                        if (!use_ld) emit_triple_d(&vfd, x, c, y, avail);
                        else emit_triple_ld(&vfld, x, c, y, avail);
                        wx -= avail;
                        step15b_mass += avail;
                    }
                }
            }
        }
    }
    res->step15b_mass = step15b_mass;

    /* Step 2 */
    int ok_peel = 1;
    int32_t n_out2 = 0;
    for (int32_t x = q_nz_lo; x < lo_x; ++x) if (q[x] > 0.0) ws->outer_xs[n_out2++] = x;
    for (int32_t x = hi_x + 1; x <= q_nz_hi; ++x) if (q[x] > 0.0) ws->outer_xs[n_out2++] = x;
    qsort(ws->outer_xs, (size_t)n_out2, sizeof(int32_t), cmp_outer_x);

    for (int32_t io = 0; io < n_out2; ++io) {
        int32_t x = ws->outer_xs[io];
        double wx = q[x];
        if (wx <= 0.0) continue;
        int32_t rem = S_target - x;
        int32_t a_lo = (lo_x > rem - hi_x) ? lo_x : (rem - hi_x);
        int32_t a_hi = (hi_x < rem - lo_x) ? hi_x : (rem - lo_x);
        if (a_lo <= a_hi) {
            q[x] = 0.0;
            int32_t L = a_hi - a_lo + 1;
            compute_peel_weights(ws->peel_ws, L, kernel);
            for (int32_t i = 0; i < L; ++i) {
                int32_t a = a_lo + i;
                double wa = wx * ws->peel_ws[i];
                q[a] -= 2.0 * wa;
                if (!use_ld) emit_triple_d(&vfd, x, a, rem - a, wa);
                else emit_triple_ld(&vfld, x, a, rem - a, wa);
            }
        } else {
            int32_t a1 = rem / 2;
            if (rem < 0 && (rem % 2 != 0)) a1 -= 1;
            int32_t a2 = rem - a1;
            if (0 <= a1 && a2 <= k && ((a1 != a2 && q[a1] >= wx && q[a2] >= wx) || (a1 == a2 && q[a1] >= 2.0 * wx))) {
                q[x] = 0.0; q[a1] -= wx; q[a2] -= wx;
                if (!use_ld) emit_triple_d(&vfd, x, a1, a2, wx);
                else emit_triple_ld(&vfld, x, a1, a2, wx);
            } else if (x > hi_x && x + 2 * lo_x >= S_target) {
                q[x] = 0.0; q[lo_x] -= 2.0 * wx;
                if (!use_ld) emit_triple_d(&vfd, x, lo_x, lo_x, wx);
                else emit_triple_ld(&vfld, x, lo_x, lo_x, wx);
            } else if (x < lo_x && x + 2 * hi_x >= S_target) {
                q[x] = 0.0; q[hi_x] -= 2.0 * wx;
                if (!use_ld) emit_triple_d(&vfd, x, hi_x, hi_x, wx);
                else emit_triple_ld(&vfld, x, hi_x, hi_x, wx);
            } else {
                ok_peel = 0; break;
            }
        }
    }

    int outer_neg = 0;
    for (int32_t x = 0; x < lo_x; ++x) if (q[x] < -1e-15) { outer_neg = 1; break; }
    if (!outer_neg) for (int32_t x = hi_x + 1; x <= k; ++x) if (q[x] < -1e-15) { outer_neg = 1; break; }
    int outer_ok = ok_peel && !outer_neg;

    double min_q_post_peel = q[lo_x];
    for (int32_t x = lo_x + 1; x <= hi_x; ++x) if (q[x] < min_q_post_peel) min_q_post_peel = q[x];
    double min_neg_d2_post = 0.0;
    if (hi_x - lo_x >= 2) {
        min_neg_d2_post = 2.0 * q[lo_x + 1] - q[lo_x] - q[lo_x + 2];
        for (int32_t x = lo_x + 2; x <= hi_x - 1; ++x) {
            double d2 = 2.0 * q[x] - q[x - 1] - q[x + 1];
            if (d2 < min_neg_d2_post) min_neg_d2_post = d2;
        }
    }
    double d2_ratio = (min_neg_d2_pre > 0.0) ? (min_neg_d2_post / min_neg_d2_pre) : 0.0;

    double tot_q = 0.0, sum_xq = 0.0;
    for (int32_t x = lo_x; x <= hi_x; ++x) { tot_q += q[x]; sum_xq += (double)x * q[x]; }
    double mean_q = (tot_q > 0.0) ? (sum_xq / tot_q) : 0.0;
    double surplus_q_minus_k = 3.0 * mean_q - (double)k;
    int32_t S0 = (int32_t)floor(3.0 * mean_q);
    if (S0 < k) S0 = k;
    int32_t S_loc = S0 - 3 * lo_x;

    res->core_mass = tot_q;
    res->min_q_post_peel = min_q_post_peel;
    res->min_neg_d2_post = min_neg_d2_post;
    res->d2_ratio = d2_ratio;
    res->surplus_q_minus_k = surplus_q_minus_k;
    res->S0 = S0;
    res->S_loc = S_loc;

    if (!(outer_ok && min_q_post_peel > 0.0 && min_neg_d2_post > 0.0 && d2_ratio > 0.0 && surplus_q_minus_k > 0.0)) {
        res->fail_stage = 2;
        return 0;
    }

    /* Step 3 */
    int32_t core_len = hi_x - lo_x + 1;
    memcpy(ws->vals_trim, q + lo_x, (size_t)core_len * sizeof(double));
    double sum_xv = 0.0, sum_v = 0.0;
    for (int32_t i = 0; i < core_len; ++i) {
        sum_xv += (double)(lo_x + i) * ws->vals_trim[i];
        sum_v += ws->vals_trim[i];
    }
    double surplus_num = 3.0 * sum_xv - (double)S0 * sum_v;
    int32_t cur_hi_idx = core_len - 1;
    int32_t n_trim = 0;
    int ok_trim = 1;
    while (surplus_num > 1e-14) {
        int32_t cur_x = lo_x + cur_hi_idx;
        double denom = 3.0 * (double)cur_x - (double)S0;
        if (denom <= 0.0 || cur_hi_idx < 1) { ok_trim = 0; break; }
        double need = surplus_num / denom;
        if (need <= ws->vals_trim[cur_hi_idx]) {
            ws->vals_trim[cur_hi_idx] -= need;
            ws->trim_x[n_trim] = cur_x; ws->trim_x_w[n_trim] = need / 3.0; ++n_trim;
            surplus_num = 0.0;
        } else {
            double take = ws->vals_trim[cur_hi_idx];
            ws->vals_trim[cur_hi_idx] = 0.0;
            ws->trim_x[n_trim] = cur_x; ws->trim_x_w[n_trim] = take / 3.0; ++n_trim;
            surplus_num -= take * denom;
            cur_hi_idx -= 1;
        }
    }
    if (!ok_trim) { res->fail_stage = 3; return 0; }

    /* Emit Step 1 skirt */
    int32_t max_j_nz = j0;
    for (int32_t j = j0 + 1; j <= max_j; ++j) if (s_skirt[j] > 0.0) max_j_nz = j;
    for (int32_t r = j0; r <= max_j_nz; ++r) {
        double h_r = (r == j0) ? h0 : s_skirt[r];
        double h_next = (r + 1 <= max_j) ? s_skirt[r + 1] : 0.0;
        double delta = h_r - h_next;
        if (delta > 1e-18) {
            double mass_u = delta * (double)(2 * r + 1);
            for (int32_t sh = 0; sh < n_shifts; ++sh) {
                if (!use_ld) emit_convolved_uniform_d(&vfd, r, shift_t[sh][0], shift_t[sh][1], shift_t[sh][2], mass_u * shift_wt[sh]);
                else emit_convolved_uniform_ld(&vfld, r, shift_t[sh][0], shift_t[sh][1], shift_t[sh][2], mass_u * shift_wt[sh]);
            }
        }
    }

    /* Emit Step 1.5a skirt */
    if (use_step15 && h2_val > 0.0) {
        int32_t max_j2_nz = j0;
        for (int32_t j = j0 + 1; j <= max_j2; ++j) if (s2_skirt[j] > 0.0) max_j2_nz = j;
        for (int32_t r = j0; r <= max_j2_nz; ++r) {
            double h_r = (r == j0) ? h2_val : s2_skirt[r];
            double h_next = (r + 1 <= max_j2) ? s2_skirt[r + 1] : 0.0;
            double delta = h_r - h_next;
            if (delta > 1e-18) {
                double mass_u = delta * (double)(2 * r + 1);
                if (!use_ld) emit_convolved_uniform_d(&vfd, r, s2_z1, s2_z2, s2_z3, mass_u);
                else emit_convolved_uniform_ld(&vfld, r, s2_z1, s2_z2, s2_z3, mass_u);
            }
        }
    }

    /* Emit Step 3 trim */
    for (int32_t i = 0; i < n_trim; ++i) {
        int32_t cx = ws->trim_x[i];
        if (!use_ld) emit_triple_d(&vfd, cx, cx, cx, ws->trim_x_w[i]);
        else emit_triple_ld(&vfld, cx, cx, cx, ws->trim_x_w[i]);
    }

    /* Step 4 */
    if (!use_ld) {
        if (!decompose_concave_core_3cm_d(ws, &vfd, ws->vals_trim, core_len, lo_x, S0)) {
            res->fail_stage = 4; return 0;
        }
        if (!vfd.valid) { res->fail_stage = 5; return 0; }
        double l1_err = 0.0;
        for (int32_t x = 0; x <= k; ++x) l1_err += fabs(vfd.marg[x] - ws->p_orig[x]);
        res->min_triple_sum = vfd.min_triple_sum;
        res->num_emitted = vfd.num_emitted;
        res->l1_err = l1_err;
        res->ok = (l1_err < 1e-12) ? 1 : 0;
        if (!res->ok) res->fail_stage = 6;
        return res->ok;
    } else {
        if (!decompose_concave_core_3cm_ld(ws, &vfld, ws->vals_trim, core_len, lo_x, S0)) {
            res->fail_stage = 4; return 0;
        }
        if (!vfld.valid) { res->fail_stage = 5; return 0; }
        long double l1_err = 0.0L;
        for (int32_t x = 0; x <= k; ++x) l1_err += fabsl(vfld.marg[x] - (long double)ws->p_orig[x]);
        res->min_triple_sum = vfld.min_triple_sum;
        res->num_emitted = vfld.num_emitted;
        res->l1_err = (double)l1_err;
        res->ok = (l1_err < 1e-12L) ? 1 : 0;
        if (!res->ok) res->fail_stage = 6;
        return res->ok;
    }
}

int eval_mode_c(
    Workspace *ws, int32_t k, int32_t n,
    double mean, int32_t m, double w0, double w1,
    int32_t S_target, int32_t q_nz_lo, int32_t q_nz_hi,
    int32_t j0, int32_t lo_x, int32_t hi_x,
    double skirt_scale, double cap_frac,
    double s2_scale, double h2_frac,
    int32_t use_step15, int32_t kernel,
    int32_t use_ld,
    EvalResult *res
) {
    return eval_impl(
        ws, k, n, mean, m, w0, w1, S_target, q_nz_lo, q_nz_hi,
        j0, lo_x, hi_x, skirt_scale, cap_frac, s2_scale, h2_frac,
        use_step15, kernel, use_ld, res
    );
}

void dp_thresh_diff(
    Workspace *ws, int32_t k, int32_t n,
    double thresh_a, double thresh_b,
    double *out_max_diff, double *out_l1_diff
) {
    occupancy_dp_banded(k, n, thresh_a, ws->p_orig, ws->buf_a, ws->buf_b);
    occupancy_dp_banded(k, n, thresh_b, ws->q, ws->buf_a, ws->buf_b);
    double max_d = 0.0;
    double l1_d = 0.0;
    for (int32_t x = 0; x <= k; ++x) {
        double d = fabs(ws->p_orig[x] - ws->q[x]);
        if (d > max_d) max_d = d;
        l1_d += d;
    }
    *out_max_diff = max_d;
    *out_l1_diff = l1_d;
}
"""


class CEvalResult(ctypes.Structure):
    _fields_ = [
        ("k", ctypes.c_int32),
        ("n", ctypes.c_int32),
        ("j0", ctypes.c_int32),
        ("lo_x", ctypes.c_int32),
        ("hi_x", ctypes.c_int32),
        ("N_width", ctypes.c_int32),
        ("S0", ctypes.c_int32),
        ("S_loc", ctypes.c_int32),
        ("min_triple_sum", ctypes.c_int32),
        ("num_emitted", ctypes.c_int32),
        ("ok", ctypes.c_int32),
        ("fail_stage", ctypes.c_int32),
        ("used_ld_fallback", ctypes.c_int32),
        ("skirt_mass", ctypes.c_double),
        ("outer_tail_mass", ctypes.c_double),
        ("step15b_mass", ctypes.c_double),
        ("core_mass", ctypes.c_double),
        ("min_q_pre_peel", ctypes.c_double),
        ("min_q_post_peel", ctypes.c_double),
        ("min_neg_d2_pre", ctypes.c_double),
        ("min_neg_d2_post", ctypes.c_double),
        ("d2_ratio", ctypes.c_double),
        ("surplus_q_minus_k", ctypes.c_double),
        ("l1_err", ctypes.c_double),
    ]


_C_LIB = None
_C_WS = None
_C_WS_CAP = 0
_DP_THRESH = 1e-60


def _load_c_lib():
    global _C_LIB
    if _C_LIB is not None:
        return _C_LIB
    script_dir = os.path.dirname(os.path.abspath(__file__))
    c_path = os.path.join(script_dir, "_cert_r24.c")
    so_path = os.path.join(script_dir, "_cert_r24.so")
    if not os.path.exists(so_path):
        with open(c_path, "w") as f:
            f.write(_C_SOURCE)
        cmd = [
            "gcc", "-O3", "-march=native", "-ffp-contract=off",
            "-shared", "-fPIC", c_path, "-o", so_path, "-lm",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"C compilation failed:\n{res.stderr}")
    lib = ctypes.CDLL(so_path)
    lib.ws_create.argtypes = [ctypes.c_int32]
    lib.ws_create.restype = ctypes.c_void_p
    lib.ws_free.argtypes = [ctypes.c_void_p]
    lib.ws_free.restype = None

    lib.compute_dp_and_setup.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_double,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.compute_dp_and_setup.restype = None

    lib.eval_mode_c.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32,
        ctypes.c_double, ctypes.c_int32,
        ctypes.c_double, ctypes.c_double,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double,
        ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(CEvalResult),
    ]
    lib.eval_mode_c.restype = ctypes.c_int

    lib.dp_thresh_diff.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32,
        ctypes.c_double, ctypes.c_double,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.dp_thresh_diff.restype = None
    _C_LIB = lib
    return lib


def _get_ws(min_k=140000):
    global _C_WS, _C_WS_CAP
    lib = _load_c_lib()
    if _C_WS is None or _C_WS_CAP < min_k:
        if _C_WS is not None:
            lib.ws_free(_C_WS)
        _C_WS_CAP = max(min_k, 140000)
        _C_WS = lib.ws_create(_C_WS_CAP)
    return lib, _C_WS


def frontier_n_l3(k):
    """Exact n = floor(ln 3 / ln(k/(k-1))).
    Uses 80-digit Decimal interval check (error < 1e-70); falls back to exact
    arbitrary-precision integer powers whenever |n*ln(k/(k-1)) - ln(3)| < 1e-40
    or |(n+1)*ln(k/(k-1)) - ln(3)| < 1e-40.
    """
    n = int(math.log(3.0) / math.log(k / (k - 1)))
    with localcontext() as ctx:
        ctx.prec = 80
        d_ln3 = Decimal(3).ln()
        d_ratio = (Decimal(k) / Decimal(k - 1)).ln()
        while Decimal(n + 1) * d_ratio <= d_ln3 - Decimal("1e-40"):
            n += 1
        while Decimal(n) * d_ratio > d_ln3 + Decimal("1e-40"):
            n -= 1
        lo_margin = d_ln3 - Decimal(n) * d_ratio
        hi_margin = Decimal(n + 1) * d_ratio - d_ln3
        if lo_margin > Decimal("1e-40") and hi_margin > Decimal("1e-40"):
            return n
    while pow(k, n + 1) <= 3 * pow(k - 1, n + 1):
        n += 1
    while pow(k, n) > 3 * pow(k - 1, n):
        n -= 1
    assert 3 * pow(k - 1, n) >= pow(k, n), f"Lower integer-power check failed for k={k}, n={n}"
    assert 3 * pow(k - 1, n + 1) < pow(k, n + 1), f"Upper integer-power check failed for k={k}, n={n}"
    return n


def _pack_met(k, n, cfg, res):
    return {
        "k": k,
        "n": n,
        "k_mod_3": k % 3,
        "config_used": cfg["label"],
        "used_primary_fixed": cfg["used_primary_fixed"],
        "used_ld_fallback": bool(res.used_ld_fallback),
        "alpha": cfg["alpha"],
        "j0": int(res.j0),
        "lo_x": int(res.lo_x),
        "hi_x": int(res.hi_x),
        "N_width": int(res.N_width),
        "skirt_mass": float(res.skirt_mass),
        "outer_tail_mass": float(res.outer_tail_mass),
        "step15b_mass": float(res.step15b_mass),
        "core_mass": float(res.core_mass),
        "min_q_pre_peel": float(res.min_q_pre_peel),
        "min_q_post_peel": float(res.min_q_post_peel),
        "min_neg_d2_pre": float(res.min_neg_d2_pre),
        "min_neg_d2_post": float(res.min_neg_d2_post),
        "d2_ratio": float(res.d2_ratio),
        "surplus_q_minus_k": float(res.surplus_q_minus_k),
        "S0": int(res.S0),
        "S_loc": int(res.S_loc),
        "min_triple_sum": int(res.min_triple_sum),
        "num_emitted": int(res.num_emitted),
        "l1_err": float(res.l1_err),
    }


def verify_one_k_c(k):
    """Certify a single k using two-pass C certifier (double fast-path then long double)."""
    n = frontier_n_l3(k)
    lib, ws = _get_ws(k + 16)

    c_mean = ctypes.c_double()
    c_sig = ctypes.c_double()
    c_m = ctypes.c_int32()
    c_w0 = ctypes.c_double()
    c_w1 = ctypes.c_double()
    c_S_target = ctypes.c_int32()
    c_nz_lo = ctypes.c_int32()
    c_nz_hi = ctypes.c_int32()

    lib.compute_dp_and_setup(
        ws, k, n, _DP_THRESH,
        ctypes.byref(c_mean), ctypes.byref(c_sig),
        ctypes.byref(c_m), ctypes.byref(c_w0), ctypes.byref(c_w1),
        ctypes.byref(c_S_target), ctypes.byref(c_nz_lo), ctypes.byref(c_nz_hi),
    )

    mean = c_mean.value
    sig = c_sig.value
    m = c_m.value
    w0 = c_w0.value
    w1 = c_w1.value
    S_target = c_S_target.value
    q_nz_lo = c_nz_lo.value
    q_nz_hi = c_nz_hi.value
    hi_off = 1 if w1 > 0.0 else 0

    res = CEvalResult()
    ld_candidates = []
    # Pass 1: double fast-path only
    for cfg in CONFIGS:
        j0 = max(2, int(round(cfg["alpha"] * sig)))
        lo_x = m - j0
        hi_x = m + hi_off + j0
        ok = lib.eval_mode_c(
            ws, k, n,
            mean, m, w0, w1,
            S_target, q_nz_lo, q_nz_hi,
            j0, lo_x, hi_x,
            cfg["sk_scale"], cfg["cap_frac"],
            cfg["s2_scale"], cfg["h2_frac"],
            cfg["use_step15"], cfg["kernel"],
            0,
            ctypes.byref(res),
        )
        if ok:
            return k, True, _pack_met(k, n, cfg, res)
        if res.fail_stage in (4, 5, 6):
            ld_candidates.append(cfg)

    # Pass 2: 80-bit long double only on candidates that reached Step 4/5/6
    for cfg in ld_candidates:
        j0 = max(2, int(round(cfg["alpha"] * sig)))
        lo_x = m - j0
        hi_x = m + hi_off + j0
        ok = lib.eval_mode_c(
            ws, k, n,
            mean, m, w0, w1,
            S_target, q_nz_lo, q_nz_hi,
            j0, lo_x, hi_x,
            cfg["sk_scale"], cfg["cap_frac"],
            cfg["s2_scale"], cfg["h2_frac"],
            cfg["use_step15"], cfg["kernel"],
            1,
            ctypes.byref(res),
        )
        if ok:
            return k, True, _pack_met(k, n, cfg, res)

    return k, False, {"k": k, "n": n, "last_fail_stage": int(res.fail_stage)}


def check_dp_threshold_accuracy():
    """Verify DP_THRESH=1e-60 vs DP_THRESH=1e-300 at k = 112,500 and k = 125,000."""
    checkpoints = [112500, 125000]
    out = {}
    for k in checkpoints:
        n = frontier_n_l3(k)
        lib, ws = _get_ws(k + 16)
        max_d = ctypes.c_double()
        l1_d = ctypes.c_double()
        lib.dp_thresh_diff(ws, k, n, 1e-60, 1e-300, ctypes.byref(max_d), ctypes.byref(l1_d))
        out[f"k={k}"] = {
            "n": n,
            "max_diff": float(max_d.value),
            "l1_diff": float(l1_d.value),
        }
        print(
            f"[DP-thresh check] k={k} n={n} 1e-60 vs 1e-300: "
            f"max_diff={max_d.value:.3e} l1_diff={l1_d.value:.3e}",
            flush=True,
        )
    return out


def cross_check_vs_round23():
    """Cross-check Round 24 certifier against Round 23 certified output at k = 100,000."""
    r23_py_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "verify_v3_round23_frontier_75001_100000.py")
    if not os.path.exists(r23_py_path):
        print(f"[Cross-check] SKIP: {r23_py_path} not found", flush=True)
        return {"skipped": True}

    spec = importlib.util.spec_from_file_location("r23_mod", r23_py_path)
    r23_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(r23_mod)

    k = 100000
    n = frontier_n_l3(k)
    n23 = r23_mod.frontier_n_l3(k)
    assert n == n23, f"n mismatch at k={k}: {n} vs {n23}"

    _, ok23, m23 = r23_mod.verify_one_k_c(k)
    assert ok23, f"Round 23 failed at k={k}"
    assert m23["l1_err"] < 1e-12

    _, ok24, m24 = verify_one_k_c(k)
    assert ok24, f"Round 24 failed at k={k}"
    assert m24["l1_err"] < 1e-12

    # Matched-config comparison against Round 23's exact config used at k=100,000
    r23_cfg_label = m23["config_used"]
    cfg_match = next(c for c in CONFIGS if c["label"] == r23_cfg_label)
    lib, ws = _get_ws(k + 16)
    cm, cs, c_m, cw0, cw1, cS, clo, chi = (
        ctypes.c_double(), ctypes.c_double(), ctypes.c_int32(),
        ctypes.c_double(), ctypes.c_double(), ctypes.c_int32(),
        ctypes.c_int32(), ctypes.c_int32(),
    )
    lib.compute_dp_and_setup(
        ws, k, n, _DP_THRESH,
        ctypes.byref(cm), ctypes.byref(cs), ctypes.byref(c_m),
        ctypes.byref(cw0), ctypes.byref(cw1), ctypes.byref(cS),
        ctypes.byref(clo), ctypes.byref(chi),
    )
    hi_off = 1 if cw1.value > 0.0 else 0
    j0 = max(2, int(round(cfg_match["alpha"] * cs.value)))
    res_m = CEvalResult()
    ok_m = lib.eval_mode_c(
        ws, k, n, cm.value, c_m.value, cw0.value, cw1.value,
        cS.value, clo.value, chi.value, j0, c_m.value - j0, c_m.value + hi_off + j0,
        cfg_match["sk_scale"], cfg_match["cap_frac"],
        cfg_match["s2_scale"], cfg_match["h2_frac"],
        cfg_match["use_step15"], cfg_match["kernel"],
        1 if m23["used_ld_fallback"] else 0,
        ctypes.byref(res_m),
    )
    assert ok_m == 1, f"Matched-config eval failed at k={k}"
    d2_diff = abs(float(res_m.d2_ratio) - m23["d2_ratio"])
    cm_diff = abs(float(res_m.core_mass) - m23["core_mass"])
    l1_diff = abs(float(res_m.l1_err) - m23["l1_err"])
    emit_diff = int(res_m.num_emitted) - m23["num_emitted"]
    assert d2_diff == 0.0 and cm_diff == 0.0 and l1_diff == 0.0 and emit_diff == 0, (
        f"Matched-config diff at k={k}: d2={d2_diff}, cm={cm_diff}, l1={l1_diff}, emit={emit_diff}"
    )

    result = {
        "all_exact_match": True,
        "checkpoints": {
            "100000": {
                "n": n,
                "r24_config_used": m24["config_used"],
                "r23_config_used": r23_cfg_label,
                "d2_ratio_diff_matched_cfg": d2_diff,
                "core_mass_diff_matched_cfg": cm_diff,
                "l1_err_diff_matched_cfg": l1_diff,
                "num_emitted_diff_matched_cfg": emit_diff,
                "r24_l1_err": m24["l1_err"],
                "r23_l1_err": m23["l1_err"],
                "r24_d2_ratio": m24["d2_ratio"],
                "r23_d2_ratio": m23["d2_ratio"],
                "r24_core_mass": m24["core_mass"],
                "r23_core_mass": m23["core_mass"],
                "r24_used_ld_fallback": m24["used_ld_fallback"],
                "r23_used_ld_fallback": m23["used_ld_fallback"],
            }
        },
    }
    print(
        f"[Cross-check vs R23] k=100000 n={n} matched_cfg={r23_cfg_label} "
        f"d2_diff={d2_diff:.1f} core_diff={cm_diff:.1f} l1_diff={l1_diff:.1f} "
        f"emit_diff={emit_diff} OK",
        flush=True,
    )
    return result


# Default representative + worst-case k values (worst-case slots updated after full sweep)
SPOTCHECK_KS = [100001, 105000, 110000, 115000, 120000, 125000, 104174, 112872, 101942, 122315]


def run_spotcheck():
    _load_c_lib()
    t0 = time.time()
    spot_ks = list(SPOTCHECK_KS)
    passed = 0
    max_l1 = 0.0
    min_d2_ratio = 1e9
    min_core_mass = 1e9
    min_triple_sum_gap = 10**9
    ld_fbs = 0
    for k in spot_ks:
        _, ok, met = verify_one_k_c(k)
        status = "PASS" if ok else "FAIL"
        if ok:
            passed += 1
            if met["used_ld_fallback"]:
                ld_fbs += 1
            max_l1 = max(max_l1, met["l1_err"])
            min_d2_ratio = min(min_d2_ratio, met["d2_ratio"])
            min_core_mass = min(min_core_mass, met["core_mass"])
            min_triple_sum_gap = min(min_triple_sum_gap, met["min_triple_sum"] - k)
            print(
                f"k={k} n={met['n']} {status} cfg={met['config_used']} "
                f"l1={met['l1_err']:.3e} d2r={met['d2_ratio']:.6f} "
                f"core_m={met['core_mass']:.6f} emitted={met['num_emitted']} ld_fb={met['used_ld_fallback']}",
                flush=True,
            )
        else:
            print(f"k={k} FAIL {met}", flush=True)
    dt = time.time() - t0
    ok_all = (
        passed == len(spot_ks)
        and max_l1 < 1e-12
        and min_d2_ratio > 0.0
        and min_triple_sum_gap == 0
    )
    print(
        f"\nQuick spotcheck: {passed}/{len(spot_ks)} passed | max_L1={max_l1:.3e} | "
        f"min_d2_ratio={min_d2_ratio:.6f} | min_core_mass={min_core_mass:.6f} | "
        f"min_triple_sum_minus_k={min_triple_sum_gap} | ld_fallbacks={ld_fbs} | {dt:.3f}s"
    )
    print(f"ROUND24_FRONTIER_SPOTCHECK_PASS: {ok_all}")
    assert ok_all


def main():
    parser = argparse.ArgumentParser(description="Round 24 Arm B: Zero-LP l=3 frontier 100001..125000")
    parser.add_argument("--quick-spotcheck", action="store_true",
                        help="Verify 10 representative k values across [100001, 125000] and exit.")
    parser.add_argument("--crosscheck-only", action="store_true",
                        help="Run Round 23 and DP-threshold cross-checks and exit.")
    parser.add_argument("--skip-crosscheck", action="store_true",
                        help="Skip Round 23 and DP-threshold cross-checks.")
    parser.add_argument("--k-lo", type=int, default=100001)
    parser.add_argument("--k-hi", type=int, default=125000)
    parser.add_argument("--chunk-size", type=int, default=5000)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    _load_c_lib()

    if args.quick_spotcheck:
        run_spotcheck()
        return

    if args.crosscheck_only:
        cc = cross_check_vs_round23()
        dp_acc = check_dp_threshold_accuracy()
        print(json.dumps({"crosscheck_vs_round23": cc, "dp_threshold_accuracy_vs_1e300": dp_acc}, indent=2))
        return

    crosscheck = {}
    dp_acc = {}
    if not args.skip_crosscheck:
        print("Cross-checking Round 24 C certifier vs Round 23 at k=100,000...", flush=True)
        crosscheck = cross_check_vs_round23()
        print("Checking DP_THRESH=1e-60 vs 1e-300 at k=112,500 and k=125,000...", flush=True)
        dp_acc = check_dp_threshold_accuracy()

    t0 = time.time()
    k_lo, k_hi = args.k_lo, args.k_hi
    total_tested = k_hi - k_lo + 1
    n_workers = min(os.cpu_count() or 1, args.workers)
    print(
        f"Starting Round 24 verification for k in [{k_lo}, {k_hi}] "
        f"({total_tested} integers) using {n_workers} worker(s)...",
        flush=True,
    )

    ext_passed = 0
    ext_primary_fixed_passed = 0
    ext_ld_fallbacks = 0
    ext_failed = []
    ext_by_mod3 = {0: 0, 1: 0, 2: 0}
    ext_by_config = defaultdict(int)
    ext_fallback_count = 0
    ext_fallback_sample = []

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
    ext_max_num_emitted = 0
    chunk_runtimes = {}

    def record_result(k, ok, met):
        nonlocal ext_passed, ext_primary_fixed_passed, ext_ld_fallbacks, ext_fallback_count
        nonlocal ext_max_l1, ext_max_l1_k, ext_min_q, ext_min_q_k
        nonlocal ext_min_d2_post, ext_min_d2_post_k
        nonlocal ext_min_d2_ratio, ext_min_d2_ratio_k
        nonlocal ext_min_core_mass, ext_min_core_mass_k
        nonlocal ext_min_surplus, ext_min_surplus_k
        nonlocal ext_min_triple_sum_gap, ext_max_num_emitted
        if ok:
            ext_passed += 1
            if met["used_ld_fallback"]:
                ext_ld_fallbacks += 1
            if met["used_primary_fixed"]:
                ext_primary_fixed_passed += 1
            else:
                ext_fallback_count += 1
                if len(ext_fallback_sample) < 100:
                    ext_fallback_sample.append({"k": k, "config_used": met["config_used"]})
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
            if met["num_emitted"] > ext_max_num_emitted:
                ext_max_num_emitted = met["num_emitted"]
        else:
            ext_failed.append(k)
            print(f"[FAIL] k={k} info={met}", flush=True)

    done = 0
    for c_lo in range(k_lo, k_hi + 1, args.chunk_size):
        c_hi = min(c_lo + args.chunk_size - 1, k_hi)
        ck = f"{c_lo}_{c_hi}"
        tc0 = time.time()
        ks = list(range(c_lo, c_hi + 1))
        if n_workers > 1:
            with mp.Pool(processes=n_workers) as pool:
                for k, ok, met in pool.imap_unordered(verify_one_k_c, ks, chunksize=64):
                    done += 1
                    record_result(k, ok, met)
                    if done % 1000 == 0 or done == total_tested:
                        elapsed = time.time() - t0
                        print(
                            f"[progress {done}/{total_tested}] {ext_passed}/{done} passed "
                            f"(primary={ext_primary_fixed_passed}, ld_fb={ext_ld_fallbacks}, "
                            f"max_L1={ext_max_l1:.2e}, min_d2r={ext_min_d2_ratio:.6f}, "
                            f"failed={len(ext_failed)}) in {elapsed:.2f}s",
                            flush=True,
                        )
        else:
            for k in ks:
                _, ok, met = verify_one_k_c(k)
                done += 1
                record_result(k, ok, met)
                if done % 1000 == 0 or done == total_tested:
                    elapsed = time.time() - t0
                    print(
                        f"[progress {done}/{total_tested}] {ext_passed}/{done} passed "
                        f"(primary={ext_primary_fixed_passed}, ld_fb={ext_ld_fallbacks}, "
                        f"max_L1={ext_max_l1:.2e}, min_d2r={ext_min_d2_ratio:.6f}, "
                        f"failed={len(ext_failed)}) in {elapsed:.2f}s",
                        flush=True,
                    )
        chunk_runtimes[ck] = round(time.time() - tc0, 3)
        print(f"[chunk {ck}] completed in {chunk_runtimes[ck]:.3f}s", flush=True)

    ext_failed.sort()
    ext_fallback_sample.sort(key=lambda d: d["k"])
    runtime = round(time.time() - t0, 3)
    sorted_by_config = dict(sorted(ext_by_config.items(), key=lambda kv: -kv[1]))

    out = {
        "k_range": [k_lo, k_hi],
        "total_tested": total_tested,
        "passed": ext_passed,
        "failed_ks": ext_failed,
        "workers_used": n_workers,
        "dp_threshold": _DP_THRESH,
        "dp_threshold_accuracy_vs_1e300": dp_acc,
        "backend": (
            "Full-pipeline C (-O3 -march=native -ffp-contract=off -shared -fPIC -lm) "
            "restrict DP (p >= 1e-60) + exact width==1 base case + two-pass double-then-long-double "
            "Steps 1-4 (s15=True incl. Stage 7 & Stage 8, R23 hit-count promoted) + "
            "independent marginal L1 verifier + 80-digit Decimal exact n (w/ exact integer-power fallback)"
        ),
        "crosscheck_vs_round23": crosscheck,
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
        "ld_fallback_count": ext_ld_fallbacks,
        "ld_fallback_rate": round(ext_ld_fallbacks / total_tested, 6),
        "fallback_count": ext_fallback_count,
        "fallback_sample_first_100": ext_fallback_sample,
        "passed_by_k_mod_3": ext_by_mod3,
        "passed_by_config": sorted_by_config,
        "num_distinct_configs_used": len(sorted_by_config),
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
        "max_num_emitted_triples": ext_max_num_emitted,
        "all_passed_l1_lt_1e12": (ext_passed == total_tested and ext_max_l1 < 1e-12),
        "all_passed_strict_checks": (
            ext_passed == total_tested
            and ext_max_l1 < 1e-12
            and ext_min_q > 0
            and ext_min_d2_post > 0
            and ext_min_d2_ratio > 0
            and ext_min_core_mass > 0
            and ext_min_surplus > 0
            and ext_min_triple_sum_gap == 0
        ),
        "frontier_4_to_100000_prior": 99997,
        "frontier_4_to_125000_total": 99997 + ext_passed,
        "chunk_runtimes_seconds": chunk_runtimes,
        "seconds": runtime,
    }

    out_path = args.out or os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "verify_v3_round24_frontier_100001_125000_results.json",
    )
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    print(f"\n=== ROUND 24 SUMMARY ({k_lo} <= k <= {k_hi}) ===")
    print(f"Passed: {ext_passed}/{total_tested} (failed={ext_failed})")
    print(f"Single-fixed config:     {ext_primary_fixed_passed}/{total_tested} ({100.0 * ext_primary_fixed_passed / total_tested:.2f}%)")
    print(f"long double fallbacks:   {ext_ld_fallbacks} ({100.0 * ext_ld_fallbacks / total_tested:.3f}%)")
    print(f"Fallback configs used:   {ext_fallback_count}")
    print(f"k % 3 breakdown:         {ext_by_mod3}")
    print(f"max_marginal_l1_err:     {ext_max_l1:.3e} (at k={ext_max_l1_k})")
    print(f"min_d2_ratio:            {ext_min_d2_ratio:+.6f} (at k={ext_min_d2_ratio_k})")
    print(f"min_neg_d2_post:         {ext_min_d2_post:.6e} (at k={ext_min_d2_post_k})")
    print(f"min_q_post_peel:         {ext_min_q:.6e} (at k={ext_min_q_k})")
    print(f"min_core_mass:           {ext_min_core_mass:.6f} (at k={ext_min_core_mass_k})")
    print(f"min_surplus_q_minus_k:   {ext_min_surplus:+.6f} (at k={ext_min_surplus_k})")
    print(f"min_triple_sum_minus_k:  {ext_min_triple_sum_gap}")
    print(f"max_num_emitted_triples: {ext_max_num_emitted}")
    print(f"Runtime:                 {runtime:.3f}s")
    print(f"Results written to:      {out_path}")


if __name__ == "__main__":
    main()
