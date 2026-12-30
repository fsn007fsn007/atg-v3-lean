#!/usr/bin/env python3
"""
ATG Version 3 — Round 20 (Arm B): Extended Contiguous Zero-Gap Frontier for l = 3
Verifies ALL 15,000 consecutive integers 10,001 <= k <= 25,000 using the
Round 12/13/15/18/19 Step 1.5 far-tail opposite-tail pre-peeling Zero-LP 3-copy
certificate builder.

Extends the 100% contiguous zero-gap verified l = 3 frontier from:
  4 <= k <= 10,000 (9,997/9,997)
to:
  4 <= k <= 25,000 (24,997/24,997)

Performance & rigor architecture:
  - Self-contained runtime-compiled C (-O3 -shared -fPIC -lm) library implementing:
      1. Banded exact float64 occupancy DP (active band p >= 1e-300).
      2. Full Steps 1, 1.5a, 1.5b, 2, 3, and 4 (decompose_concave_core_3cm)
         constructive Zero-LP 3-copy certificate generator.
      3. Independent per-triple assertion & marginal-L1 verifier:
         For EVERY emitted triple (a, b, c, w), sorts a <= b <= c, asserts
         0 <= a <= b <= c <= k, a + b + c >= k, w > 0.0, and accumulates
         marg[a] += w; marg[b] += w; marg[c] += w independently from scratch
         to compute exact l1_err = sum_x |marg[x] - p_orig[x]| < 1e-12.
  - Exact n = floor(ln 3 / ln(k/(k-1))) verified in Python using exact
    arbitrary-precision integer powers.
  - Cross-checked against the pure Python Round 19 verifier on checkpoints
    k = 5001, 10000, 10001, 15000, 20000, 25000.
  - Multiprocessing across available CPU cores.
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

import numpy as np

# ---------------------------------------------------------------------------
# Exact config table (matches Round 19 Stage 1, 2, 3, 4 verbatim + Stage 5)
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
    """Return list of dicts with config parameters matching Round 19 verbatim."""
    configs = []

    # Stage 1: Primary grid (12 configs; idx 0 is the single primary fixed config)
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
        configs.append({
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

    # Stage 2: Pure Round 11 quadratic kernel without Step 1.5
    for alpha in [0.80, 0.85, 0.75, 0.90, 0.70]:
        for cap_frac in [0.75, 0.78, 0.82, 0.85, 0.72, 0.90]:
            configs.append({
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
        # Stage 4: Round 19 additions
        (True, KERNEL_QUADRATIC, 0.999, 0.65, 0.90, 0.50),
        (True, KERNEL_QUADRATIC, 0.999, 0.65, 0.85, 0.50),
        (True, KERNEL_QUADRATIC, 0.999, 0.65, 0.80, 0.55),
        (True, KERNEL_QUADRATIC, 0.999, 0.60, 0.90, 0.50),
        (True, KERNEL_QUADRATIC, 0.999, 0.60, 0.85, 0.55),
        (True, KERNEL_QUADRATIC, 0.999, 0.80, 0.75, 0.95),
        (True, KERNEL_QUADRATIC, 0.999, 0.90, 0.85, 0.50),
    ]
    for use_15, kernel, sk_scale, alpha, cap_frac, h2_frac in stage3_grid:
        kname = _KERNEL_NAMES[kernel]
        configs.append({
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

    # Stage 5: Round 20 extended fallback grid for ultra-tight k in [10001, 25000]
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
        configs.append({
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

    # Stage 6: Round 20 ultra-tight boundary configs certifying all remaining 21 cases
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
        configs.append({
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

    return configs


CONFIGS = _build_configs()


# ---------------------------------------------------------------------------
# Self-contained C (-O3 -shared -fPIC -lm) library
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
    long double *marg;
    double *s_skirt;
    double *s2_skirt;
    double *vals_trim;
    double *peel_ws;
    int32_t *outer_xs;
    double *A_work;
    double *T_work;
    double *g_work;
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
    int32_t cap = max_k + 8;
    ws->cap = cap;
    ws->p_orig    = (double *)malloc((size_t)cap * sizeof(double));
    ws->buf_a     = (double *)malloc((size_t)cap * sizeof(double));
    ws->buf_b     = (double *)malloc((size_t)cap * sizeof(double));
    ws->q         = (double *)malloc((size_t)cap * sizeof(double));
    ws->marg      = (long double *)malloc((size_t)cap * sizeof(long double));
    ws->s_skirt   = (double *)malloc((size_t)cap * sizeof(double));
    ws->s2_skirt  = (double *)malloc((size_t)cap * sizeof(double));
    ws->vals_trim = (double *)malloc((size_t)cap * sizeof(double));
    ws->peel_ws   = (double *)malloc((size_t)cap * sizeof(double));
    ws->outer_xs  = (int32_t *)malloc((size_t)cap * sizeof(int32_t));
    ws->A_work    = (double *)malloc((size_t)(cap * 2) * sizeof(double));
    ws->T_work    = (double *)malloc((size_t)(cap * 2) * sizeof(double));
    ws->g_work    = (double *)malloc((size_t)cap * sizeof(double));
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
    free(ws->marg);
    free(ws->s_skirt);
    free(ws->s2_skirt);
    free(ws->vals_trim);
    free(ws->peel_ws);
    free(ws->outer_xs);
    free(ws->A_work);
    free(ws->T_work);
    free(ws->g_work);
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

void occupancy_dp_banded(int32_t k, int32_t n, double *p_out, double *buf_a, double *buf_b) {
    double *p = buf_a;
    double *nxt = buf_b;
    const double inv_k = 1.0 / (double)k;
    int32_t lo = 0, hi = 0;
    const double thresh = 1e-300;

    p[0] = 1.0;

    for (int32_t step = 1; step <= n; ++step) {
        int32_t nlo = lo;
        int32_t nhi = (hi + 1 < k) ? (hi + 1) : k;
        if (step < nhi) {
            nhi = step;
        }
        if (nlo == 0) {
            nxt[0] = 0.0;
            nlo = 1;
        } else {
            nxt[nlo - 1] = 0.0;
        }
        p[hi + 1] = 0.0;
        if (lo > 0) {
            p[lo - 1] = 0.0;
        }

        const double kp1 = (double)k + 1.0;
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

        double *tmp = p;
        p = nxt;
        nxt = tmp;
    }

    memset(p_out, 0, (size_t)(k + 1) * sizeof(double));
    for (int32_t j = lo; j <= hi; ++j) {
        p_out[k - j] = p[j];
    }
}

/* Independent triple verifier & marginal accumulator.
   Checks 0 <= a <= b <= c <= k, a + b + c >= k, w > 0.0 for EVERY emitted triple. */
typedef struct {
    int32_t k;
    long double *marg;
    int32_t min_triple_sum;
    int32_t num_emitted;
    int32_t valid;
} Verifier;

static inline void emit_triple(Verifier *vf, int32_t a, int32_t b, int32_t c, double w) {
    if (w <= 1e-18) {
        return;
    }
    int32_t t;
    if (a > b) { t = a; a = b; b = t; }
    if (b > c) { t = b; b = c; c = t; }
    if (a > b) { t = a; a = b; b = t; }

    if (a < 0 || c > vf->k || !(a <= b && b <= c)) {
        vf->valid = 0;
        return;
    }
    int32_t s = a + b + c;
    if (s < vf->k) {
        vf->valid = 0;
        return;
    }
    if (!(w > 0.0)) {
        vf->valid = 0;
        return;
    }
    if (s < vf->min_triple_sum) {
        vf->min_triple_sum = s;
    }
    long double wl = (long double)w;
    vf->marg[a] += wl;
    vf->marg[b] += wl;
    vf->marg[c] += wl;
    vf->num_emitted += 1;
}

static inline void emit_convolved_uniform(
    Verifier *vf, int32_t r,
    int32_t z1, int32_t z2, int32_t z3,
    double total_weight
) {
    if (total_weight <= 1e-18) return;
    int32_t n_rows = 2 * r + 1;
    double w_each = total_weight / (9.0 * (double)n_rows);
    if (w_each <= 1e-18) return;

    int32_t shifts[3][3] = {
        {z1, z2, z3},
        {z2, z3, z1},
        {z3, z1, z2}
    };
    for (int sh = 0; sh < 3; ++sh) {
        int32_t s1 = shifts[sh][0];
        int32_t s2 = shifts[sh][1];
        int32_t s3 = shifts[sh][2];
        for (int32_t j = 0; j <= r; ++j) {
            int32_t y1 = j - r;
            int32_t y2 = j;
            int32_t y3 = r - 2 * j;
            emit_triple(vf, y1 + s1, y2 + s2, y3 + s3, w_each);
        }
        for (int32_t j = 0; j < r; ++j) {
            int32_t y1 = j + 1;
            int32_t y2 = j - r;
            int32_t y3 = r - 1 - 2 * j;
            emit_triple(vf, y1 + s1, y2 + s2, y3 + s3, w_each);
        }
    }
}

/* Decompose a decreasing 3-copy mass array A[0..S] with exact sum S (shifted by shift).
   Uses long double (80-bit on x86_64) internally to prevent float64 cancellation
   at tight flat-tail steps (e.g. cur_S=3 where C_val = 0 mathematically).
   If reflect_mode == 1, emits reflected triples (ref_base - c, ref_base - b, ref_base - a). */
static int decompose_decreasing_3cm(
    Workspace *ws, Verifier *vf,
    const long double *A_in, int32_t S, int32_t shift,
    int32_t reflect_mode, int32_t ref_base
) {
    long double *A = (long double *)ws->A_work; /* allocated >= cap*2 doubles; S <= 200 */
    long double *T = (long double *)ws->T_work;
    int32_t *ta = ws->tri_a;
    int32_t *tb = ws->tri_b;
    int32_t *tc = ws->tri_c;

    /* Ensure capacity: ws->A_work has cap*2 doubles; we need (S+1) long doubles.
       Since sizeof(long double) <= 2*sizeof(double) and S <= 2*width << cap, this fits. */
    memcpy(A, A_in, (size_t)(S + 1) * sizeof(long double));
    int32_t cur_S = S;
    int32_t cur_shift = shift;

    while (1) {
        long double tot = 0.0L;
        for (int32_t i = 0; i <= cur_S; ++i) {
            tot += A[i];
        }
        if (tot <= 1e-16L) {
            break;
        }
        if (cur_S == 0) {
            int32_t a = cur_shift;
            if (reflect_mode) a = ref_base - a;
            emit_triple(vf, a, a, a, (double)(A[0] / 3.0L));
            break;
        }
        if (cur_S == 1) {
            int32_t a = cur_shift, b = cur_shift, c = cur_shift + 1;
            if (reflect_mode) {
                emit_triple(vf, ref_base - c, ref_base - b, ref_base - a, (double)A[1]);
            } else {
                emit_triple(vf, a, b, c, (double)A[1]);
            }
            break;
        }
        if (cur_S == 2) {
            if (reflect_mode) {
                emit_triple(vf, ref_base - (cur_shift + 2), ref_base - cur_shift, ref_base - cur_shift, (double)A[2]);
                emit_triple(vf, ref_base - (cur_shift + 1), ref_base - (cur_shift + 1), ref_base - cur_shift, (double)(A[1] / 2.0L));
            } else {
                emit_triple(vf, cur_shift, cur_shift, cur_shift + 2, (double)A[2]);
                emit_triple(vf, cur_shift, cur_shift + 1, cur_shift + 1, (double)(A[1] / 2.0L));
            }
            break;
        }

        long double C_val = A[0] - 2.0L * A[cur_S] - A[cur_S - 1];
        if (C_val < -1e-13L * tot) {
            return 0;
        }
        if (C_val <= 1e-15L * tot) {
            long double b0 = A[cur_S];
            long double b1 = A[cur_S - 1];
            if (reflect_mode) {
                emit_triple(vf, ref_base - (cur_shift + cur_S), ref_base - cur_shift, ref_base - cur_shift, (double)b0);
                emit_triple(vf, ref_base - (cur_shift + cur_S - 1), ref_base - (cur_shift + 1), ref_base - cur_shift, (double)b1);
            } else {
                emit_triple(vf, cur_shift, cur_shift, cur_shift + cur_S, (double)b0);
                emit_triple(vf, cur_shift, cur_shift + 1, cur_shift + cur_S - 1, (double)b1);
            }
            A[0] -= 2.0L * b0 + b1;
            A[1] -= b1;
            A[cur_S - 1] = 0.0L;
            A[cur_S] = 0.0L;
            /* Shift A[1..cur_S-2] down to A[0..cur_S-3] */
            memmove(A, A + 1, (size_t)(cur_S - 2) * sizeof(long double));
            cur_shift += 1;
            cur_S -= 3;
            continue;
        }

        int32_t M = -1;
        long double thresh_M = 1e-16L * tot;
        for (int32_t i = cur_S; i >= 0; --i) {
            if (A[i] > thresh_M) {
                M = i;
                break;
            }
        }
        if (M <= 0) {
            break;
        }

        memset(T, 0, (size_t)(cur_S + 1) * sizeof(long double));
        int32_t cnt = 0;
        if (cur_S < 2 * M) {
            int32_t r = cur_S - M;
            cnt = M - r + 1;
            for (int32_t i = 0; i < cnt; ++i) {
                int32_t a = 0, b = r + i, c = M - i;
                ta[i] = a; tb[i] = b; tc[i] = c;
                T[a] += 1.0L;
                T[b] += 1.0L;
                T[c] += 1.0L;
            }
        } else {
            int32_t r = cur_S - 2 * M;
            cnt = M - r + 1;
            for (int32_t i = 0; i < cnt; ++i) {
                int32_t a = r + i, b = M - i, c = M;
                ta[i] = a; tb[i] = b; tc[i] = c;
                T[a] += 1.0L;
                T[b] += 1.0L;
                T[c] += 1.0L;
            }
        }

        long double C_T = T[0] - 2.0L * T[cur_S] - T[cur_S - 1];
        long double b_A = (C_T > 0.0L) ? fminl(A[M] / T[M], C_val / C_T) : (A[M] / T[M]);
        if (b_A <= 0.0L) {
            return 0;
        }
        double b_Ad = (double)b_A;
        for (int32_t i = 0; i < cnt; ++i) {
            if (reflect_mode) {
                emit_triple(
                    vf,
                    ref_base - (cur_shift + tc[i]),
                    ref_base - (cur_shift + tb[i]),
                    ref_base - (cur_shift + ta[i]),
                    b_Ad
                );
            } else {
                emit_triple(vf, cur_shift + ta[i], cur_shift + tb[i], cur_shift + tc[i], b_Ad);
            }
        }
        long double thresh_z = 1e-17L * tot;
        for (int32_t idx = 0; idx <= cur_S; ++idx) {
            A[idx] -= b_A * T[idx];
            if (fabsl(A[idx]) < thresh_z) {
                A[idx] = 0.0L;
            }
        }
    }
    return 1;
}

static int decompose_concave_core_3cm(
    Workspace *ws, Verifier *vf,
    double *f, int32_t len, int32_t lo_x, int32_t S_core
) {
    int32_t lo = 0, hi = len - 1;
    int32_t S = S_core - 3 * lo_x;
    long double *g = (long double *)ws->buf_b; /* reuse buf_b (done with DP) */
    long double *g_pad = (long double *)ws->buf_a; /* reuse buf_a (done with DP) */

    while (1) {
        double tot = 0.0;
        for (int32_t i = lo; i <= hi; ++i) {
            tot += f[i];
        }
        if (tot <= 1e-16) {
            break;
        }
        double thresh = 1e-16 * tot;
        while (lo <= hi && f[lo] <= thresh) {
            f[lo] = 0.0;
            ++lo;
        }
        while (hi >= lo && f[hi] <= thresh) {
            f[hi] = 0.0;
            --hi;
        }
        if (lo > hi) {
            break;
        }
        int32_t width = hi - lo;
        if (width == 0) {
            emit_triple(vf, lo_x + lo, lo_x + lo, lo_x + lo, f[lo] / 3.0);
            break;
        }
        if (width == 1) {
            int32_t rem_S = S - 3 * lo;
            double tot_loc = f[lo] + f[lo + 1];
            if (rem_S == 1) {
                emit_triple(vf, lo_x + lo, lo_x + lo, lo_x + lo + 1, tot_loc / 3.0);
            } else if (rem_S == 2) {
                emit_triple(vf, lo_x + lo, lo_x + lo + 1, lo_x + lo + 1, tot_loc / 3.0);
            } else if (rem_S == 0) {
                emit_triple(vf, lo_x + lo, lo_x + lo, lo_x + lo, tot_loc / 3.0);
            } else {
                emit_triple(vf, lo_x + lo + 1, lo_x + lo + 1, lo_x + lo + 1, tot_loc / 3.0);
            }
            break;
        }

        int32_t S_loc = S - 3 * lo;
        if (S_loc < width || S_loc > 2 * width) {
            return 0;
        }

        if (2 * S_loc <= 3 * width) {
            long double beta = (2.0L * (long double)S_loc) / (3.0L * (long double)width * (long double)(width + 1));
            long double alpha = 1.0L - (long double)width * beta;
            g[0] = alpha;
            for (int32_t i = 1; i <= width; ++i) g[i] = beta;
            long double k1 = fminl((long double)f[lo] / g[0], (long double)f[hi] / g[width]);
            for (int32_t i = 0; i <= width; ++i) g_pad[i] = k1 * g[i];
            for (int32_t i = width + 1; i <= S_loc; ++i) g_pad[i] = 0.0L;
            if (!decompose_decreasing_3cm(ws, vf, g_pad, S_loc, lo_x + lo, 0, 0)) {
                return 0;
            }
            for (int32_t i = 0; i <= width; ++i) {
                f[lo + i] -= (double)(k1 * g[i]);
            }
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
            if (!decompose_decreasing_3cm(ws, vf, g_pad, S_ref, 0, 1, ref_base)) {
                return 0;
            }
            for (int32_t i = 0; i <= width; ++i) {
                f[lo + i] -= (double)(k1 * g[i]);
            }
        }
    }
    return 1;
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

void compute_dp_and_setup(
    Workspace *ws, int32_t k, int32_t n,
    double *out_mean, double *out_sig,
    int32_t *out_m, double *out_w0, double *out_w1,
    int32_t *out_S_target,
    int32_t *out_nz_lo, int32_t *out_nz_hi
) {
    occupancy_dp_banded(k, n, ws->p_orig, ws->buf_a, ws->buf_b);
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

int evaluate_config_c(
    Workspace *ws, int32_t k, int32_t n,
    double mean, int32_t m, double w0, double w1,
    int32_t S_target, int32_t q_nz_lo, int32_t q_nz_hi,
    int32_t j0, int32_t lo_x, int32_t hi_x,
    double skirt_scale, double cap_frac,
    double s2_scale, double h2_frac,
    int32_t use_step15, int32_t kernel,
    EvalResult *res
) {
    memset(res, 0, sizeof(EvalResult));
    res->k = k;
    res->n = n;
    res->j0 = j0;
    res->lo_x = lo_x;
    res->hi_x = hi_x;
    res->N_width = hi_x - lo_x;

    double *q = ws->q;
    double *s_skirt = ws->s_skirt;
    double *s2_skirt = ws->s2_skirt;
    memcpy(q, ws->p_orig, (size_t)(k + 1) * sizeof(double));
    memset(s_skirt, 0, (size_t)(k + 1) * sizeof(double));
    memset(s2_skirt, 0, (size_t)(k + 1) * sizeof(double));

    /* Setup skirt_shifts */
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

    /* Independent verifier initialized with fresh zeroed marginal array */
    memset(ws->marg, 0, (size_t)(k + 1) * sizeof(long double));
    Verifier vf;
    vf.k = k;
    vf.marg = ws->marg;
    vf.min_triple_sum = 3 * k + 10;
    vf.num_emitted = 0;
    vf.valid = 1;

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
            if (w0 > 0.0) {
                double ws0 = w0 * sj;
                q[m - j] -= ws0;
                q[m + j] -= ws0;
            }
            if (w1 > 0.0) {
                double ws1 = w1 * sj;
                q[m + 1 - j] -= ws1;
                q[m + 1 + j] -= ws1;
            }
        }
    }

    /* Step 1.5a: Second residual convolved-uniform symmetric skirt on q */
    int32_t s2_z1 = m, s2_z2 = m, s2_z3 = m;
    int32_t s2_n = 0;
    int32_t s2_zs[2];
    double s2_wz[2];
    double h2_val = 0.0;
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
        for (int32_t x = lo_x + 1; x <= hi_x; ++x) {
            if (q[x] < core_min_pre) core_min_pre = q[x];
        }
        double h2_cand = (core_min_pre > 0.0) ? (h2_frac * core_min_pre) : 0.0;
        h2_val = fmin(s2_skirt[j0 + 1], h2_cand);
        for (int32_t j = j0 + 1; j <= max_j2; ++j) {
            if (s2_skirt[j] > h2_val) s2_skirt[j] = h2_val;
        }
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
                    q[z - j] -= wsz;
                    q[z + j] -= wsz;
                }
            }
        }
    }

    /* Pre-peel diagnostics */
    double min_q_pre_peel = q[lo_x];
    for (int32_t x = lo_x + 1; x <= hi_x; ++x) {
        if (q[x] < min_q_pre_peel) min_q_pre_peel = q[x];
    }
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

    /* Step 1.5b: Far-tail opposite-tail pre-peeling for points where a_lo > a_hi */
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
                            if (f_y < max_frac) {
                                max_frac = f_y;
                                sat = 1;
                            }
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
                            q[y] -= alloc;
                            q[c] -= alloc;
                            emit_triple(&vf, x, c, y, alloc);
                            used += alloc;
                            step15b_mass += alloc;
                        }
                        if (q[y] > 1e-18) {
                            ws->act_c[nnxt] = c;
                            ws->act_y[nnxt] = y;
                            ws->act_w[nnxt] = w;
                            ++nnxt;
                        }
                    }
                    rem_wx -= used;
                    nact = nnxt;
                    if (!sat || used <= 0.0) break;
                }
                q[x] = (rem_wx > 0.0) ? rem_wx : 0.0;
            }

            /* Residual ultra-far-tail cleanup for left-tail points */
            wx = q[x];
            if (wx > 0.0 && x < lo_x) {
                int32_t y_lo = (hi_x + 1 > rem - k) ? (hi_x + 1) : (rem - k);
                int32_t y_hi = (k < rem - lo_x) ? k : (rem - lo_x);
                for (int32_t y = y_lo; y <= y_hi; ++y) {
                    if (wx <= 0.0) break;
                    int32_t c = rem - y;
                    if (c < 0 || c > k || c == x || c == y) continue;
                    double qy = q[y];
                    double qc = q[c];
                    double avail = (wx < qy) ? wx : qy;
                    if (qc < avail) avail = qc;
                    if (avail > 0.0) {
                        q[x] -= avail;
                        q[y] -= avail;
                        q[c] -= avail;
                        emit_triple(&vf, x, c, y, avail);
                        wx -= avail;
                        step15b_mass += avail;
                    }
                }
            }
        }
    }
    res->step15b_mass = step15b_mass;

    /* Step 2: Remaining outer-tail peeling with symmetric kernel */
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
                emit_triple(&vf, x, a, rem - a, wa);
            }
        } else {
            int32_t a1 = rem / 2;
            if (rem < 0 && (rem % 2 != 0)) a1 -= 1; /* floor division */
            int32_t a2 = rem - a1;
            if (0 <= a1 && a2 <= k && ((a1 != a2 && q[a1] >= wx && q[a2] >= wx) || (a1 == a2 && q[a1] >= 2.0 * wx))) {
                q[x] = 0.0;
                q[a1] -= wx;
                q[a2] -= wx;
                emit_triple(&vf, x, a1, a2, wx);
            } else if (x > hi_x && x + 2 * lo_x >= S_target) {
                q[x] = 0.0;
                q[lo_x] -= 2.0 * wx;
                emit_triple(&vf, x, lo_x, lo_x, wx);
            } else if (x < lo_x && x + 2 * hi_x >= S_target) {
                q[x] = 0.0;
                q[hi_x] -= 2.0 * wx;
                emit_triple(&vf, x, hi_x, hi_x, wx);
            } else {
                ok_peel = 0;
                break;
            }
        }
    }

    int outer_neg = 0;
    for (int32_t x = 0; x < lo_x; ++x) if (q[x] < -1e-15) { outer_neg = 1; break; }
    if (!outer_neg) {
        for (int32_t x = hi_x + 1; x <= k; ++x) if (q[x] < -1e-15) { outer_neg = 1; break; }
    }
    int outer_ok = ok_peel && !outer_neg;

    double min_q_post_peel = q[lo_x];
    for (int32_t x = lo_x + 1; x <= hi_x; ++x) {
        if (q[x] < min_q_post_peel) min_q_post_peel = q[x];
    }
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
    for (int32_t x = lo_x; x <= hi_x; ++x) {
        tot_q += q[x];
        sum_xq += (double)x * q[x];
    }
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

    /* Step 3: Right-endpoint surplus trim */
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
        if (denom <= 0.0 || cur_hi_idx < 1) {
            ok_trim = 0;
            break;
        }
        double need = surplus_num / denom;
        if (need <= ws->vals_trim[cur_hi_idx]) {
            ws->vals_trim[cur_hi_idx] -= need;
            ws->trim_x[n_trim] = cur_x;
            ws->trim_x_w[n_trim] = need / 3.0;
            ++n_trim;
            surplus_num = 0.0;
        } else {
            double take = ws->vals_trim[cur_hi_idx];
            ws->vals_trim[cur_hi_idx] = 0.0;
            ws->trim_x[n_trim] = cur_x;
            ws->trim_x_w[n_trim] = take / 3.0;
            ++n_trim;
            surplus_num -= take * denom;
            cur_hi_idx -= 1;
        }
    }
    if (!ok_trim) {
        res->fail_stage = 3;
        return 0;
    }

    /* Emit Step 1 convolved-uniform skirt into independent verifier */
    int32_t max_j_nz = j0;
    for (int32_t j = j0 + 1; j <= max_j; ++j) if (s_skirt[j] > 0.0) max_j_nz = j;
    for (int32_t r = j0; r <= max_j_nz; ++r) {
        double h_r = (r == j0) ? h0 : s_skirt[r];
        double h_next = (r + 1 <= max_j) ? s_skirt[r + 1] : 0.0;
        double delta = h_r - h_next;
        if (delta > 1e-18) {
            double mass_u = delta * (double)(2 * r + 1);
            for (int32_t sh = 0; sh < n_shifts; ++sh) {
                emit_convolved_uniform(
                    &vf, r, shift_t[sh][0], shift_t[sh][1], shift_t[sh][2],
                    mass_u * shift_wt[sh]
                );
            }
        }
    }

    /* Emit Step 1.5a convolved-uniform residual skirt into independent verifier */
    if (use_step15 && h2_val > 0.0) {
        int32_t max_j2_nz = j0;
        for (int32_t j = j0 + 1; j <= max_j2; ++j) if (s2_skirt[j] > 0.0) max_j2_nz = j;
        for (int32_t r = j0; r <= max_j2_nz; ++r) {
            double h_r = (r == j0) ? h2_val : s2_skirt[r];
            double h_next = (r + 1 <= max_j2) ? s2_skirt[r + 1] : 0.0;
            double delta = h_r - h_next;
            if (delta > 1e-18) {
                double mass_u = delta * (double)(2 * r + 1);
                emit_convolved_uniform(&vf, r, s2_z1, s2_z2, s2_z3, mass_u);
            }
        }
    }

    /* Emit Step 3 trim triples into independent verifier */
    for (int32_t i = 0; i < n_trim; ++i) {
        int32_t cx = ws->trim_x[i];
        emit_triple(&vf, cx, cx, cx, ws->trim_x_w[i]);
    }

    /* Step 4: Decompose concave core and emit every triple into independent verifier */
    if (!decompose_concave_core_3cm(ws, &vf, ws->vals_trim, core_len, lo_x, S0)) {
        res->fail_stage = 4;
        return 0;
    }

    if (!vf.valid) {
        res->fail_stage = 5;
        return 0;
    }

    /* Independent marginal L1 error check from scratch against p_orig */
    long double l1_err = 0.0L;
    for (int32_t x = 0; x <= k; ++x) {
        l1_err += fabsl(vf.marg[x] - (long double)ws->p_orig[x]);
    }
    res->min_triple_sum = vf.min_triple_sum;
    res->num_emitted = vf.num_emitted;
    res->l1_err = (double)l1_err;
    res->ok = (l1_err < 1e-12) ? 1 : 0;
    if (!res->ok) {
        res->fail_stage = 6;
    }
    return res->ok;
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


def _load_c_lib():
    """Compile and load the self-contained C library once per process."""
    global _C_LIB
    if _C_LIB is not None:
        return _C_LIB
    script_dir = os.path.dirname(os.path.abspath(__file__))
    c_path = os.path.join(script_dir, "_cert_r20.c")
    so_path = os.path.join(script_dir, "_cert_r20.so")
    if not os.path.exists(so_path):
        with open(c_path, "w") as f:
            f.write(_C_SOURCE)
        cmd = ["gcc", "-O3", "-march=native", "-ffp-contract=off", "-shared", "-fPIC", c_path, "-o", so_path, "-lm"]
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
        ctypes.c_int32, ctypes.c_int32,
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

    lib.evaluate_config_c.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32,
        ctypes.c_double, ctypes.c_int32,
        ctypes.c_double, ctypes.c_double,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double,
        ctypes.c_int32, ctypes.c_int32,
        ctypes.POINTER(CEvalResult),
    ]
    lib.evaluate_config_c.restype = ctypes.c_int
    _C_LIB = lib
    return lib


def _get_ws(min_k=26000):
    global _C_WS, _C_WS_CAP
    lib = _load_c_lib()
    if _C_WS is None or _C_WS_CAP < min_k:
        if _C_WS is not None:
            lib.ws_free(_C_WS)
        _C_WS_CAP = max(min_k, 26000)
        _C_WS = lib.ws_create(_C_WS_CAP)
    return lib, _C_WS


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


def verify_one_k_c(k):
    """Certify a single k using the C full-pipeline certifier + independent L1 check."""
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
        ws, k, n,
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
    for cfg in CONFIGS:
        j0 = max(2, int(round(cfg["alpha"] * sig)))
        lo_x = m - j0
        hi_x = m + hi_off + j0
        ok = lib.evaluate_config_c(
            ws, k, n,
            mean, m, w0, w1,
            S_target, q_nz_lo, q_nz_hi,
            j0, lo_x, hi_x,
            cfg["sk_scale"], cfg["cap_frac"],
            cfg["s2_scale"], cfg["h2_frac"],
            cfg["use_step15"], cfg["kernel"],
            ctypes.byref(res),
        )
        if ok:
            met = {
                "k": k,
                "n": n,
                "k_mod_3": k % 3,
                "config_used": cfg["label"],
                "used_primary_fixed": cfg["used_primary_fixed"],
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
            return k, True, met

    return k, False, {"k": k, "n": n, "last_fail_stage": int(res.fail_stage)}


def cross_check_vs_round19_python():
    """Cross-check C full-pipeline certifier against pure Python Round 19 verifier."""
    r19_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "verify_v3_round19_frontier_5001_10000.py")
    if not os.path.exists(r19_path):
        print(f"[Cross-check] SKIP: {r19_path} not found", flush=True)
        return {"skipped": True}

    spec = importlib.util.spec_from_file_location("r19_mod", r19_path)
    r19 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(r19)

    checkpoints = [5001, 10000, 10001, 15000, 20000, 25000]
    results = {}
    for k in checkpoints:
        _, ok_c, met_c = verify_one_k_c(k)
        _, ok_py, met_py = r19.verify_one_k(k)
        assert ok_c and ok_py, f"Mismatch pass status at k={k}: C={ok_c}, Py={ok_py}"
        assert met_c["n"] == met_py["n"], f"n mismatch at k={k}"
        assert met_c["config_used"] == met_py["config_used"], (
            f"config mismatch at k={k}: C={met_c['config_used']} vs Py={met_py['config_used']}"
        )
        d2_diff = abs(met_c["d2_ratio"] - met_py["d2_ratio"])
        cm_diff = abs(met_c["core_mass"] - met_py["core_mass"])
        assert d2_diff < 1e-9, f"d2_ratio diff {d2_diff} at k={k}"
        assert cm_diff < 1e-12, f"core_mass diff {cm_diff} at k={k}"
        assert met_c["l1_err"] < 1e-12 and met_py["l1_err"] < 1e-12, (
            f"L1 check failed at k={k}: C={met_c['l1_err']}, Py={met_py['l1_err']}"
        )
        results[str(k)] = {
            "n": met_c["n"],
            "config_used": met_c["config_used"],
            "c_d2_ratio": met_c["d2_ratio"],
            "py_d2_ratio": met_py["d2_ratio"],
            "d2_ratio_diff": d2_diff,
            "c_core_mass": met_c["core_mass"],
            "py_core_mass": met_py["core_mass"],
            "core_mass_diff": cm_diff,
            "c_l1_err": met_c["l1_err"],
            "py_l1_err": met_py["l1_err"],
            "c_num_emitted": met_c["num_emitted"],
            "py_num_triples_uniq": met_py["num_triples"],
        }
        print(
            f"[Cross-check] k={k} n={met_c['n']} cfg={met_c['config_used']} "
            f"d2_diff={d2_diff:.2e} core_diff={cm_diff:.2e} "
            f"c_L1={met_c['l1_err']:.3e} py_L1={met_py['l1_err']:.3e} OK",
            flush=True,
        )
    return {"all_exact_match": True, "checkpoints": results}


def run_spotcheck():
    _load_c_lib()
    t0 = time.time()
    spot_ks = [10001, 11667, 13334, 15000, 16667, 18334, 20000, 21667, 23334, 25000]
    passed = 0
    max_l1 = 0.0
    min_d2_ratio = 1e9
    min_core_mass = 1e9
    for k in spot_ks:
        _, ok, met = verify_one_k_c(k)
        status = "PASS" if ok else "FAIL"
        if ok:
            passed += 1
            max_l1 = max(max_l1, met["l1_err"])
            min_d2_ratio = min(min_d2_ratio, met["d2_ratio"])
            min_core_mass = min(min_core_mass, met["core_mass"])
            print(
                f"k={k} n={met['n']} {status} cfg={met['config_used']} "
                f"l1={met['l1_err']:.3e} d2r={met['d2_ratio']:.6f} "
                f"core_m={met['core_mass']:.6f} emitted={met['num_emitted']}",
                flush=True,
            )
        else:
            print(f"k={k} FAIL {met}", flush=True)
    dt = time.time() - t0
    print(
        f"\nQuick spotcheck: {passed}/{len(spot_ks)} passed | max_L1={max_l1:.3e} | "
        f"min_d2_ratio={min_d2_ratio:.6f} | min_core_mass={min_core_mass:.6f} | {dt:.3f}s"
    )
    assert passed == len(spot_ks) and max_l1 < 1e-12


def main():
    parser = argparse.ArgumentParser(description="Round 20 Arm B: Zero-LP l=3 frontier 10001..25000")
    parser.add_argument(
        "--quick-spotcheck", action="store_true",
        help="Verify 10 representative k values across [10001, 25000] and exit.",
    )
    parser.add_argument(
        "--skip-crosscheck", action="store_true",
        help="Skip cross-check against pure Python Round 19 verifier.",
    )
    parser.add_argument("--k-lo", type=int, default=10001, help="Start of k range (inclusive).")
    parser.add_argument("--k-hi", type=int, default=25000, help="End of k range (inclusive).")
    parser.add_argument(
        "--out", type=str, default=None,
        help="Output JSON filename (default: verify_v3_round20_frontier_10001_25000_results.json).",
    )
    args = parser.parse_args()

    # Compile C library once in parent process before spawning workers
    _load_c_lib()

    if args.quick_spotcheck:
        run_spotcheck()
        return

    crosscheck = {}
    if not args.skip_crosscheck:
        print("Cross-checking C full-pipeline certifier vs Python Round 19 on checkpoints...", flush=True)
        crosscheck = cross_check_vs_round19_python()

    t0 = time.time()
    k_lo, k_hi = args.k_lo, args.k_hi
    total_tested = k_hi - k_lo + 1
    n_workers = min(os.cpu_count() or 1, 8)
    print(
        f"Starting Round 20 verification for k in [{k_lo}, {k_hi}] "
        f"({total_tested} integers) using {n_workers} worker(s)...",
        flush=True,
    )

    ext_passed = 0
    ext_primary_fixed_passed = 0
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

    def record_result(k, ok, met):
        nonlocal ext_passed, ext_primary_fixed_passed, ext_fallback_count
        nonlocal ext_max_l1, ext_max_l1_k, ext_min_q, ext_min_q_k
        nonlocal ext_min_d2_post, ext_min_d2_post_k
        nonlocal ext_min_d2_ratio, ext_min_d2_ratio_k
        nonlocal ext_min_core_mass, ext_min_core_mass_k
        nonlocal ext_min_surplus, ext_min_surplus_k
        nonlocal ext_min_triple_sum_gap, ext_max_num_emitted
        if ok:
            ext_passed += 1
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

    ks = list(range(k_lo, k_hi + 1))
    if n_workers > 1:
        with mp.Pool(processes=n_workers) as pool:
            iterator = pool.imap_unordered(verify_one_k_c, ks, chunksize=64)
            done = 0
            for k, ok, met in iterator:
                done += 1
                record_result(k, ok, met)
                if done % 1500 == 0 or done == total_tested:
                    elapsed = time.time() - t0
                    print(
                        f"[progress {done}/{total_tested}] {ext_passed}/{done} passed "
                        f"(primary_fixed={ext_primary_fixed_passed}, max_L1={ext_max_l1:.2e}, "
                        f"min_d2r={ext_min_d2_ratio:.6f}, failed={len(ext_failed)}) in {elapsed:.2f}s",
                        flush=True,
                    )
    else:
        for done, k in enumerate(ks, start=1):
            _, ok, met = verify_one_k_c(k)
            record_result(k, ok, met)
            if done % 1500 == 0 or done == total_tested:
                elapsed = time.time() - t0
                print(
                    f"[progress {done}/{total_tested}] {ext_passed}/{done} passed "
                    f"(primary_fixed={ext_primary_fixed_passed}, max_L1={ext_max_l1:.2e}, "
                    f"min_d2r={ext_min_d2_ratio:.6f}, failed={len(ext_failed)}) in {elapsed:.2f}s",
                    flush=True,
                )

    ext_failed.sort()
    ext_fallback_sample.sort(key=lambda d: d["k"])
    runtime = round(time.time() - t0, 3)

    # Sort config breakdown descending by count
    sorted_by_config = dict(sorted(ext_by_config.items(), key=lambda kv: -kv[1]))

    out = {
        "k_range": [k_lo, k_hi],
        "total_tested": total_tested,
        "passed": ext_passed,
        "failed_ks": ext_failed,
        "workers_used": n_workers,
        "backend": "Full-pipeline C (-O3 -shared -fPIC -lm) DP + Steps 1-4 + independent L1 verifier",
        "crosscheck_vs_round19_python": crosscheck,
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
        "fallback_count": ext_fallback_count,
        "fallback_sample_first_100": ext_fallback_sample,
        "passed_by_k_mod_3": ext_by_mod3,
        "passed_by_config": sorted_by_config,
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
            and ext_min_triple_sum_gap >= 0
        ),
        "frontier_4_to_10000_prior": 9997,
        "frontier_4_to_25000_total": 9997 + ext_passed,
        "seconds": runtime,
    }

    out_path = args.out or os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "verify_v3_round20_frontier_10001_25000_results.json",
    )
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)

    print("\n=== ROUND 20 SUMMARY (10001 <= k <= 25000) ===")
    print(f"Passed: {ext_passed}/{total_tested} (failed={ext_failed})")
    print(
        f"Single-fixed config (alpha=0.75, cap_frac=0.90, h2_frac=0.50): "
        f"{ext_primary_fixed_passed}/{total_tested} ({100.0 * ext_primary_fixed_passed / total_tested:.2f}%)"
    )
    print(f"Fallback count:          {ext_fallback_count}")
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
    print(f"Frontier 4..25000:       {9997 + ext_passed}/24997")
    print(f"Results written to:      {out_path}")


if __name__ == "__main__":
    main()
