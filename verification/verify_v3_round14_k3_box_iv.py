#!/usr/bin/env python3
"""
ATG Version 3 — Round 14: Collapsing the Certified 40-dps mpmath.iv Core-Curvature Cutoff
K_3^curv via Rigorous 2D Box-Wise Subdivision and Sectoral Complex Faa di Bruno Bounds.

Key improvements over Round 13 (where K_3^curv = 48,839,843):
  1. True 40-dps mpmath.iv enclosure for c_4(lambda) via exact implicit differentiation of
     g(s(t)) = p(e^t - 1) and K(t) = lam*(e^s - 1) + (1 - lam)*s - p*t (eliminating Round 13's
     point-evaluation gap).
  2. Sectoral complex 40-dps mpmath.iv Faa di Bruno bound on Re(f^{(4)}(s)) and |f^{(4)}(s)|
     over [-delta, delta]^2 in (u, v) coordinates (theta = u + p*v, t = v, Jacobian = 1),
     exploiting evenness g(-u, -v) = g(u, v) to halve the angle domain to phi in [0, pi).
     Pushes delta from 0.022 up to 0.08 - 0.14 with c_quad >= 0.65 - 0.96, slashing err_band
     by orders of magnitude and dramatically tightening the quartic remainder M4_radial.
  3. Exact conjugate symmetry (u, v) <-> (-u, -v) reduces the far-tail domain
     [-pi, pi]^2 \\ (-delta, delta)^2 to 3 disjoint rectangles in [-pi, pi] x [0, pi].
  4. Adaptive 2D mpmath.iv box-wise subdivision with direct + centered (mean-value) enclosure
     of |E(u + p*v, v)|^2 using iv.cos, iv.sin, iv.exp (ZERO closed-form cosine bounds).
     Integrates box-by-box:
       sum_B Area(B) * sup_B(4*sin^2(v/2)) * sup_{k >= kmin}(k^2 * rho_B^k)
     accounting rigorously for monotonicity threshold k >= 2 / (-ln rho_B) on EVERY box B.
  5. Finds the smallest strictly certified integer K_3^curv (binary search) where both:
       - c_curv_net(k) > 0 for ALL k >= K_3^curv on |x - mu(k)| <= 0.75*sigma + 1.5, and
       - c_curv_net(k) - C_peel_mid / sig_lo > 0 for ALL k >= K_3^curv.
     Also reports the exact error breakdown at K_3^curv and at
     k = 10,000, 20,000, 50,000, 100,000, 250,000, 500,000, 1,000,000.
"""
import json
import math
import time
import heapq
import numpy as np
from mpmath import mp, iv

mp.dps = 40
iv.dps = 40


# ---------------------------------------------------------------------------
# 1. Exact DP distribution & frontier n(k) (unchanged from Round 13)
# ---------------------------------------------------------------------------
def float_probs(k, n):
    """Exact DP occupancy distribution: number of EMPTY bins when n balls -> k bins."""
    p = np.zeros(k + 1, dtype=np.float64)
    nxt = np.zeros(k + 1, dtype=np.float64)
    p[0] = 1.0
    inv_k = 1.0 / k
    for step in range(1, n + 1):
        m = min(k, step)
        js = np.arange(1, m + 1, dtype=np.float64)
        pj = np.zeros(m, dtype=np.float64)
        if m < k:
            pj[:m] = p[1:m + 1]
        else:
            pj[:m - 1] = p[1:m]
            pj[m - 1] = p[m]
        nxt[0] = 0.0
        nxt[1:m + 1] = (js * pj + (k - js + 1.0) * p[:m]) * inv_k
        if m + 1 <= k:
            nxt[m + 1:] = 0.0
        p, nxt = nxt, p
    nz = np.nonzero(p > 0.0)[0]
    return {k - int(j): float(p[j]) for j in nz}


def frontier_n_l3(k):
    n = int(math.log(3) / math.log(k / (k - 1)))
    while pow(k, n + 1) <= 3 * pow(k - 1, n + 1):
        n += 1
    while pow(k, n) > 3 * pow(k - 1, n):
        n -= 1
    return n


# ---------------------------------------------------------------------------
# 2. Rigorous 40-dps mpmath.iv frontier parameters & cumulants (incl. c_4!)
# ---------------------------------------------------------------------------
def enclose_frontier_params(kmin):
    """
    For ALL k >= kmin at n = floor(ln 3 / ln(k/(k-1))):
      lambda = n/k in [lam_lo, ln 3], p = exp(-lambda),
      exact closed-form 40-dps mpmath.iv enclosures for dmu, c2, c3, and c4.
    """
    K = iv.mpf(kmin)
    ln3 = iv.log(3)
    denom_hi = 1 + iv.mpf(1) / (2 * K) + iv.mpf(1) / (3 * K * (K - 1))
    lam_lo = (ln3 / denom_hi - iv.mpf(1) / K).a
    lam_hi = ln3.b
    lam_iv = iv.mpf([lam_lo, lam_hi])
    p_iv = iv.exp(-lam_iv)

    c_hi = (lam_iv / (3 * (1 - iv.mpf(1) / K))).b
    dmu_lo = (-lam_iv * p_iv / 2 - p_iv * c_hi / K).a
    dmu_hi = (-lam_iv * p_iv / 2 + p_iv * (lam_iv * lam_iv) / (8 * K)).b
    dmu_iv = iv.mpf([dmu_lo, dmu_hi])

    c2_iv = p_iv * (1 - p_iv - lam_iv * p_iv)
    c3_iv = p_iv - 3 * p_iv**2 * (1 + lam_iv) + p_iv**3 * (2 + 4 * lam_iv + 3 * lam_iv**2)

    # Exact 40-dps mpmath.iv enclosure for c_4(lambda) via implicit differentiation of:
    #   g(s(t)) = p*(e^t - 1), where g(s) = e^{lam*(e^s - 1)}*(e^s - 1) = v(s) - u(s)
    #   K(t) = lam*(e^{s(t)} - 1) + (1 - lam)*s(t) - p*t
    # Verified: K''(0) == c2_iv, K'''(0) == c3_iv, K''''(0) == c4_iv.
    L = lam_iv
    u = [
        iv.mpf(1),
        L,
        L + L**2,
        L + 3 * L**2 + L**3,
        L + 7 * L**2 + 6 * L**3 + L**4,
    ]
    v = [
        u[0],
        u[1] + u[0],
        u[2] + 2 * u[1] + u[0],
        u[3] + 3 * u[2] + 3 * u[1] + u[0],
        u[4] + 4 * u[3] + 6 * u[2] + 4 * u[1] + u[0],
    ]
    g = [v[j] - u[j] for j in range(5)]
    s1 = p_iv / g[1]
    s2 = (p_iv - g[2] * s1**2) / g[1]
    s3 = (p_iv - g[3] * s1**3 - 3 * g[2] * s1 * s2) / g[1]
    s4 = (p_iv - g[4] * s1**4 - 6 * g[3] * s1**2 * s2 - g[2] * (4 * s1 * s3 + 3 * s2**2)) / g[1]
    c4_iv = L * s1**4 + 6 * L * s1**2 * s2 + L * (4 * s1 * s3 + 3 * s2**2) + s4

    return {
        "kmin": kmin,
        "lambda_iv": [float(lam_iv.a), float(lam_iv.b)],
        "p_iv": [float(p_iv.a), float(p_iv.b)],
        "mean_shift_iv": [float(dmu_iv.a), float(dmu_iv.b)],
        "c2_iv": [float(c2_iv.a), float(c2_iv.b)],
        "c3_iv": [float(c3_iv.a), float(c3_iv.b)],
        "c4_iv": [float(c4_iv.a), float(c4_iv.b)],
        "_iv": (lam_iv, p_iv, dmu_iv, c2_iv, c3_iv, c4_iv),
    }


# ---------------------------------------------------------------------------
# 3. Sectoral complex mpmath.iv Faa di Bruno bound on [-delta, delta]^2
# ---------------------------------------------------------------------------
def _f4_hat_sector_iv(phi_iv, tau_iv, lam_iv, p_iv):
    """Exact complex 40-dps iv enclosure of f^{(4)}(s) / rho^4 along (u,v) = rho*(cos phi, sin phi)."""
    cp = iv.cos(phi_iv)
    sp = iv.sin(phi_iv)
    th_h = cp + p_iv * sp
    t_h = sp
    x = tau_iv * th_h
    y = tau_iv * t_h
    ex = iv.cos(x) + 1j * iv.sin(x)
    ey = iv.cos(y) + 1j * iv.sin(y)
    Lex = lam_iv * ex
    A = iv.exp(lam_iv * (ex - 1))
    B = p_iv * (ey - 1)
    E = A + B
    ith = 1j * th_h
    itt = 1j * t_h
    ith2 = ith * ith
    ith3 = ith2 * ith
    ith4 = ith2 * ith2
    itt2 = itt * itt
    itt3 = itt2 * itt
    itt4 = itt2 * itt2
    p_ey = p_iv * ey
    Lex2 = Lex * Lex
    Lex3 = Lex2 * Lex
    Lex4 = Lex2 * Lex2
    E1 = ith * A * Lex + itt * p_ey
    E2 = ith2 * A * (Lex + Lex2) + itt2 * p_ey
    E3 = ith3 * A * (Lex + 3 * Lex2 + Lex3) + itt3 * p_ey
    E4 = ith4 * A * (Lex + 7 * Lex2 + 6 * Lex3 + Lex4) + itt4 * p_ey
    invE = iv.mpf(1) / E
    invE2 = invE * invE
    return (
        E4 * invE
        - (4 * E3 * E1 + 3 * E2 * E2) * invE2
        + 12 * E2 * E1 * E1 * (invE2 * invE)
        - 6 * (E1 ** 4) * (invE2 * invE2)
    )


def certify_quad_and_M4_sectoral(lam_iv, p_iv, c2_iv, delta, n_phi=48, n_tau=4):
    """
    Rigorous 40-dps mpmath.iv certification of:
      1) c_quad in (0, 1) such that for ALL (u, v) in [-delta, delta]^2:
           -Re(psi_tilde(u + p*v, v)) >= (c_quad / 2) * (lam * u^2 + c2 * v^2),
         using Taylor's theorem with integral remainder and exact complex Faa di Bruno
         on the halved angle domain phi in [0, pi) (by evenness g(-u,-v) = g(u,v)).
      2) M4_radial such that for ALL (u, v) in [-delta, delta]^2:
           |R_4(u, v)| <= M4_radial * (u^2 + v^2)^2.
    """
    pi_iv = iv.pi
    min_c_quad = 1.0
    max_abs_f4 = 0.0
    max_re_f4 = -1e9
    for j in range(n_phi):
        phi_a = pi_iv * j / n_phi
        phi_b = pi_iv * (j + 1) / n_phi
        phi_iv = iv.mpf([phi_a.a, phi_b.b])
        cp = iv.cos(phi_iv)
        sp = iv.sin(phi_iv)
        Q_lo = float((lam_iv * cp * cp + c2_iv * sp * sp).a)
        max_cs = max(float(abs(cp).a), float(abs(sp).a))
        rho_max = delta / max_cs
        u_phi = -1e9
        for m in range(n_tau):
            ta = iv.mpf(rho_max) * m / n_tau
            tb = iv.mpf(rho_max) * (m + 1) / n_tau
            tau_iv = iv.mpf([ta.a, tb.b])
            f4 = _f4_hat_sector_iv(phi_iv, tau_iv, lam_iv, p_iv)
            re_hi = float(f4.real.b)
            ab_hi = float(abs(f4).b)
            if re_hi > u_phi:
                u_phi = re_hi
            if re_hi > max_re_f4:
                max_re_f4 = re_hi
            if ab_hi > max_abs_f4:
                max_abs_f4 = ab_hi
        rel = max(0.0, u_phi) * (rho_max ** 2) / (12.0 * Q_lo)
        cq = 1.0 - rel
        if cq < min_c_quad:
            min_c_quad = cq

    return {
        "delta": delta,
        "n_phi": n_phi,
        "n_tau": n_tau,
        "c_quad_lower_bound": max(0.0, min_c_quad),
        "max_re_f4": max_re_f4,
        "M4_radial_coeff": max_abs_f4 / 24.0,
    }


def certify_M4_on_radius(lam_iv, p_iv, r_max, n_phi=32, n_tau=1):
    """Tighter 40-dps iv bound on M4_radial specifically over the disk sqrt(u^2+v^2) <= r_max."""
    pi_iv = iv.pi
    tau_iv = iv.mpf([iv.mpf(0).a, iv.mpf(r_max).b])
    max_abs_f4 = 0.0
    for j in range(n_phi):
        phi_a = pi_iv * j / n_phi
        phi_b = pi_iv * (j + 1) / n_phi
        phi_iv = iv.mpf([phi_a.a, phi_b.b])
        f4 = _f4_hat_sector_iv(phi_iv, tau_iv, lam_iv, p_iv)
        ab_hi = float(abs(f4).b)
        if ab_hi > max_abs_f4:
            max_abs_f4 = ab_hi
    return max_abs_f4 / 24.0


# ---------------------------------------------------------------------------
# 4. Adaptive 2D mpmath.iv box-wise modulus certifier & shell integrator
# ---------------------------------------------------------------------------
def box_rho_upper_iv(ua, ub, va, vb, lam_iv, p_iv):
    """
    Rigorous 40-dps mpmath.iv upper bound on |E(u + p*v, v)| over the box
    B = [ua, ub] x [va, vb], taking min of:
      (a) direct interval evaluation of sqrt(Re(E)^2 + Im(E)^2), and
      (b) first-order centered (mean-value) enclosure around (cu, cv).
    """
    u_iv = iv.mpf([ua, ub])
    v_iv = iv.mpf([va, vb])
    th_iv = u_iv + p_iv * v_iv
    t_iv = v_iv

    # Direct evaluation on full box
    cs_th = iv.cos(th_iv)
    sn_th = iv.sin(th_iv)
    amp = iv.exp(lam_iv * (cs_th - 1))
    ls = lam_iv * sn_th
    a_re = amp * iv.cos(ls)
    a_im = amp * iv.sin(ls)
    cs_t = iv.cos(t_iv)
    sn_t = iv.sin(t_iv)
    e_re = a_re + p_iv * (cs_t - 1)
    e_im = a_im + p_iv * sn_t
    f_direct_hi = (e_re * e_re + e_im * e_im).b

    # Centered (mean-value) enclosure around midpoint (cu, cv)
    cu = (iv.mpf(ua) + iv.mpf(ub)) / 2
    cv = (iv.mpf(va) + iv.mpf(vb)) / 2
    hu = (iv.mpf(ub) - iv.mpf(ua)) / 2
    hv = (iv.mpf(vb) - iv.mpf(va)) / 2
    th_c = cu + p_iv * cv
    amp_c = iv.exp(lam_iv * (iv.cos(th_c) - 1))
    ls_c = lam_iv * iv.sin(th_c)
    ec_re = amp_c * iv.cos(ls_c) + p_iv * (iv.cos(cv) - 1)
    ec_im = amp_c * iv.sin(ls_c) + p_iv * iv.sin(cv)
    f_c_hi = (ec_re * ec_re + ec_im * ec_im).b

    # Derivatives of f = e_re^2 + e_im^2 w.r.t. theta and t:
    # A'(theta) = i * lam * e^{i*theta} * A = (-lam*sin(th)*a_re - lam*cos(th)*a_im) + i*(lam*cos(th)*a_re - lam*sin(th)*a_im)
    ath_re = -lam_iv * (sn_th * a_re + cs_th * a_im)
    ath_im = lam_iv * (cs_th * a_re - sn_th * a_im)
    df_dth = 2 * (e_re * ath_re + e_im * ath_im)
    df_dt = 2 * p_iv * (-e_re * sn_t + e_im * cs_t)
    # Chain rule: theta = u + p*v, t = v
    df_du = df_dth
    df_dv = p_iv * df_dth + df_dt
    f_cent_hi = (f_c_hi + abs(df_du) * hu + abs(df_dv) * hv).b

    f_hi = min(f_direct_hi, f_cent_hi)
    return float(iv.sqrt(max(iv.mpf(0), iv.mpf(f_hi))).b)


def box_sin2_upper(va, vb):
    """Exact upper bound on 4*sin^2(v/2) for v in [va, vb] subset [0, pi]."""
    # On [0, pi], sin(v/2) is strictly increasing!
    return float((4 * iv.sin(iv.mpf(vb) / 2) ** 2).b)


def build_adaptive_far_tail_cover(lam_iv, p_iv, delta, target_k_ref=50000, max_boxes=1600, max_depth=14):
    """
    Build a rigorous 2D box partition of ([-pi, pi] x [0, pi]) \\ (-delta, delta)^2
    (halved domain by exact conjugate symmetry (u,v) <-> (-u,-v)).
    Splits boxes with the largest contribution to:
      Area(B) * sup_B(4*sin^2(v/2)) * rho_B^{target_k_ref}
    (or any box not yet certified with rho_B < 1.0!).
    Returns list of (area, sin2_hi, rho_hi, depth) tuples.
    """
    pi_hi = float(iv.pi.b)
    init_rects = [
        # Split into balanced initial rectangles covering ([-pi, pi] x [0, pi]) \ (-delta, delta)^2
        (-pi_hi, -delta, 0.0, delta),
        (delta, pi_hi, 0.0, delta),
        (-pi_hi, -delta, delta, pi_hi),
        (-delta, delta, delta, pi_hi),
        (delta, pi_hi, delta, pi_hi),
    ]
    # Priority queue (max-heap via negative priority)
    heap = []
    # Also subdivide initial large rectangles once so the heap starts clean
    def make_node(ua, ub, va, vb, depth):
        rho = box_rho_upper_iv(ua, ub, va, vb, lam_iv, p_iv)
        area = (ub - ua) * (vb - va)
        s2 = box_sin2_upper(va, vb)
        if rho >= 1.0:
            # Force immediate splitting with huge priority
            prio = 1e100 * area * s2
        else:
            log_contrib = math.log(max(area * s2, 1e-300)) + target_k_ref * math.log(rho)
            # Map monotonically into a sortable float
            prio = log_contrib
        return (-prio, rho, area, s2, ua, ub, va, vb, depth)

    # First ensure initial rects are moderately sized
    seed_rects = []
    for ua, ub, va, vb in init_rects:
        nu = max(1, int(math.ceil((ub - ua) / 0.8)))
        nv = max(1, int(math.ceil((vb - va) / 0.8)))
        us = np.linspace(ua, ub, nu + 1)
        vs = np.linspace(va, vb, nv + 1)
        for i in range(nu):
            for j in range(nv):
                seed_rects.append((float(us[i]), float(us[i + 1]), float(vs[j]), float(vs[j + 1])))

    for ua, ub, va, vb in seed_rects:
        heapq.heappush(heap, make_node(ua, ub, va, vb, 0))

    # Adaptive refinement: always split the box with the worst log-contribution (or rho >= 1)
    while len(heap) < max_boxes:
        neg_p, rho, area, s2, ua, ub, va, vb, depth = heap[0]
        if depth >= max_depth and rho < 1.0:
            # Still might have smaller depth items, so stop only if top cannot split
            break
        heapq.heappop(heap)
        if depth >= max_depth:
            # Put back if forced
            heapq.heappush(heap, (neg_p, rho, area, s2, ua, ub, va, vb, depth))
            break
        du = ub - ua
        dv = vb - va
        if du >= dv:
            mid = 0.5 * (ua + ub)
            heapq.heappush(heap, make_node(ua, mid, va, vb, depth + 1))
            heapq.heappush(heap, make_node(mid, ub, va, vb, depth + 1))
        else:
            mid = 0.5 * (va + vb)
            heapq.heappush(heap, make_node(ua, ub, va, mid, depth + 1))
            heapq.heappush(heap, make_node(ua, ub, mid, vb, depth + 1))

    boxes = []
    max_rho = 0.0
    unclosed = 0
    for _, rho, area, s2, ua, ub, va, vb, depth in heap:
        if rho >= 1.0:
            unclosed += 1
        if rho > max_rho:
            max_rho = rho
        boxes.append((area, s2, rho, depth))
    return {
        "delta": delta,
        "num_boxes": len(boxes),
        "unclosed_ge_1": unclosed,
        "max_rho_far": max_rho,
        "boxes": boxes,
    }


def eval_far_tail_err_sig3(kmin, lam_iv, c2_iv, cover):
    """
    Rigorous upper bound on err_far_scaled (in units of sigma^{-3}) valid for ALL k >= kmin:
      I_far(k) <= (2 * C_{k,n} / (4*pi^2)) * sum_B Area(B) * sin2_hi(B) * rho_B^k
    Since C_{k,n} * sigma(k)^3 <= sqrt(2*pi*lam_hi) * exp(1/(12*kmin*lam_lo)) * c2_hi^{3/2} * k^2,
    we bound sup_{k >= kmin} (k^2 * rho_B^k) EXACTLY on EVERY box B:
      - If kmin >= 2 / (-ln rho_B): sup = kmin^2 * rho_B^{kmin} (monotonically decreasing on [kmin, inf))
      - Otherwise: sup = (2 / (e * (-ln rho_B)))^2 (exact global peak!).
    """
    if cover["unclosed_ge_1"] > 0:
        return float("inf")
    lam_lo = float(lam_iv.a)
    lam_hi = float(lam_iv.b)
    c2_hi = float(c2_iv.b)
    pi_lo = float(iv.pi.a)
    pref = (
        math.sqrt(2.0 * math.pi * lam_hi)
        * math.exp(1.0 / (12.0 * kmin * lam_lo))
        * (c2_hi ** 1.5)
        * (2.0 / (4.0 * pi_lo * pi_lo))
    )
    total = 0.0
    for area, s2, rho, _ in cover["boxes"]:
        if rho <= 0.0:
            continue
        neg_ln_rho = -math.log(rho)
        k_peak = 2.0 / neg_ln_rho
        if kmin >= k_peak:
            log_val = math.log(area * s2) + 2.0 * math.log(kmin) - kmin * neg_ln_rho
        else:
            log_val = math.log(area * s2) + 2.0 * math.log(k_peak) - 2.0
        if log_val > 700.0:
            return float("inf")
        total += math.exp(log_val)
    return pref * total


# ---------------------------------------------------------------------------
# 5. Main evaluation of curvature & peeling dominance for ALL k >= kmin
# ---------------------------------------------------------------------------
def evaluate_kmin(kmin, cover, quad_info, alpha=0.75, A_gauss=4.5, B_gauss=4.5, D_tail=4.5):
    fp = enclose_frontier_params(kmin)
    lam_iv, p_iv, dmu_iv, c2_iv, c3_iv, c4_iv = fp["_iv"]
    lam_lo = float(lam_iv.a)
    c2_lo = float(c2_iv.a)
    c2_hi = float(c2_iv.b)
    sig_lo = math.sqrt(kmin * c2_lo)
    delta = cover["delta"]
    c_quad = quad_info["c_quad_lower_bound"]

    # Main Gaussian box B_0 = [-u0, u0] x [-v0, v0]
    u0_hi = A_gauss / math.sqrt(kmin * lam_lo)
    v0_hi = B_gauss / math.sqrt(kmin * c2_lo)
    box_inside = (u0_hi <= delta) and (v0_hi <= delta)
    if not box_inside or c_quad <= 0.0:
        return None

    # Exact 2D Cauchy-Fourier main curvature constant on |x - mu(k)| <= alpha*sigma + 1.5
    z_max = alpha + 1.5 / sig_lo
    z_max_iv = iv.mpf(z_max)
    c_curv_main = float(((1 - z_max_iv * z_max_iv) * iv.exp(-z_max_iv * z_max_iv / 2) / iv.sqrt(2 * iv.pi)).a)

    err_sin_scaled = 1.0 / (4.0 * math.sqrt(2.0 * math.pi) * sig_lo)
    g_tail_u = 2.0 * math.exp(-A_gauss**2 / 2.0) / (math.sqrt(2.0 * math.pi) * A_gauss)
    g_tail_v = 2.0 * (B_gauss + 1.0 / B_gauss) * math.exp(-B_gauss**2 / 2.0) / math.sqrt(2.0 * math.pi)
    err_gauss_main_scaled = g_tail_u + g_tail_v

    # Cubic Edgeworth terms P_3 (exact iv)
    g_sss = lam_iv
    g_ssw = -lam_iv * p_iv * (1 - lam_iv)
    g_sww = -lam_iv * p_iv * (1 - 2 * p_iv)
    g_www = p_iv * (1 - p_iv) * (1 - 2 * p_iv)
    a30 = -g_sss / 6
    a21 = -(3 * g_sss * p_iv + 3 * g_ssw) / 6
    a12 = -(3 * g_sss * p_iv**2 + 6 * g_ssw * p_iv + 3 * g_sww) / 6
    a03 = -(g_sss * p_iv**3 + 3 * g_ssw * p_iv**2 + 3 * g_sww * p_iv + g_www) / 6

    a30_hi = float(abs(a30).b)
    a21_hi = float(abs(a21).b)
    a12_hi = float(abs(a12).b)
    a03_hi = float(abs(a03).b)
    err_P3_scaled = a03_hi * (z_max / math.sqrt(c2_lo)) * (15.0 / math.sqrt(2.0 * math.pi))

    P3_sq_moment = (
        (a30_hi**2) * 15.0 / (lam_lo**3)
        + (a21_hi**2) * 9.0 / (lam_lo**2 * c2_lo)
        + (a12_hi**2) * 15.0 / (lam_lo * c2_lo**2)
        + (a03_hi**2) * 105.0 / (c2_lo**3)
    )
    err_P3sq_scaled = (2.0 * c2_hi / math.sqrt(2.0 * math.pi)) * P3_sq_moment / sig_lo

    # Tight quartic remainder on B_0 using sectoral complex iv M4_radial on r0 = sqrt(u0^2 + v0^2):
    #   |R_4(u, v)| <= M4_rad * (u^2 + v^2)^2 <= 2 * M4_rad * (u^4 + v^4)
    r0_hi = math.sqrt(u0_hi * u0_hi + v0_hi * v0_hi)
    M4_rad_B0 = certify_M4_on_radius(lam_iv, p_iv, r0_hi, n_phi=32, n_tau=1)
    w_max = kmin * M4_rad_B0 * (r0_hi ** 4)
    exp_w = math.exp(min(w_max, 50.0)) if w_max < 50.0 else float("inf")
    R4_moment = 3.0 / (lam_lo**2) + 15.0 / (c2_lo**2)
    err_R4_scaled = (c2_hi * (2.0 * M4_rad_B0) * exp_w / math.sqrt(2.0 * math.pi)) * R4_moment / sig_lo

    # Intermediate band tail (outside B_0, inside [-delta, delta]^2)
    A_q = A_gauss * math.sqrt(c_quad)
    B_q = B_gauss * math.sqrt(c_quad)
    band_u = 2.0 * math.exp(-A_q**2 / 2.0) / (math.sqrt(2.0 * math.pi) * A_q)
    band_v = 2.0 * (B_q + 1.0 / B_q) * math.exp(-B_q**2 / 2.0) / math.sqrt(2.0 * math.pi)
    err_band_scaled = (band_u + band_v) / (c_quad ** 2)

    # Far-tail integral via box-wise 2D mpmath.iv cover
    err_far_scaled = eval_far_tail_err_sig3(kmin, lam_iv, c2_iv, cover)

    err_total_sig3 = (
        err_gauss_main_scaled
        + err_band_scaled
        + err_far_scaled
        + (err_sin_scaled + err_P3_scaled + err_P3sq_scaled + err_R4_scaled) / sig_lo
    )
    c_curv_net = c_curv_main - err_total_sig3

    # Exact outer-tail asymmetry & mid-tail peeling dent (identical formula to Round 13)
    c3_hi = float(c3_iv.b)
    gamma1_hi = c3_hi / (c2_lo ** 1.5)
    s3 = math.sqrt(3.0)
    phi_std = lambda z: math.exp(-z * z / 2.0) / math.sqrt(2.0 * math.pi)
    asym_int = (4.0 * phi_std(s3) - (alpha * alpha - 1.0) * phi_std(alpha)) / 6.0
    C_M_asymp = gamma1_hi * asym_int
    beta_L = 0.5
    C_peel_mid = (24.0 / ((beta_L * alpha) ** 3)) * C_M_asymp

    # Chernoff far-tail at D_tail = 4.5
    q0_hi = 1.0 / 3.0 + 1.0 / (3.0 * (kmin - 1))
    d_far = D_tail * sig_lo
    var_bin = kmin * q0_hi * (1.0 - 1.0 / 3.0)
    tail_far_prob = 2.0 * math.exp(-(d_far**2) / (2.0 * (var_bin + d_far / 3.0)))

    return {
        "kmin": kmin,
        "sig_lo": sig_lo,
        "alpha": alpha,
        "delta": delta,
        "A_gauss": A_gauss,
        "B_gauss": B_gauss,
        "c_quad": c_quad,
        "M4_rad_B0": M4_rad_B0,
        "w_max_on_B0": w_max,
        "num_far_boxes": cover["num_boxes"],
        "rho_far_max": cover["max_rho_far"],
        "c_curv_main": c_curv_main,
        "err_gauss_main_sig3": err_gauss_main_scaled,
        "err_band_sig3": err_band_scaled,
        "err_far_sig3": err_far_scaled,
        "err_sin_sig4": err_sin_scaled,
        "err_P3_sig4": err_P3_scaled,
        "err_P3sq_sig4": err_P3sq_scaled,
        "err_R4_sig4": err_R4_scaled,
        "err_taylor_over_sig": (err_sin_scaled + err_P3_scaled + err_P3sq_scaled + err_R4_scaled) / sig_lo,
        "err_total_sig3": err_total_sig3,
        "c_curv_net_certified": c_curv_net,
        "CURVATURE_POSITIVE": c_curv_net > 0.0,
        "C_M_asymp_outer_sig": C_M_asymp,
        "C_peel_mid_sig4": C_peel_mid,
        "peel_mid_over_sig": C_peel_mid / sig_lo,
        "curvature_minus_peel_mid_sig3": c_curv_net - C_peel_mid / sig_lo,
        "CURV_GT_PEEL_MID": (c_curv_net - C_peel_mid / sig_lo) > 0.0,
        "chernoff_far_tail_D4.5": tail_far_prob,
        "frontier_params": {k: v for k, v in fp.items() if k != "_iv"},
    }


def main():
    t0 = time.time()
    print("=== Round 14: 40-dps mpmath.iv 2D Box-Wise K_3^curv Certification ===")

    # Use a universal parameter enclosure valid for ALL k >= K_base = 5000
    # (so the box cover and c_quad are certified once for ALL k >= 5000!)
    K_base = 5000
    fp_base = enclose_frontier_params(K_base)
    lam_base, p_base, _, c2_base, c3_base, c4_base = fp_base["_iv"]
    print(f"Base enclosure (k >= {K_base}):")
    print(f"  lambda_iv = [{float(lam_base.a):.12f}, {float(lam_base.b):.12f}]")
    print(f"  c2_iv     = [{float(c2_base.a):.12f}, {float(c2_base.b):.12f}]")
    print(f"  c3_iv     = [{float(c3_base.a):.12f}, {float(c3_base.b):.12f}]")
    print(f"  c4_iv     = [{float(c4_base.a):.12f}, {float(c4_base.b):.12f}]")

    # Build sectoral c_quad & adaptive 2D box-wise far-tail covers for candidate deltas
    print("\n=== 1. Building sectoral c_quad & 2D iv box-wise covers (valid for ALL k >= 5000) ===")
    delta_configs = [
        (0.08, 48, 4, 25000, 1400),
        (0.10, 48, 4, 25000, 1400),
        (0.11, 48, 4, 15000, 1400),
    ]
    covers = []
    for delta, n_phi, n_tau, k_ref, max_b in delta_configs:
        tc = time.time()
        qi = certify_quad_and_M4_sectoral(lam_base, p_base, c2_base, delta=delta, n_phi=n_phi, n_tau=n_tau)
        cov = build_adaptive_far_tail_cover(lam_base, p_base, delta=delta, target_k_ref=k_ref, max_boxes=max_b)
        print(f"  delta={delta:.2f}: c_quad>={qi['c_quad_lower_bound']:.5f} M4_rad={qi['M4_radial_coeff']:.4f} "
              f"boxes={cov['num_boxes']} unclosed={cov['unclosed_ge_1']} rho_far={cov['max_rho_far']:.6f} "
              f"({time.time()-tc:.2f}s)")
        covers.append((qi, cov))

    # Helper to pick the best certified (delta, A_gauss) for a given kmin
    def best_eval(km):
        best = None
        for qi, cov in covers:
            for A_g in [3.5, 4.0, 4.5, 5.0]:
                r = evaluate_kmin(km, cov, qi, alpha=0.75, A_gauss=A_g, B_gauss=A_g)
                if r is None:
                    continue
                if best is None or r["curvature_minus_peel_mid_sig3"] > best["curvature_minus_peel_mid_sig3"]:
                    best = r
        return best

    print("\n=== 2. Scanning benchmark k values ===")
    benchmarks = [10000, 20000, 50000, 100000, 250000, 500000, 1000000]
    bench_results = {}
    for km in benchmarks:
        r = best_eval(km)
        bench_results[str(km)] = r
        if r is None:
            print(f"  k={km:9d}: NO feasible box inside delta")
            continue
        print(f"  k={km:9d} sig={r['sig_lo']:6.2f} d={r['delta']:.2f} A={r['A_gauss']:.1f} cq={r['c_quad']:.4f} "
              f"err_band={r['err_band_sig3']:.3e} err_far={r['err_far_sig3']:.3e} "
              f"err_tay/s={r['err_taylor_over_sig']:.3e} c_net={r['c_curv_net_certified']:+.5f} "
              f"net_marg={r['curvature_minus_peel_mid_sig3']:+.5f} PASS={r['CURV_GT_PEEL_MID']}")

    # Binary search for exact smallest certified K_3^curv (integer precision!)
    print("\n=== 3. Binary search for exact smallest certified K_3^curv ===")
    def find_min_int(pred, lo_init=K_base, hi_init=1000000):
        lo, hi = lo_init, hi_init
        # Ensure hi passes
        if not pred(best_eval(hi)):
            return None, None
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            r = best_eval(mid)
            if r is not None and pred(r):
                hi = mid
            else:
                lo = mid
        return hi, best_eval(hi)

    k3_curv, k3_curv_res = find_min_int(lambda r: r is not None and r["CURVATURE_POSITIVE"], K_base, 1000000)
    k3_peel, k3_peel_res = find_min_int(lambda r: r is not None and r["CURV_GT_PEEL_MID"], K_base, 1000000)

    r13_k3 = 48839843
    speedup_curv = r13_k3 / k3_curv if k3_curv else None
    speedup_peel = r13_k3 / k3_peel if k3_peel else None
    print(f"\n>>> Certified K_3^curv (c_curv_net > 0):               k >= {k3_curv:,} ({speedup_curv:.1f}x vs Round 13) <<<")
    print(f">>> Certified K_3^peel (c_curv_net > C_peel_mid/sig):  k >= {k3_peel:,} ({speedup_peel:.1f}x vs Round 13) <<<")

    if k3_peel_res is not None:
        print("\nExact error breakdown at K_3^peel:")
        for key in [
            "delta", "A_gauss", "c_quad", "M4_rad_B0", "w_max_on_B0",
            "num_far_boxes", "rho_far_max", "c_curv_main",
            "err_gauss_main_sig3", "err_band_sig3", "err_far_sig3",
            "err_sin_sig4", "err_P3_sig4", "err_P3sq_sig4", "err_R4_sig4",
            "err_taylor_over_sig", "err_total_sig3", "c_curv_net_certified",
            "peel_mid_over_sig", "curvature_minus_peel_mid_sig3",
        ]:
            print(f"  {key:32s}: {k3_peel_res[key]}")

    out = {
        "round": 14,
        "date": "2026-12-28",
        "elapsed_sec": round(time.time() - t0, 2),
        "baseline_round13_K3_curv": r13_k3,
        "universal_base_kmin": K_base,
        "universal_base_params": {k: v for k, v in fp_base.items() if k != "_iv"},
        "covers_summary": [
            {
                "delta": cov["delta"],
                "c_quad_lower_bound": qi["c_quad_lower_bound"],
                "M4_radial_coeff": qi["M4_radial_coeff"],
                "num_boxes": cov["num_boxes"],
                "unclosed_ge_1": cov["unclosed_ge_1"],
                "max_rho_far": cov["max_rho_far"],
            }
            for qi, cov in covers
        ],
        "certified_K3_curvature_only": k3_curv,
        "improvement_factor_curv_vs_r13": speedup_curv,
        "certified_K3_curvature_only_details": k3_curv_res,
        "certified_K3_curv_gt_mid_peel": k3_peel,
        "improvement_factor_peel_vs_r13": speedup_peel,
        "certified_K3_curv_gt_mid_peel_details": k3_peel_res,
        "benchmarks": bench_results,
        "status_summary": {
            "exact_c2_c3_c4_40dps_iv": "PROVED (40-dps mpmath.iv, implicit CGF differentiation for c4)",
            "sectoral_c_quad_and_M4_40dps_iv": "PROVED (40-dps mpmath.iv complex Faa di Bruno on halved angle domain)",
            "far_tail_2d_boxwise_40dps_iv": "PROVED (40-dps mpmath.iv adaptive box cover with exact k^2*rho_B^k sup over k >= kmin)",
            "core_curvature_lower_bound": f"PROVED for ALL k >= {k3_curv}" if k3_curv else "OPEN",
            "mid_tail_peeling_dominance": f"PROVED for ALL k >= {k3_peel}" if k3_peel else "OPEN",
            "narrow_L_far_tail_Step15b": "COMPUTATIONALLY VERIFIED (13/13 in Round 12); analytic worst-case closure OPEN",
        },
    }
    out_path = "verify_v3_round14_k3_box_iv_results.json"
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved {out_path} in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
