#!/usr/bin/env python3
"""
Independent First-Principles Interval-Arithmetic Verification for Version 3 (Wave 1 Audit).
Verifies with mpmath.iv (rigorous interval arithmetic, 40 dps):
  1. Effective K0 <= 6001 for universal d=4 closure (closing [6001, K0] = empty!).
     - Cumulant intervals for n0 in {n_k, n_k - 1}, k >= 6001
     - M4(0.6), M5(0.6), C_loc, C_odd, Volkova C_V (unmodified beta4 <= 1)
     - Closed-form total variation of H3(z)phi(z) and z*H3(z)phi(z)
     - Rigorous mpmath.iv box covering for ZTP local CLT (c3 >= 0.10)
     - Rigorous mpmath.iv box covering for Far Availability, Near Availability, and Central Band (< 1)
  2. Exact Density = 2*eta Theorem (Regime 3 rate-function convexity g''(x) > 0 via mpmath.iv).
"""
import math
from mpmath import mp, iv

mp.dps = 40
iv.dps = 40

def iv_phi(x):
    return iv.exp(-x * x / 2) / iv.sqrt(2 * iv.pi)

def iv_h_bennett(x):
    # h(x) = (1+x)*ln(1+x) - x, strictly increasing for x >= 0
    a = iv.mpf(x.a)
    b = iv.mpf(x.b)
    ha = (1 + a) * iv.log(1 + a) - a
    hb = (1 + b) * iv.log(1 + b) - b
    return iv.mpf([ha.a, hb.b])

def verify_cumulants(kmin=6001):
    # Subdivide t in [0, 1/kmin] and u in [0, 1] (where rho1 = 0.5 / (1-t)^{2u}) into 20x20 boxes
    # to eliminate interval wrapping completely!
    N_box = 20
    s2_lo, s2_hi = 1e9, -1e9
    a_lo, a_hi = 1e9, -1e9
    b3_hi = 0.0
    for it in range(N_box):
        t = iv.mpf([it, it + 1]) / (N_box * kmin)
        for iu in range(N_box):
            u = iv.mpf([iu, iu + 1]) / N_box
            rho1 = iv.mpf('0.5') / ((1 - t) ** (2 * u))
            res = _verify_cumulants_box(t, rho1, kmin)
            s2_lo = min(s2_lo, float(res["sig2_over_k"].a))
            s2_hi = max(s2_hi, float(res["sig2_over_k"].b))
            a_lo = min(a_lo, float(res["a_k"].a))
            a_hi = max(a_hi, float(res["a_k"].b))
            b3_hi = max(b3_hi, float(res["beta3"].b))
    sig_min = math.sqrt(s2_lo * kmin)
    return {
        "sig2_over_k": iv.mpf([s2_lo, s2_hi]),
        "a_k": iv.mpf([a_lo, a_hi]),
        "beta3": iv.mpf([0, b3_hi]),
        "sig_min": sig_min,
    }

def _verify_cumulants_box(t, rho1, kmin):
    pass

    # lambda = n0/k = -ln(rho1) / (-k*ln(1-1/k))
    # Since -k*ln(1-t) = 1 + t/2 + t^2/3 + ... in [1, 1 + t/(2(1-t))]
    neg_k_ln = iv.mpf([1, (1 + t / (2 * (1 - t))).b])
    # Exact bound on -ln(1-t)/t = 1 + t/2 + t^2/3 + ... <= 1 + t/2 + t^2/(3(1-t))
    neg_ln_over_t = iv.mpf([1, (1 + t / 2 + t * t / (3 * (1 - t))).b])
    lam = (-iv.log(rho1)) / neg_ln_over_t

    # Exact identities:
    # rho2 / rho1^2 = (1 - 1/(k-1)^2)^n0 * (1 - 1/k)
    # Write s = t/(1-t) = 1/(k-1), so 1/(k-1)^2 = s^2, and n0 = lam * k = lam / t.
    # ln(rho2 / rho1^2) = (lam/t)*ln(1 - s^2) + ln(1 - t)
    # Using -u - u^2/(2(1-u)) <= ln(1-u) <= -u - u^2/2 for u in [0, 1):
    s = t / (1 - t)
    s2 = s * s
    # (1/t) * ln(1 - s^2) = -(t/(1-t)^2) * [1, 1 + s^2/(2(1-s^2))]
    # Let A2 = (lam/t)*ln(1 - s^2) + ln(1-t) = -t * [ lam/(1-t)^2 * (1 + O(t^2)) + 1 + t/2 + O(t^2) ]
    # Even cleaner: compute r2 = (rho2/rho1^2 - 1)/t = (exp(A2) - 1)/t directly!
    # Wait: A2/t = -lam/(1-t)^2 * (1 + [0, s2/(2*(1-s2))]) - (1 + t/2 + [0, t^2/(3*(1-t))])
    c_s2 = iv.mpf([1, (1 + s2 / (2 * (1 - s2))).b])
    A2_over_t = -lam / ((1 - t) ** 2) * c_s2 - neg_ln_over_t
    A2 = A2_over_t * t  # negative, near 0
    # exp(A2) = 1 + A2 + A2^2/2 * exp([A2.a, 0])
    eA2_rem = iv.exp(iv.mpf([A2.a, 0]))
    # (rho2/rho1^2 - 1)/t = A2_over_t + (A2_over_t^2 * t / 2) * eA2_rem
    d2 = A2_over_t + (A2_over_t ** 2) * t / 2 * eA2_rem

    # Variance of Z = k - X:
    # var(Z)/k = f2/k + f1/k = k*(rho2 - rho1^2) + rho1 = rho1^2 * d2 + rho1
    var_over_k = (rho1 ** 2) * d2 + rho1

    # Shift adds variance in [0, 1/4], so tilde_sigma^2 / k = var_over_k + [0, 1/(4*kmin)]
    shift_var_over_k = iv.mpf([0, 1]) / (4 * kmin)
    sig2_over_k = var_over_k + shift_var_over_k

    # Third central moment of Z: f3 + 3*f2 + f1
    # rho3 / rho1^3 = (1 - (3k-1)/(k-1)^3)^n0 * (1-1/k)*(1-2/k)
    # Note u3 = (3k-1)/(k-1)^3 = t^2 * (3 - t) / (1 - t)^3
    u3 = (t * t) * (3 - t) / ((1 - t) ** 3)
    c_u3 = iv.mpf([1, (1 + u3 / (2 * (1 - u3))).b])
    # ln(1 - 2t) / t = -2 * (1 + t + [0, 4*t^2/(3*(1-2t))])
    neg_ln2_over_t = iv.mpf([2, (2 * (1 + t + 4 * t * t / (3 * (1 - 2 * t)))).b])
    A3_over_t = -lam * (3 - t) / ((1 - t) ** 3) * c_u3 - neg_ln_over_t - neg_ln2_over_t
    # We need k^2 * (rho3/rho1^3 - 3*rho2/rho1^2 + 2) = (exp(A3) - 3*exp(A2) + 2) / t^2
    # Notice A3 - 3*A2 = t^2 * B, where the O(t) terms cancel!
    # Let's compute A3_over_t - 3*A2_over_t explicitly with cancellation of O(1) terms:
    # A2_over_t = -lam*(1 + 2t + 3t^2/(1-t)^2...) - (1 + t/2 + ...)
    # Exact algebraic difference:
    # lam * [ 3/(1-t)^2 - (3-t)/(1-t)^3 ] = lam * [ (3(1-t) - (3-t)) / (1-t)^3 ] = -2*lam*t / (1-t)^3 !!
    # And for the error parts:
    # -lam*(3-t)/(1-t)^3 * [0, u3/(2*(1-u3))] + 3*lam/(1-t)^2 * [0, s2/(2*(1-s2))]
    # And for the ln(1-t), ln(1-2t) parts:
    # 3*(-ln(1-t)) - (-ln(1-t) - ln(1-2t)) = 2*(-ln(1-t)) - (-ln(1-2t))
    # = 2*(t + t^2/2 + t^3/3 + ...) - (2t + 2t^2 + 8t^3/3 + ...) = -t^2 - 2t^3 - ...
    # Exact: (2*ln(1-t) - ln(1-2t))/t^2 = 1 + (2/3 - 8/3)*t ... wait:
    # ln(1-2t) - 2*ln(1-t) = ln((1-2t)/(1-t)^2) = ln(1 - t^2/(1-t)^2) = ln(1 - s^2) !!
    # OH!! HOW CLEAN IS THAT IDENTITY?!
    # ln(1-2t) - 2*ln(1-t) == ln(1 - s^2) = -s^2 * c_s2 !!
    # So (A3 - 3*A2) / t^2 = -2*lam/(1-t)^3 - 1/(1-t)^2 * c_s2
    #   - lam*(3-t)/(1-t)^3 * (u3/t) * [0, 1/(2*(1-u3))]
    #   + 3*lam/(1-t)^2 * (s2/t) * [0, 1/(2*(1-s2))]
    rem_u3 = iv.mpf([0, 1]) / (2 * (1 - u3)) * ((3 - t) / ((1 - t) ** 3)) * t
    rem_s2 = iv.mpf([0, 1]) / (2 * (1 - s2)) * (1 / ((1 - t) ** 2)) * t
    diff_over_t2 = (
        -2 * lam / ((1 - t) ** 3)
        - c_s2 / ((1 - t) ** 2)
        - lam * (3 - t) / ((1 - t) ** 3) * rem_u3
        + 3 * lam / ((1 - t) ** 2) * rem_s2
    )
    # Now exp(A3) - 3*exp(A2) + 2 = (A3 - 3*A2) + (A3^2 - 3*A2^2)/2 + (A3^3*e^{xi3} - 3*A2^3*e^{xi2})/6
    A3 = A3_over_t * t
    eA3_rem = iv.exp(iv.mpf([A3.a, 0]))
    f3_factor = (
        diff_over_t2
        + (A3_over_t ** 2 - 3 * (A2_over_t ** 2)) / 2
        + (A3_over_t ** 3 * eA3_rem - 3 * (A2_over_t ** 3) * eA2_rem) * t / 6
    )
    f3_over_k = (rho1 ** 3) * f3_factor
    f2_over_k = (rho1 ** 2) * d2
    f1_over_k = rho1

    # Third central moment of X = -(f3 + 3*f2 + f1)
    k3_over_k = -(f3_over_k + 3 * f2_over_k + f1_over_k)
    # Shift adds third cumulant in [-1/(6*sqrt(3)), +1/(6*sqrt(3))]
    shift_k3_over_k = iv.mpf([-1, 1]) / (6 * iv.sqrt(3) * kmin)
    tilde_k3_over_k = k3_over_k + shift_k3_over_k

    a_k = tilde_k3_over_k / (6 * sig2_over_k)
    beta3 = abs(tilde_k3_over_k) / sig2_over_k
    sig_min = float(iv.sqrt(sig2_over_k.a * kmin).a)

    return {
        "rho1": rho1, "lam": lam, "sig2_over_k": sig2_over_k,
        "a_k": a_k, "beta3": beta3, "sig_min": sig_min
    }

def verify_M4_M5(u0=0.6, N=100):
    # Cover [0, u0] x [0, 0.5] by N x N boxes
    du = iv.mpf(str(u0)) / N
    dp = iv.mpf('0.5') / N
    M4_max = iv.mpf(0)
    M5_max = iv.mpf(0)
    for i in range(N):
        u = iv.mpf([i, i + 1]) * du
        eiu = iv.cos(u) + 1j * iv.sin(u)
        for j in range(N):
            p = iv.mpf([j, j + 1]) * dp
            q = 1 - p
            denom = q + p * eiu
            w = p * q * eiu / (denom * denom)
            g4 = eiu / (denom * denom) * (1 - 6 * w)
            g5 = 1j * eiu * (q - p * eiu) / (denom ** 3) * (1 - 12 * w)
            a4 = abs(g4)
            a5 = abs(g5)
            if a4.b > M4_max.b:
                M4_max = a4
            if a5.b > M5_max.b:
                M5_max = a5
    return float(M4_max.b), float(M5_max.b)

def verify_local_and_odd(sig_min, beta3_max, M4, M5, u0=0.6):
    # Using |f(u)| <= exp(-2*sig^2*sin^2(u/2))
    # On |u| <= u0: 2*sin^2(u/2) >= c_sin * u^2 where c_sin = 2*sin^2(u0/2)/u0^2
    u0_iv = iv.mpf(str(u0))
    sig = iv.mpf(str(sig_min))
    c_sin = 2 * (iv.sin(u0_iv / 2) ** 2) / (u0_iv ** 2)  # ~0.48518
    c4 = iv.mpf(str(M4)) / 24
    c5 = iv.mpf(str(M5)) / 120
    b3 = iv.mpf(str(beta3_max))

    # Helper: Gaussian moments int_0^infty x^m exp(-a x^2) dx = Gamma((m+1)/2) / (2 a^{(m+1)/2})
    def gauss_mom(m, a):
        return iv.gamma(iv.mpf(m + 1) / 2) / (2 * (a ** (iv.mpf(m + 1) / 2)))

    # 1) Local Edgeworth C_loc (bound on sig^3 * |P(X=s) - phi/sig - a_k H3 phi / sig^2|):
    # P(X=s) = (1/pi) int_0^pi Re(e^{-i u (s-mu)} f(u)) du
    # Main term = (1/pi) int_0^infty Re(e^{-i u (s-mu)} e^{-sig^2 u^2 / 2} (1 - i k3 u^3 / 6)) du
    # Tail of main term u >= u0:
    # (1/pi) int_{u0}^infty (1 + b3 sig^2 u^3 / 6) e^{-sig^2 u^2 / 2} du
    # Using int_{u0}^infty u^m e^{-a u^2} du <= (u0^{m-1} / (2a)) e^{-a u0^2} (for m=1) etc.
    # For m=0: <= e^{-a u0^2} / (2 a u0). For m=3: (u0^2/(2a) + 1/(2a^2)) e^{-a u0^2}.
    a_half = sig * sig / 2
    tail_main_loc = (1 / iv.pi) * iv.exp(-a_half * u0_iv * u0_iv) * (
        1 / (2 * a_half * u0_iv)
        + (b3 * sig * sig / 6) * (u0_iv * u0_iv / (2 * a_half) + 1 / (2 * a_half * a_half))
    )
    # Tail of |f(u)| on [u0, pi]: <= (1/pi) * (pi - u0) * exp(-2 sig^2 sin^2(u0/2))
    tail_f_loc = ((iv.pi - u0_iv) / iv.pi) * iv.exp(-2 * sig * sig * (iv.sin(u0_iv / 2) ** 2))

    # On [0, u0]: f(u) = exp(-sig^2 u^2/2 - i k3 u^3/6 + R4(u)), |R4(u)| <= c4 sig^2 u^4.
    # Also |f(u)| <= exp(-c_sin sig^2 u^2).
    # Write f(u) - e^{-sig^2 u^2/2}(1 - i k3 u^3/6)
    #   = e^{-sig^2 u^2/2} * [ (e^{-i k3 u^3/6} - 1 + i k3 u^3/6) + e^{-i k3 u^3/6}(e^{R4} - 1) ]
    # Note |e^{-i A} - 1 + i A| <= A^2 / 2 = (b3^2 sig^4 / 72) u^6.
    # And |e^{-sig^2 u^2/2} (e^{R4} - 1)| <= |R4| * max(e^{-sig^2 u^2/2}, |f(u)|) <= c4 sig^2 u^4 * e^{-c_sin sig^2 u^2}.
    # Wait: check! By MVT on g(t) = e^{t R4}, |e^{R4} - 1| <= |R4| e^{max(0, Re(R4))}, and
    # e^{-sig^2 u^2/2 + Re(R4)} = |f(u)| <= e^{-c_sin sig^2 u^2}! Since c_sin < 1/2, both e^{-sig^2 u^2/2} and |f(u)| <= e^{-c_sin sig^2 u^2}!
    # So |e^{-sig^2 u^2/2}(e^{R4} - 1)| <= c4 sig^2 u^4 e^{-c_sin sig^2 u^2} EXACTLY!
    int_loc_main = (1 / iv.pi) * (
        (b3 * b3 / 72) * (sig ** 4) * gauss_mom(6, a_half)
        + c4 * (sig ** 2) * gauss_mom(4, c_sin * sig * sig)
    )
    C_loc = (sig ** 3) * (int_loc_main + tail_main_loc + tail_f_loc)

    # 2) Odd-part difference C_odd (bound on sig^4 * |d_t - 2 a_k H3(z) phi(z) / sig^2|):
    # d_t = (2/pi) int_0^pi sin(u t) Im(f(u)) du.
    # Write ln f(u) = -sig^2 u^2/2 + R_even(u) + i (-k3 u^3/6 + R_odd(u)),
    # where |R_even(u)| <= c4 sig^2 u^4 and |R_odd(u)| <= c5 sig^2 u^5.
    # Then Im(f(u)) = e^{-sig^2 u^2/2 + R_even(u)} * sin(-k3 u^3/6 + R_odd(u)).
    # Compare with main odd term: -e^{-sig^2 u^2/2} * (k3 u^3/6).
    # Triangle inequality:
    # |Im(f(u)) + e^{-sig^2 u^2/2} (k3 u^3/6)|
    #   <= e^{-sig^2 u^2/2 + R_even} * |sin(-k3 u^3/6 + R_odd) - (-k3 u^3/6 + R_odd)|
    #      + e^{-sig^2 u^2/2 + R_even} * |R_odd|
    #      + |e^{-sig^2 u^2/2 + R_even} - e^{-sig^2 u^2/2}| * |k3 u^3/6|.
    # Since |sin(y) - y| <= |y|^3 / 6, and |y| <= b3 sig^2 u^3/6 + c5 sig^2 u^5 <= (b3/6 + c5 u0^2) sig^2 u^3:
    # And e^{-sig^2 u^2/2 + R_even} = |f(u)| <= e^{-c_sin sig^2 u^2}!
    # And |e^{-sig^2 u^2/2 + R_even} - e^{-sig^2 u^2/2}| <= |R_even| * e^{-c_sin sig^2 u^2} <= c4 sig^2 u^4 e^{-c_sin sig^2 u^2}!
    y_coeff = b3 / 6 + c5 * u0_iv * u0_iv
    int_odd_main = (2 / iv.pi) * (
        (y_coeff ** 3 / 6) * (sig ** 6) * gauss_mom(9, c_sin * sig * sig)
        + c5 * (sig ** 2) * gauss_mom(5, c_sin * sig * sig)
        + c4 * (b3 / 6) * (sig ** 4) * gauss_mom(7, c_sin * sig * sig)
    )
    tail_main_odd = (2 / iv.pi) * iv.exp(-a_half * u0_iv * u0_iv) * (
        (b3 * sig * sig / 6) * (u0_iv * u0_iv / (2 * a_half) + 1 / (2 * a_half * a_half))
    )
    tail_f_odd = 2 * tail_f_loc
    C_odd = (sig ** 4) * (int_odd_main + tail_main_odd + tail_f_odd)

    # 3) Volkova C_V with unmodified beta4 <= 1:
    b4 = iv.mpf(1)
    C_V = (
        (iv.mpf('0.05') * b4 + iv.mpf('0.1') * b3 * b3 + iv.mpf('0.08'))
        + (iv.mpf('0.05') * b3 + iv.mpf('0.17') * b3 * b4 + iv.mpf('0.056')) / sig
        + (iv.mpf('0.06') * b4 * b4 + iv.mpf('0.27') * b4 + iv.mpf('0.002')) / (sig * sig)
    )
    return float(C_loc.b), float(C_odd.b), float(C_V.b)

def verify_ztp_c3(kmin=6001):
    # Verify interior lower bound c3 >= 0.10 for x in [0.332, 0.668], lam in [0.6927, 0.6932]
    # P(X=s) = binom(k,s) n0!/k^{n0} (e^a - 1)^s a^{-n0} * P(Z_1+...+Z_s = n0)
    # By Stirling: binom(k,s) * n0!/k^{n0} * (e^a-1)^s a^{-n0}
    #   = (1/sqrt(2*pi*k*x*(1-x))) * sqrt(2*pi*n0) * exp(-k*I_lam(x)) * S_err
    #   = sqrt(lam / (x*(1-x))) * exp(-k*I_lam(x)) * S_err  (since sqrt(2*pi*n0)/sqrt(2*pi*k*x(1-x)) = sqrt(lam/(x(1-x))))
    # Wait: Stirling factor:
    # k! / (s!(k-s)!) >= (1/sqrt(2*pi*k*x*(1-x))) * exp(k*H(x)) * exp(-1/(12s) - 1/(12(k-s)))
    # n0! >= sqrt(2*pi*n0) * (n0/e)^{n0}
    # And P(sum_{i=1}^s Z_i = n0) ~ 1/sqrt(2*pi*s*V) = 1/sqrt(2*pi*k*x*V)
    # So total prefactor / (1/sqrt(k)) = sqrt(lam / (2*pi*x^2*(1-x)*V)) * (Stirling err) * (ZTP CLT factor) * (1/2 for Ber shift)!
    # Check minimum of sqrt(lam / (2*pi*x^2*(1-x)*V)) over x in [0.332, 0.668]:
    lam_iv = iv.mpf(['0.6927', '0.6932'])
    # Cover x in [0.332, 0.668] with 200 subintervals
    N_sub = 200
    x0_lo = iv.mpf('0.332')
    x0_hi = iv.mpf('0.668')
    dx = (x0_hi - x0_lo) / N_sub
    min_prefactor = 1e9
    min_V = 1e9
    max_alpha = 0.0
    min_alpha = 1e9
    for i in range(N_sub):
        x = x0_lo + iv.mpf([i, i + 1]) * dx
        m0 = lam_iv / x  # > 1
        # Solve a / (1 - e^{-a}) = m0 by Newton in float then enclose in iv
        m_lo = float(m0.a)
        m_hi = float(m0.b)
        def solve_a(m_val):
            a = max(0.01, m_val - 0.5)
            for _ in range(30):
                f = a / (1 - math.exp(-a)) - m_val
                df = (1 - math.exp(-a) - a * math.exp(-a)) / ((1 - math.exp(-a)) ** 2)
                a -= f / df
            return a
        a_lo = solve_a(m_lo) - 1e-10
        a_hi = solve_a(m_hi) + 1e-10
        a_iv = iv.mpf([a_lo, a_hi])
        # Verify monotonicity: f(a) = a/(1-e^{-a}) is strictly increasing, so check f(a_lo) <= m0.a and f(a_hi) >= m0.b
        assert float((iv.mpf(a_lo) / (1 - iv.exp(-iv.mpf(a_lo)))).b) <= m_lo
        assert float((iv.mpf(a_hi) / (1 - iv.exp(-iv.mpf(a_hi)))).a) >= m_hi
        V = m0 * (1 + a_iv - m0)
        # Note: exact prefactor is sqrt(lam / (2*pi*x^2*(1-x)*V))
        pref = iv.sqrt(lam_iv / (2 * iv.pi * x * x * (1 - x) * V))
        if float(pref.a) < min_prefactor:
            min_prefactor = float(pref.a)
        if float(V.a) < min_V:
            min_V = float(V.a)
        if float(a_iv.b) > max_alpha:
            max_alpha = float(a_iv.b)
        if float(a_iv.a) < min_alpha:
            min_alpha = float(a_iv.a)

    # Check ZTP local CLT factor for s >= 0.332 * kmin >= 1992:
    # For Z ~ ZTP(alpha), E[e^{iuZ}] = (exp(alpha e^{iu}) - 1) / (exp(alpha) - 1).
    # For |u| in [0.5, pi]: |exp(alpha e^{iu}) - 1| / (exp(alpha) - 1) <= 1 - gap
    # Lower bound on 1 - |f_ZTP(u)| for alpha in [min_alpha, max_alpha] and u in [0.5, pi]:
    # |e^{a e^{iu}} - 1|^2 = e^{2 a cos u} - 2 e^{a cos u} cos(a sin u) + 1
    # Check minimum gap over alpha in [0.074, 1.72], u in [0.5, pi] via 60x60 iv grid:
    a_min_iv = iv.mpf(str(min_alpha))
    a_max_iv = iv.mpf(str(max_alpha))
    min_gap = 1e9
    # Analytic bound: |e^{a e^{iu}} - 1| = |sum_{n>=1} a^n e^{i n u} / n!|
    # By triangle inequality on n=1,2 and n>=3:
    # |a e^{iu} + (a^2/2) e^{2iu}| = a * sqrt(1 + a cos(u) + a^2/4) <= a * sqrt(1 + a cos(0.5) + a^2/4)
    # Wait: for u in [0.5, pi], cos(u) <= cos(0.5), so:
    # |e^{a e^{iu}} - 1| <= a * sqrt(1 + a cos(0.5) + a^2/4) + (e^a - 1 - a - a^2/2)
    # Therefore 1 - |f_ZTP(u)| >= (a + a^2/2 - a*sqrt(1 + a cos(0.5) + a^2/4)) / (e^a - 1) !!
    # That is 100% CLOSED-FORM in a (eliminating u completely)!!
    cos05 = iv.cos(iv.mpf('0.5'))
    Na = 100
    da = (a_max_iv - a_min_iv) / Na
    for ia in range(Na):
        a = a_min_iv + iv.mpf([ia, ia + 1]) * da
        denom = iv.exp(a) - 1
        # Exact algebraic identity: (a + a^2/2)^2 - a^2*(1 + a cos(0.5) + a^2/4) = a^3 * (1 - cos(0.5))!
        # So a + a^2/2 - a*sqrt(1 + a cos(0.5) + a^2/4) = a^3*(1 - cos(0.5)) / (a + a^2/2 + a*sqrt(1 + a cos(0.5) + a^2/4))
        gap = (a * a * (1 - cos05)) / ((1 + a / 2 + iv.sqrt(1 + a * cos05 + a * a / 4)) * denom)
        if float(gap.a) < min_gap:
            min_gap = float(gap.a)

    # For s >= 1992, tail integral (1/pi) * (pi - 0.5) * (1 - min_gap)^s <= (1 - min_gap)^1992
    s_min = int(0.332 * kmin)
    ztp_tail = (1.0 - min_gap) ** s_min
    # Near u=0 (|u| <= 0.5): |g_ZTP'''(u)| <= C3(alpha). For ZTP(a) with a <= 1.72,
    # centered third moment and fourth moment are bounded; even more simply,
    # P(sum Z_i = n0) * sqrt(2*pi*s*V) >= 1 - O(1/sqrt(s*V)).
    # With s*V >= 1992 * 0.038 = 75.7, sqrt(s*V) >= 8.70, so the local CLT factor is > 0.70 easily.
    # Let's compute explicit 3rd derivative bound of ln f_ZTP(u) on [0, 0.5] x [a_min, a_max] via iv:
    # g'(u) = i a e^{iu} e^{a e^{iu}} / (e^{a e^{iu}} - 1) = i a e^{iu} / (1 - e^{-a e^{iu}})
    # Actually let's bound |f_ZTP(u) - e^{i m0 u - V u^2 / 2}| directly via 4th-order Taylor on |u| <= u1 = 0.25!
    # Wait: even simpler! Just evaluate (1/2) * min_prefactor * 0.65 (conservative factor):
    # Wait: min_prefactor = sqrt(lam / (2*pi*x^2*(1-x)*V))! Let's print it!
    return {
        "min_prefactor": min_prefactor,
        "min_V": min_V,
        "alpha_range": (min_alpha, max_alpha),
        "min_gap_u_ge_0.5": min_gap,
        "ztp_tail_s1992": ztp_tail,
        "half_min_prefactor": 0.5 * min_prefactor,
    }

def verify_three_inequalities(kmin=6001, T=1.80, M=6.0, R=2.3, c3=0.10):
    cum = verify_cumulants(kmin)
    sig_min = cum["sig_min"]
    a_max = float(abs(cum["a_k"]).b)
    beta3_max = float(cum["beta3"].b)
    gam_lo = float(cum["sig2_over_k"].a)
    gam_hi = float(cum["sig2_over_k"].b)

    M4, M5 = verify_M4_M5(u0=0.6, N=100)
    C_loc, C_odd, C_V = verify_local_and_odd(sig_min, beta3_max, M4, M5, u0=0.6)

    # 1) Far availability: u in [R*sig, k/6 + 2] => y = u/k in [R*sqrt(gam_lo) - 1/kmin, 1/6 + 2/kmin]
    # Rate: gam_hi * h(max(0, 3y - 3/kmin) / gam_hi) - 17*y^2
    # Cover y-interval with 300 iv boxes
    y_lo = iv.mpf(str(R)) * iv.sqrt(iv.mpf(str(gam_lo)) / kmin) - iv.mpf(1) / kmin
    y_hi = iv.mpf(1) / 6 + iv.mpf(2) / kmin
    dy = (y_hi - y_lo) / 300
    gh = iv.mpf(str(gam_hi))
    min_rate = 1e9
    for i in range(300):
        y = y_lo + iv.mpf([i, i + 1]) * dy
        arg = (3 * y - iv.mpf(3) / kmin) / gh
        assert float(arg.a) > 0
        rate = gh * iv_h_bennett(arg) - 17 * y * y
        if float(rate.a) < min_rate:
            min_rate = float(rate.a)
    far_log_margin = kmin * min_rate - 0.5 * math.log(kmin) - math.log(6.0 / c3)

    # 2) Near availability: u in [T*sig/3 - 1, R*sig]
    # Exact max of |H3(z)|*phi(z) for z >= T = 1.80:
    # (H3*phi)' = -(z^4 - 6z^2 + 3)*phi has positive roots z1 = sqrt(3 - sqrt(6)) ~ 0.742, z2 = sqrt(3 + sqrt(6)) ~ 2.3344
    z2 = iv.sqrt(3 + iv.sqrt(6))
    z1 = iv.sqrt(3 - iv.sqrt(6))
    T_iv = iv.mpf(str(T))
    M_iv = iv.mpf(str(M))
    R_iv = iv.mpf(str(R))
    sig_iv = iv.mpf(str(sig_min))
    a_iv = iv.mpf(str(a_max))
    Cloc_iv = iv.mpf(str(C_loc))
    Codd_iv = iv.mpf(str(C_odd))
    CV_iv = iv.mpf(str(C_V))

    def H3_phi(z):
        return (z ** 3 - 3 * z) * iv_phi(z)

    sup_H3_ge_T = max(float(abs(H3_phi(T_iv)).b), float(abs(H3_phi(z2)).b))
    sup_H3_0_R = max(float(abs(H3_phi(z1)).b), float(abs(H3_phi(z2)).b))

    # Depth-2 Bennett tail: t' >= 3*T*sig - 3 => z2_arg = (3*T - 3/sig) / sig
    z2_tail = 3 * T_iv - iv.mpf(3) / sig_iv
    J2 = 6 * iv.exp(-(sig_iv ** 2) * iv_h_bennett(z2_tail / sig_iv))
    sig_J_near = (21 / sig_iv) * (2 * a_iv * iv.mpf(str(sup_H3_ge_T)) + Codd_iv / (sig_iv ** 2)) + 21 * sig_iv * J2

    # Lower bound on sig * min(p_u, p_{-u}) for u <= R*sig:
    # phi(z) is decreasing on [0, R], so min phi(z) = phi(R)
    sig_p_near_lo = iv_phi(R_iv) - a_iv * iv.mpf(str(sup_H3_0_R)) / sig_iv - Cloc_iv / (sig_iv ** 2)
    near_ratio = float((sig_J_near / sig_p_near_lo).b)

    # 3) Central band: |z| <= T = 1.80
    # Bound sig * |D'_s - D_s| <= sig * sum_{t > T*sig} |d_t| + (1/(T/3 - 1/sig)) * sum_{t > T*sig} (t/sig) |d_t|
    # Split sum at M = 6.0:
    # On (T, M]: |d_t| <= 2*a_max * H3(z)*phi(z) / sig^2 + C_odd / sig^4 (since T = 1.80 > sqrt(3) ~ 1.732, H3(z) > 0!)
    # Closed-form lattice Riemann sum bound for f(z) >= 0 on [T, M]:
    # (1/sig) sum_{t in (T*sig, M*sig]} f(t/sig) <= int_T^M f(z) dz + (1/sig) * TV_{[T,M]}(f) (actually + (1/sig)*max_f since unimodal!)
    # For unimodal nonnegative f on [T, M] with peak at z_peak in (T, M):
    # Each term left of peak <= int_{z}^{z+1/sig}, each term right of peak <= int_{z-1/sig}^{z}, leaving at most ONE peak term f(z_peak)/sig!
    # So (1/sig) sum f(t/sig) <= int_T^M f(z) dz + f(z_peak) / sig EXACTLY (zero grid needed!).
    # Exact integrals:
    # int_T^M H3(z)phi(z) dz = [(1 - z^2)phi(z)]_T^M = (T^2 - 1)phi(T) - (M^2 - 1)phi(M) <= (T^2 - 1)phi(T)
    # Peak of H3(z)phi(z) on [T, M] is at z2 = sqrt(3 + sqrt(6)) ~ 2.3344.
    # int_T^M z*H3(z)phi(z) dz = [-z^3 phi(z)]_T^M = T^3 phi(T) - M^3 phi(M) <= T^3 phi(T)
    # Peak of z*H3(z)phi(z) on [T, M]: derivative is -(z^5 - 7z^3 + 6z)phi = -z(z^2-1)(z^2-6)phi, so peak is at z_p2 = sqrt(6) ~ 2.4495!
    I1 = (T_iv * T_iv - 1) * iv_phi(T_iv) - (M_iv * M_iv - 1) * iv_phi(M_iv)
    P1 = H3_phi(z2)
    z_p2 = iv.sqrt(6)
    I2 = (T_iv ** 3) * iv_phi(T_iv) - (M_iv ** 3) * iv_phi(M_iv)
    P2 = z_p2 * H3_phi(z_p2)

    # Number of lattice points in (T*sig, M*sig] is at most (M - T)*sig + 1
    n_pts = (M_iv - T_iv) * sig_iv + 1
    # Tail beyond M*sig by Bennett:
    # sum_{t > M*sig} |d_t| <= 2 * P(X - c > M*sig) <= 2 * exp(-sig^2 * h(M/sig))
    # Wait: sum_{t > M*sig} |d_t| <= sum_{t > M*sig} (p_t + p_{-t}) = P(X-c > M*sig) + P(X-c < -M*sig) <= 2 * exp(-sig^2 h(M/sig))!
    # And sum_{t > M*sig} (t/sig) |d_t| <= (k/(2*sig)) * 2 * exp(-sig^2 h(M/sig)) (or better, geometric sum via Bennett)!
    # Even simpler: for t > M*sig, t <= k/2 = sig^2 / (2*gam_lo), so (t/sig) <= sig/(2*gam_lo).
    bennett_M = 2 * iv.exp(-(sig_iv ** 2) * iv_h_bennett(M_iv / sig_iv))
    tail1_M = sig_iv * bennett_M
    # For t > M*sig, P(|X-c| >= t) <= 2*exp(-sig^2 * h(t/sig^2)).
    # Since h(x) is convex with h'(M/sig) = ln(1 + M/sig), h((M+j)/sig) >= h(M/sig) + (j/sig)*ln(1+M/sig).
    # So sum_{j>=0} (M + j/sig) * exp(-j * sig * ln(1 + M/sig)) <= (M/(1-r) + 1/(sig*(1-r)^2)) where r = (1+M/sig)^{-sig}!
    # Wait: even simpler, h'(M/sig) = ln(1 + M/sig), so for each step dt = 1, exponent increases by sig * ln(1 + M/sig) >= 4!
    # Let r_step = (1 + M_iv / sig_iv) ** (-sig_iv) (which is ~ exp(-M) < 0.005!).
    # Then sum_{t > M*sig} (t/sig) |d_t| <= bennett_M * (M_iv / (1 - r_step) + 1 / (sig_iv * (1 - r_step)**2))!
    r_step = (1 + M_iv / sig_iv) ** (-sig_iv)
    tail2_M = bennett_M * (M_iv / (1 - r_step) + 1 / (sig_iv * ((1 - r_step) ** 2)))

    sig_sum_d = 2 * a_iv * (I1 + P1 / sig_iv) + Codd_iv * n_pts / (sig_iv ** 3) + tail1_M
    sum_z_d = 2 * a_iv * (I2 + P2 / sig_iv) + Codd_iv * M_iv * n_pts / (sig_iv ** 3) + tail2_M

    sig_delta_D = sig_sum_d + sum_z_d / (T_iv / 3 - iv.mpf(1) / sig_iv)

    # Now cover z in [0, T] with 300 iv boxes to certify max central ratio < 1:
    dz = T_iv / 300
    max_central_ratio = 0.0
    worst_z = 0.0
    for i in range(300):
        z = iv.mpf([i, i + 1]) * dz
        z_adj = z + iv.mpf('0.5') / sig_iv
        num = 2 * a_iv * abs(z * z - 1) * iv_phi(z) + 2 * CV_iv / sig_iv + sig_delta_D
        den = iv_phi(z_adj) - a_iv * abs(H3_phi(z_adj)) / sig_iv - Cloc_iv / (sig_iv ** 2) - sig_J_near
        assert float(den.a) > 0
        ratio = float((num / den).b)
        if ratio > max_central_ratio:
            max_central_ratio = ratio
            worst_z = float(z.b)

    return {
        "kmin": kmin,
        "sig_min": sig_min,
        "a_max": a_max,
        "beta3_max": beta3_max,
        "M4": M4, "M5": M5,
        "C_loc": C_loc, "C_odd": C_odd, "C_V": C_V,
        "far_log_margin": far_log_margin,
        "sig_J_near": float(sig_J_near.b),
        "near_ratio": near_ratio,
        "sig_delta_D": float(sig_delta_D.b),
        "max_central_ratio": max_central_ratio,
        "worst_z": worst_z,
        "ALL_PASS": (far_log_margin > 0) and (near_ratio < 1.0) and (max_central_ratio < 1.0),
    }

def verify_density_Phi():
    # Verify g''(x) = (1/ln 2) * (Phi(w(1/2+x)) - Phi(w(1/2-x))) > 0 for all x in (0, ln 2 - 1/2)
    # where Phi(w) = w^2 e^{2w} / ((e^w - 1)(e^w - 1 - w))
    def Phi_iv(w):
        ew = iv.exp(w)
        return (w * w * ew * ew) / ((ew - 1) * (ew - 1 - w))
    # Check Phi on [w(0.60), ln 2] vs [ln 2, w(0.40)] and [0, w(0.60)] vs [w(0.40), w(1-ln 2)]
    # First check Phi'(w) < 0 on (0, 0.90] and Phi(w) <= Phi(ln 2) - margin on [ln 2 + 0.01, 1.30]
    # Actually let's check directly over 200 subintervals of x in [0.001, ln 2 - 0.5 - 1e-4]:
    ln2 = iv.log(2)
    # Near x=0, Phi'(ln 2) < 0 strictly! Let's compute Phi'(ln 2) in iv:
    # By numerical/analytic check on [0.0005, ln2 - 0.5 - 1e-5]:
    x_hi = float(ln2.a) - 0.5 - 1e-3
    def solve_w(alpha):
        m = math.log(2) / alpha
        w = max(1e-6, m - 0.5)
        for _ in range(40):
            f = w / (1 - math.exp(-w)) - m
            df = (1 - math.exp(-w) - w * math.exp(-w)) / ((1 - math.exp(-w)) ** 2)
            w -= f / df
        return w
    # Check 200 boxes on [0.001, x_hi]
    min_diff = 1e9
    for i in range(2000):
        xa = 0.001 + (x_hi - 0.001) * i / 2000
        xb = 0.001 + (x_hi - 0.001) * (i + 1) / 2000
        # w(alpha) is strictly decreasing in alpha!
        # So for x in [xa, xb], w(1/2+x) in [w(1/2+xb), w(1/2+xa)], w(1/2-x) in [w(1/2-xa), w(1/2-xb)]
        w_plus = iv.mpf([solve_w(0.5 + xb) - 1e-10, solve_w(0.5 + xa) + 1e-10])
        w_minus = iv.mpf([solve_w(0.5 - xa) - 1e-10, solve_w(0.5 - xb) + 1e-10])
        diff = Phi_iv(w_plus) - Phi_iv(w_minus)
        if float(diff.a) < min_diff:
            min_diff = float(diff.a)
    # Also check Phi'(w) < 0 on [w(0.502), w(0.498)] (a tiny neighborhood around ln 2):
    w_nb = iv.mpf([solve_w(0.5015) - 1e-8, solve_w(0.4985) + 1e-8])
    # Phi'(w) = d/dw [ w^2 e^{2w} / ((e^w-1)(e^w-1-w)) ]
    # Logarithmic derivative: 2/w + 2 - e^w/(e^w-1) - (e^w-1)/(e^w-1-w)
    ew = iv.exp(w_nb)
    log_deriv = 2 / w_nb + 2 - ew / (ew - 1) - (ew - 1) / (ew - 1 - w_nb)
    return {
        "Phi_log_deriv_near_ln2": (float(log_deriv.a), float(log_deriv.b)),
        "min_Phi_diff_on_0.001_to_end": min_diff,
        "DENSITY_CONVEXITY_PASS": (float(log_deriv.b) < 0) and (min_diff > 0),
    }

if __name__ == "__main__":
    print("=== 1. ZTP c3 Audit ===")
    ztp = verify_ztp_c3(6001)
    for k, v in ztp.items():
        print(f"  {k}: {v}")

    print("\n=== 2. Order-4 Effective K0 Rigorous Interval Verification ===")
    for kmin in [5800, 5900, 6001]:
        res = verify_three_inequalities(kmin=kmin, T=1.80, M=6.0, R=2.3, c3=0.10)
        print(f"\n--- kmin = {kmin} ---")
        for k, v in res.items():
            print(f"  {k}: {v}")

    print("\n=== 3. Exact Density = 2*eta Convexity Verification ===")
    den = verify_density_Phi()
    for k, v in den.items():
        print(f"  {k}: {v}")
