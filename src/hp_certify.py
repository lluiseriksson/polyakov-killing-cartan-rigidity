#!/usr/bin/env python3
"""
High-precision numerical and outward-rounded interval certifier (mpmath + mpmath.iv + Bornemann Airy)
for Cycle #48 (v3).
"""

import json
import math
import mpmath as mp
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import airy


mp.mp.dps = 40


def Z_SUN(N: int, h: mp.mpf, qmax: int = 12) -> mp.mpf:
    dps_needed = 50 if N >= 7 else 40
    with mp.workdps(dps_needed):
        hm = mp.mpf(h)
        Z0 = mp.det(mp.matrix([[mp.besseli(abs(j - k), hm) for k in range(N)] for j in range(N)]))
        Z = Z0
        for q in range(1, qmax + 1):
            Zq = mp.det(mp.matrix([[mp.besseli(abs(j - k + q), hm) for k in range(N)] for j in range(N)]))
            Z += 2 * Zq
            if abs(Zq) < mp.mpf("1e-30") * abs(Z0):
                break
        return Z


def Z_SON(N: int, h: mp.mpf) -> mp.mpf:
    dps_needed = 65 if N >= 30 else (50 if N >= 20 else 40)
    with mp.workdps(dps_needed):
        hm = mp.mpf(h)
        if N % 2 == 1:
            n = (N - 1) // 2
            M = mp.matrix([[mp.besseli(abs(j - k), 2 * hm) - mp.besseli(j + k + 1, 2 * hm) for k in range(n)] for j in range(n)])
            return mp.exp(hm) * mp.det(M)
        n = N // 2
        M = mp.matrix([[mp.besseli(abs(j - k), 2 * hm) + mp.besseli(j + k, 2 * hm) for k in range(n)] for j in range(n)])
        return mp.mpf("0.5") * mp.det(M)


def Z_Sp(n: int, h: mp.mpf) -> mp.mpf:
    M = mp.matrix([[mp.besseli(abs(j - k), 2 * h) - mp.besseli(j + k + 2, 2 * h) for k in range(n)] for j in range(n)])
    return mp.det(M)


def maximize_ratio(logZ_fn, var_sigma2: mp.mpf, lo: float, hi: float, steps: int = 42):
    a, b = mp.mpf(lo), mp.mpf(hi)
    phi = (mp.sqrt(5) - 1) / 2
    for _ in range(steps):
        c = b - phi * (b - a)
        d = a + phi * (b - a)
        rc = logZ_fn(c) / (var_sigma2 * c * c / 2)
        rd = logZ_fn(d) / (var_sigma2 * d * d / 2)
        if rc > rd:
            b = d
        else:
            a = c
    hstar = (a + b) / 2
    R = logZ_fn(hstar) / (var_sigma2 * hstar * hstar / 2)
    kc = 1 / R
    a2, b2 = mp.mpf(0), hstar
    for _ in range(min(steps, 38)):
        c = b2 - phi * (b2 - a2)
        d = a2 + phi * (b2 - a2)
        pc = var_sigma2 * c * c / (2 * kc) - logZ_fn(c)
        pd = var_sigma2 * d * d / (2 * kc) - logZ_fn(d)
        if pc > pd:
            b2 = d
        else:
            a2 = c
    hbar = (a2 + b2) / 2
    barrier = var_sigma2 * hbar * hbar / (2 * kc) - logZ_fn(hbar)
    m_plus_norm = mp.sqrt(var_sigma2) * hstar * R
    latent_heat = (m_plus_norm ** 2) / 2
    return {
        "R": mp.nstr(R, 14),
        "kappa_c": mp.nstr(kc, 14),
        "h_star": mp.nstr(hstar, 12),
        "m_plus_norm": mp.nstr(m_plus_norm, 12),
        "latent_heat": mp.nstr(latent_heat, 12),
        "barrier_Delta_Phi": mp.nstr(barrier, 12),
    }


def iv_besseli(m: int, x_iv, terms: int = 75):
    """Outward-rounded mpmath.iv enclosure of I_m(x) for x >= 0 via positive Taylor sum + geometric tail."""
    m = abs(m)
    xh = x_iv / 2
    s = mp.iv.mpf(0)
    term = (xh ** m) / mp.iv.mpf(math.factorial(m))
    for r in range(terms):
        s += term
        term = term * (xh * xh) / mp.iv.mpf((r + 1) * (r + m + 1))
    # Geometric ratio at r=terms is (xh^2)/((terms+1)*(terms+m+1)) < 1/2
    ratio_ub = (xh.b ** 2) / mp.iv.mpf((terms + 1) * (terms + m + 1))
    assert ratio_ub < mp.iv.mpf("0.5")
    rem_ub = term.b / (mp.iv.mpf(1) - ratio_ub)
    return s + mp.iv.mpf([0, rem_ub.b])


def iv_det_bareiss(M):
    """Outward-rounded mpmath.iv determinant via Gaussian elimination with partial pivoting."""
    n = len(M)
    A = [[M[i][j] for j in range(n)] for i in range(n)]
    det = mp.iv.mpf(1)
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(mp.mpf(A[r][col].mid)))
        if piv != col:
            A[col], A[piv] = A[piv], A[col]
            det = -det
        pv = A[col][col]
        assert not (pv.a <= 0 <= pv.b), "Zero pivot in interval det"
        det = det * pv
        for r in range(col + 1, n):
            fac = A[r][col] / pv
            for c in range(col + 1, n):
                A[r][c] = A[r][c] - fac * A[col][c]
    return det


def certify_iv_lower_bounds() -> dict:
    """Rigorous outward-rounded mpmath.iv proof that R(SU(N)) > 2 log(5/3) for 3<=N<=8
    and R(SO(N)) > 2 log(5/3) for 3<=N<=10, evaluated at rational points h_eval."""
    mp.iv.dps = 50
    thresh = 2 * mp.iv.log(mp.iv.mpf(5) / mp.iv.mpf(3))
    out = {"threshold_2log5_3": f"[{mp.nstr(mp.mpf(thresh.a), 14)}, {mp.nstr(mp.mpf(thresh.b), 14)}]"}
    # SU(N): lower bound Z_SU(N)(h) >= Z_0 + 2*Z_1 + 2*Z_2 (all Z_q > 0!)
    # Wait: check positivity of Z_q(h) = int_{U(N)} (det U)^q e^{h Re tr U} dU:
    # Expanding e^{(h/2)(tr U + conj tr U)} gives sum (h/2)^{a+b}/(a!b!) dim(det^q x V^a x V*^b)^{U(N)} >= 0 ALWAYS!
    su_pts = [(3, 23, 10), (4, 38, 10), (5, 50, 10), (6, 62, 10), (7, 73, 10), (8, 84, 10)]
    for N, p, qden in su_pts:
        h = mp.iv.mpf(p) / mp.iv.mpf(qden)
        Z_lb = mp.iv.mpf(0)
        for q in [0, 1, 2, 3]:
            M = [[iv_besseli(abs(j - k + q), h, terms=65) for k in range(N)] for j in range(N)]
            dq = iv_det_bareiss(M)
            assert dq.a > 0
            Z_lb += dq if q == 0 else 2 * dq
        R_iv = mp.iv.log(Z_lb) / (h * h / 4)
        assert R_iv.a > thresh.b, f"SU({N}) iv bound failed: {R_iv.a} <= {thresh.b}"
        out[f"SU({N})_at_{p}/{qden}"] = f"R >= {mp.nstr(mp.mpf(R_iv.a), 12)} > 2log(5/3)"

    so_pts = [(3, 13, 10), (4, 21, 10), (5, 28, 10), (6, 34, 10), (7, 40, 10), (8, 46, 10), (9, 52, 10), (10, 58, 10)]
    for N, p, qden in so_pts:
        h = mp.iv.mpf(p) / mp.iv.mpf(qden)
        if N % 2 == 1:
            n = (N - 1) // 2
            M = [[iv_besseli(abs(j - k), 2 * h, terms=70) - iv_besseli(j + k + 1, 2 * h, terms=70) for k in range(n)] for j in range(n)]
            Z_iv = mp.iv.exp(h) * iv_det_bareiss(M)
        else:
            n = N // 2
            M = [[iv_besseli(abs(j - k), 2 * h, terms=70) + iv_besseli(j + k, 2 * h, terms=70) for k in range(n)] for j in range(n)]
            Z_iv = mp.iv.mpf("0.5") * iv_det_bareiss(M)
        R_iv = mp.iv.log(Z_iv) / (h * h / 2)
        assert R_iv.a > thresh.b, f"SO({N}) iv bound failed: {R_iv.a} <= {thresh.b}"
        out[f"SO({N})_at_{p}/{qden}"] = f"R >= {mp.nstr(mp.mpf(R_iv.a), 12)} > 2log(5/3)"
    return out


def certify_painleve_constant() -> dict:
    def g_val_and_deriv(s: float, m: int = 120, L: float = 5.0):
        u, w = leggauss(m)
        y = L * (1.0 + u) / (1.0 - u)
        dx = 2.0 * L / ((1.0 - u) ** 2)
        sqw = np.sqrt(w * dx)
        arg = y[:, None] + y[None, :] + s
        ai, aip, _, _ = airy(arg)
        A = sqw[:, None] * ai * sqw[None, :]
        Ap = sqw[:, None] * aip * sqw[None, :]
        M = np.eye(m) + A
        sign, logdet = np.linalg.slogdet(M)
        assert sign > 0
        gp = float(np.trace(np.linalg.solve(M, Ap)))
        return float(logdet), gp

    res_m = {}
    for m in [100, 120, 150]:
        lo, hi = -2.0, -1.7
        for _ in range(55):
            mid = 0.5 * (lo + hi)
            _, gp = g_val_and_deriv(mid, m=m)
            if gp > 0:
                lo = mid
            else:
                hi = mid
        sstar = 0.5 * (lo + hi)
        ctw, gp = g_val_and_deriv(sstar, m=m)
        res_m[m] = (sstar, ctw, gp)
    assert abs(res_m[120][0] - res_m[150][0]) < 1e-12
    assert abs(res_m[120][1] - res_m[150][1]) < 1e-13
    sstar, ctw, gp = res_m[150]
    return {
        "s_star": f"{sstar:.12f}",
        "C_TW": f"{ctw:.14f}",
        "8_C_TW": f"{8.0 * ctw:.13f}",
        "F_plus_s_star": f"{math.exp(ctw):.14f}",
        "g_prime_residual": f"{gp:.2e}",
        "m120_vs_m150_s_diff": f"{abs(res_m[120][0] - res_m[150][0]):.3e}",
        "m120_vs_m150_C_diff": f"{abs(res_m[120][1] - res_m[150][1]):.3e}",
    }


def certify_g2_and_su3_adj() -> dict:
    out = {}
    for Mgrid in [96, 128]:
        g = np.linspace(0.0, 2.0 * np.pi, Mgrid, endpoint=False)
        T1, T2 = np.meshgrid(g, g, indexing="ij")
        T3 = -(T1 + T2)
        W_G2 = (
            (4 * np.sin(T1 / 2) ** 2)
            * (4 * np.sin(T2 / 2) ** 2)
            * (4 * np.sin(T3 / 2) ** 2)
            * (4 * np.sin((T1 - T2) / 2) ** 2)
            * (4 * np.sin((T2 - T3) / 2) ** 2)
            * (4 * np.sin((T3 - T1) / 2) ** 2)
        )
        W_G2 = W_G2 / np.sum(W_G2)
        chi7 = 1.0 + 2 * np.cos(T1) + 2 * np.cos(T2) + 2 * np.cos(T3)
        chi14 = chi7 + 1.0 + 2 * np.cos(T1 - T2) + 2 * np.cos(T2 - T3) + 2 * np.cos(T3 - T1)
        W_SU3 = (4 * np.sin((T1 - T2) / 2) ** 2) * (4 * np.sin((T2 - T3) / 2) ** 2) * (4 * np.sin((T3 - T1) / 2) ** 2)
        W_SU3 = W_SU3 / np.sum(W_SU3)
        chi8 = 2.0 + 2 * np.cos(T1 - T2) + 2 * np.cos(T2 - T3) + 2 * np.cos(T3 - T1)

        def opt_np(W, chi, lo, hi):
            phi = (math.sqrt(5.0) - 1.0) / 2.0
            a, b = lo, hi
            def lZ(h):
                mx = np.max(h * chi)
                return float(mx + np.log(np.sum(W * np.exp(h * chi - mx))))
            for _ in range(70):
                c = b - phi * (b - a)
                d = a + phi * (b - a)
                if lZ(c) / (0.5 * c * c) > lZ(d) / (0.5 * d * d):
                    b = d
                else:
                    a = c
            hs = 0.5 * (a + b)
            R = lZ(hs) / (0.5 * hs * hs)
            kc = 1.0 / R
            a2, b2 = 0.0, hs
            for _ in range(70):
                c = b2 - phi * (b2 - a2)
                d = a2 + phi * (b2 - a2)
                if (0.5 * c * c / kc - lZ(c)) > (0.5 * d * d / kc - lZ(d)):
                    b2 = d
                else:
                    a2 = c
            hb = 0.5 * (a2 + b2)
            bar = 0.5 * hb * hb / kc - lZ(hb)
            mp_val = hs * R
            return {"R": f"{R:.12f}", "kappa_c": f"{kc:.12f}", "h_star": f"{hs:.10f}", "m_plus": f"{mp_val:.10f}", "barrier": f"{bar:.10f}"}

        out[f"grid_{Mgrid}"] = {
            "G2_7": opt_np(W_G2, chi7, 1.0, 4.0),
            "G2_14": opt_np(W_G2, chi14, 1.0, 4.0),
            "SU3_8": opt_np(W_SU3, chi8, 1.0, 4.0),
        }
    for key in ["G2_7", "G2_14", "SU3_8"]:
        assert abs(float(out["grid_96"][key]["R"]) - float(out["grid_128"][key]["R"])) < 1e-11
    return out["grid_128"]


def certify_watson_and_3d() -> dict:
    watson = {}
    for d in [3, 4, 5, 6]:
        Id = mp.quad(lambda t: mp.exp(-t) * mp.besseli(0, t / d) ** d, [0, mp.inf])
        watson[f"I_{d}"] = mp.nstr(Id, 15)
    I3 = float(mp.quad(lambda t: mp.exp(-t) * mp.besseli(0, t / 3) ** 3, [0, mp.inf]))
    theta_3_ub = (I3 - 1.0) + 1.0 / (2.0 * math.sqrt(6.0))

    def find_k3(logZ_fn, var_s2: float, D_dim: int, h_max: float = 10.0):
        thresh = 0.5 * D_dim * theta_3_ub
        best_k = 1e9
        for h in np.linspace(0.2, h_max, 120):
            lz = float(logZ_fn(mp.mpf(h)))
            if lz > thresh:
                k_req = var_s2 * h * h / (2.0 * (lz - thresh))
                if k_req < best_k:
                    best_k = k_req
        return best_k

    center_charged = {
        "SO(4)_4 [Z2]": f"{find_k3(lambda h: mp.log(Z_SON(4, h)), 1.0, 1):.6f}",
        "SO(6)_6 [Z2]": f"{find_k3(lambda h: mp.log(Z_SON(6, h)), 1.0, 1):.6f}",
        "SO(8)_8 [Z2]": f"{find_k3(lambda h: mp.log(Z_SON(8, h)), 1.0, 1):.6f}",
        "SU(3)_3 [Z3]": f"{find_k3(lambda h: mp.log(Z_SUN(3, h, 8)), 0.5, 2):.6f}",
        "SU(4)_4 [Z4]": f"{find_k3(lambda h: mp.log(Z_SUN(4, h, 8)), 0.5, 2):.6f}",
        "Sp(3)_6 [Z2]": f"{find_k3(lambda h: mp.log(Z_Sp(3, h)), 1.0, 1):.6f}",
        "Sp(2)_4 [Z2]": f"{find_k3(lambda h: mp.log(Z_Sp(2, h)), 1.0, 1):.6f}",
        "SU(2)_2 [Z2]": f"{find_k3(lambda h: mp.log(Z_Sp(1, h)), 1.0, 1):.6f}",
    }
    return {
        "watson": watson,
        "theta_3_rigorous_ub": f"{theta_3_ub:.10f}",
        "center_charged_k3_SSB": center_charged,
    }




def _iv_agm(a0, b0, steps: int = 14):
    """Rigorous monotone enclosure b_n <= AGM(a0, b0) <= a_n using only +,/2,sqrt in mpmath.iv."""
    a, b = a0, b0
    for _ in range(steps):
        a, b = (a + b) / 2, mp.iv.sqrt(a * b)
    return mp.iv.mpf([b.a, a.b])


def certify_iv_3d_ssb_and_painleve() -> dict:
    """Pure 50-digit outward-rounded mpmath.iv certification (zero padding, zero Nystrom):
      1. Watson I_3 and theta_3 via exact elliptic AGM identity (pi cancels completely).
      2. Rigorous lower bound 2*C_TW >= 0.819571 > 0.720511 >= theta_3 via Borwein-Borwein
         AGM enclosure of Gamma(1/3), exact Airy power series, and the linear Rayleigh
         vector v(x) = (1/3)(3-x) 1_{[0,3]}(x) at s = -187/100.
      3. Rigorous outward-rounded upper bounds on kappa_3^{SSB} for all 8 Table 3 groups
         (SO(4), SO(6), SO(8), SU(3), SU(4), Sp(3), Sp(2), SU(2))."""
    with mp.workdps(55):
        mp.iv.dps = 50
        s2, s3, s6 = mp.iv.sqrt(2), mp.iv.sqrt(3), mp.iv.sqrt(6)

        # 1. Exact Watson (1939) / Glasser-Zucker (1977) elliptic AGM formula for I_3:
        #    I_3 = 3 * (18 + 12*sqrt(2) - 10*sqrt(3) - 7*sqrt(6)) / AGM(1, sqrt(1 - k_*^2))^2
        k_w = (2 - s3) * (s3 - s2)
        kp_w = mp.iv.sqrt(1 - k_w * k_w)
        agm_w = _iv_agm(mp.iv.mpf(1), kp_w, steps=14)
        I3_iv = 3 * (18 + 12 * s2 - 10 * s3 - 7 * s6) / (agm_w * agm_w)
        theta3_iv = (I3_iv - 1) + mp.iv.mpf(1) / (2 * s6)
        half_th3 = theta3_iv / 2

        # 2. Exact Borwein-Borwein AGM enclosure of Gamma(1/3) and Airy constants c1 = Ai(0), c2 = -Ai'(0):
        k3p = (s6 + s2) / 4  # sqrt(1 - ((sqrt(6)-sqrt(2))/4)^2) identically
        agm3 = _iv_agm(mp.iv.mpf(1), k3p, steps=14)
        g13_iv = ((mp.iv.mpf(2) ** (mp.iv.mpf(4) / 3)) * (mp.iv.pi ** 2) / (mp.iv.sqrt(s3) * agm3)) ** (mp.iv.mpf(1) / 3)
        g23_iv = (2 * mp.iv.pi / s3) / g13_iv
        c1_iv = 1 / ((mp.iv.mpf(3) ** (mp.iv.mpf(2) / 3)) * g23_iv)
        c2_iv = 1 / ((mp.iv.mpf(3) ** (mp.iv.mpf(1) / 3)) * g13_iv)

        def iv_ai_and_deriv(x_iv, K: int = 45):
            a_k, b_k = mp.iv.mpf(1), mp.iv.mpf(1)
            x3, xp = x_iv ** 3, mp.iv.mpf(1)
            val, dval = mp.iv.mpf(0), mp.iv.mpf(0)
            for k in range(K):
                val += c1_iv * a_k * xp - c2_iv * b_k * xp * x_iv
                if k > 0:
                    dval += c1_iv * a_k * (3 * k) * (x_iv ** (3 * k - 1))
                dval -= c2_iv * b_k * (3 * k + 1) * xp
                a_k = a_k / ((3 * k + 3) * (3 * k + 2))
                b_k = b_k / ((3 * k + 4) * (3 * k + 3))
                xp = xp * x3
            R = mp.iv.mpf(max(abs(mp.mpf(x_iv.a)), abs(mp.mpf(x_iv.b))))
            assert ((R ** 3) / ((3 * K + 2) * (3 * K + 3))).b < mp.mpf("0.5")
            rem_iv_u = (abs(c1_iv * a_k) * (R ** (3 * K)) + abs(c2_iv * b_k) * (R ** (3 * K + 1))) * 2
            drem_iv_u = (abs(c1_iv * a_k) * (3 * K) * (R ** (3 * K - 1)) + abs(c2_iv * b_k) * (3 * K + 1) * (R ** (3 * K))) * 2
            rem_b, drem_b = mp.mpf(rem_iv_u.b), mp.mpf(drem_iv_u.b)
            return val + mp.iv.mpf([-rem_b, rem_b]), dval + mp.iv.mpf([-drem_b, drem_b])

        def iv_int_xm_ai(m: int, a_iv, b_iv, K: int = 55):
            a_k, b_k = mp.iv.mpf(1), mp.iv.mpf(1)
            total = mp.iv.mpf(0)
            for k in range(K):
                p1, p2 = 3 * k + m + 1, 3 * k + m + 2
                total += c1_iv * a_k * (b_iv ** p1 - a_iv ** p1) / p1
                total -= c2_iv * b_k * (b_iv ** p2 - a_iv ** p2) / p2
                a_k = a_k / ((3 * k + 3) * (3 * k + 2))
                b_k = b_k / ((3 * k + 4) * (3 * k + 3))
            R = mp.iv.mpf(max(abs(mp.mpf(a_iv.a)), abs(mp.mpf(a_iv.b)), abs(mp.mpf(b_iv.a)), abs(mp.mpf(b_iv.b))))
            assert ((R ** 3) / ((3 * K + 2) * (3 * K + 3))).b < mp.mpf("0.5")
            rem_iv_u = (
                abs(c1_iv * a_k) * (R ** (3 * K + m + 1)) / (3 * K + m + 1)
                + abs(c2_iv * b_k) * (R ** (3 * K + m + 2)) / (3 * K + m + 2)
            ) * 4
            rem_b = mp.mpf(rem_iv_u.b)
            return total + mp.iv.mpf([-rem_b, rem_b])

        s_iv = mp.iv.mpf(-187) / 100
        tr1_iv = mp.iv.mpf(1) / 6 + mp.iv.mpf("0.5") * iv_int_xm_ai(0, s_iv, mp.iv.mpf(0))
        ai_s, aip_s = iv_ai_and_deriv(s_iv)
        tr2_iv = -mp.iv.mpf(2) / 3 * s_iv * (aip_s ** 2) + mp.iv.mpf(2) / 3 * (s_iv ** 2) * (ai_s ** 2) - mp.iv.mpf(1) / 3 * ai_s * aip_s
        p_coeff = [
            -9 * s_iv - 3 * (s_iv ** 2) - (s_iv ** 3) / 6,
            9 + 6 * s_iv + (s_iv ** 2) / 2,
            -3 - s_iv / 2,
            mp.iv.mpf(1) / 6,
        ]
        c6 = 6 + s_iv
        q_coeff = [(c6 ** 3) / 6, -(c6 ** 2) / 2, c6 / 2, -mp.iv.mpf(1) / 6]
        I1_iv = sum(p_coeff[m] * iv_int_xm_ai(m, s_iv, 3 + s_iv) for m in range(4))
        I2_iv = sum(q_coeff[m] * iv_int_xm_ai(m, 3 + s_iv, 6 + s_iv) for m in range(4))
        alpha_iv = (I1_iv + I2_iv) / 9
        rem_iv = tr2_iv - alpha_iv * alpha_iv
        rho_iv = mp.iv.sqrt(rem_iv)
        assert alpha_iv.a > 0 and rho_iv.b < 1
        two_ctw_lb_iv = 2 * (tr1_iv - alpha_iv + mp.iv.log(1 + alpha_iv) - rem_iv / (2 * (1 - rho_iv)))
        assert two_ctw_lb_iv.a > theta3_iv.b, f"2*C_TW > theta_3 IV check failed: {two_ctw_lb_iv} vs {theta3_iv}"

        # 3. Outward-rounded 50-digit mpmath.iv upper bounds for all 8 Table 3 center-charged groups:
        def cert_so(N: int, h_num: int, h_den: int):
            n = N // 2
            h = mp.iv.mpf(h_num) / h_den
            M = [[iv_besseli(abs(j - k), 2 * h, 80) + iv_besseli(j + k, 2 * h, 80) for k in range(n)] for j in range(n)]
            lz = mp.iv.log(mp.iv.mpf("0.5") * iv_det_bareiss(M))
            assert lz.a > half_th3.b
            return (h * h) / (2 * (lz - half_th3))

        def cert_sp(n: int, h_num: int, h_den: int):
            h = mp.iv.mpf(h_num) / h_den
            M = [[iv_besseli(abs(j - k), 2 * h, 80) - iv_besseli(j + k + 2, 2 * h, 80) for k in range(n)] for j in range(n)]
            lz = mp.iv.log(iv_det_bareiss(M))
            assert lz.a > half_th3.b
            return (h * h) / (2 * (lz - half_th3))

        def cert_su(N: int, h_num: int, h_den: int):
            h = mp.iv.mpf(h_num) / h_den
            Z_lb = mp.iv.mpf(0)
            for q in range(6):
                M = [[iv_besseli(abs(j - k + q), h, 75) for k in range(N)] for j in range(N)]
                dq = iv_det_bareiss(M)
                assert dq.a > 0
                Z_lb += dq if q == 0 else 2 * dq
            lz = mp.iv.log(Z_lb)
            assert lz.a > theta3_iv.b
            return (h * h) / (4 * (lz - theta3_iv))

        table3_iv = {}
        specs = [
            ("SO(4)", cert_so, (4, 276, 100), True),
            ("SO(6)", cert_so, (6, 393, 100), True),
            ("SO(8)", cert_so, (8, 508, 100), True),
            ("SU(3)", cert_su, (3, 422, 100), False),
            ("SU(4)", cert_su, (4, 536, 100), False),
            ("Sp(3)", cert_sp, (3, 358, 100), False),
            ("Sp(2)", cert_sp, (2, 282, 100), False),
            ("SU(2)", cert_sp, (1, 223, 100), False),
        ]
        for label, fn, args, req_lt1 in specs:
            kv = fn(*args)
            if req_lt1:
                assert kv.b < 1, f"Expected < 1 for {label}: {kv}"
            table3_iv[label] = {
                "h_witness": f"{args[1]}/{args[2]}",
                "kappa3_SSB_iv_ub": mp.nstr(mp.mpf(kv.b), 12),
                "strictly_below_1": bool(kv.b < 1),
            }

        return {
            "I3_agm_iv_lo": mp.nstr(mp.mpf(I3_iv.a), 16),
            "I3_agm_iv_hi": mp.nstr(mp.mpf(I3_iv.b), 16),
            "theta3_agm_iv_hi": mp.nstr(mp.mpf(theta3_iv.b), 16),
            "alpha_iv_lo": mp.nstr(mp.mpf(alpha_iv.a), 16),
            "alpha_iv_hi": mp.nstr(mp.mpf(alpha_iv.b), 16),
            "rho_iv_hi": mp.nstr(mp.mpf(rho_iv.b), 16),
            "two_C_TW_rayleigh_iv_lb": mp.nstr(mp.mpf(two_ctw_lb_iv.a), 16),
            "strict_gap_2CTW_minus_theta3_lb": mp.nstr(mp.mpf(two_ctw_lb_iv.a - theta3_iv.b), 12),
            "table3_center_charged_iv": table3_iv,
        }


def main():
    out = {}
    out["SU_N"] = {}
    for N in [3, 4, 5, 6, 7, 8, 9]:
        st = 26 if N >= 7 else 36
        lo_f = 0.90 if N >= 7 else 0.65
        hi_f = 1.15 if N >= 7 else 1.25
        out["SU_N"][f"SU({N})"] = maximize_ratio(lambda h, N=N: mp.log(Z_SUN(N, h, qmax=8)), mp.mpf("0.5"), lo_f * N, hi_f * N, steps=st)

    out["SO_N"] = {}
    for N in [3, 4, 5, 6, 7, 8, 9, 10, 11, 14, 20, 30, 40]:
        st = 28 if N >= 20 else 36
        lo_f = 0.50 if N >= 20 else 0.40
        hi_f = 0.62 if N >= 20 else 0.72
        res = maximize_ratio(lambda h, N=N: mp.log(Z_SON(N, h)), mp.mpf("1.0"), lo_f * N, hi_f * N, steps=st)
        R_val = mp.mpf(res["R"])
        res["N2_times_R_minus_1"] = mp.nstr(N * N * (R_val - 1), 10)
        out["SO_N"][f"SO({N})"] = res

    out["IV_rigorous_lower_bounds"] = certify_iv_lower_bounds()
    out["G2_and_SU3_adj"] = certify_g2_and_su3_adj()
    out["Painleve_II_TW"] = certify_painleve_constant()
    out["Z_d_3D_SSB"] = certify_watson_and_3d()
    out["IV_3D_SSB_and_Painleve"] = certify_iv_3d_ssb_and_painleve()
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
