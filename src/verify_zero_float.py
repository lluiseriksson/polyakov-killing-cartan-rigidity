#!/usr/bin/env python3
"""
Exact zero-float algebraic verification suite (C01-C16) for:
  Complete Killing-Cartan Classification of Strict Character Sub-Gaussianity,
  Exact Mean-Field and Z^d Polyakov-Loop Deconfinement Phase Transitions,
  Multicritical Sp(n) Exponents, and the Painleve II SO(N) Scaling Law.

Strict zero-float discipline:
  - No float literals, no float() calls, no floating-point modules (AST = (0, 0, 0)).
  - All arithmetic uses exact Python int and fractions.Fraction.
"""

import ast
from collections import Counter
from fractions import Fraction
import json
import math
from pathlib import Path
import sys


FORBIDDEN_IMPORTS = {"numpy", "scipy", "mpmath", "decimal", "cmath", "statistics"}


def audit_zero_float(filepath: Path) -> tuple[int, int, int]:
    tree = ast.parse(filepath.read_text(encoding="utf-8"))
    float_literals = 0
    float_calls = 0
    bad_imports = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, float):
            float_literals += 1
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == "float":
                float_calls += 1
            elif isinstance(node.func, ast.Attribute) and node.func.attr in {
                "sqrt", "exp", "log", "sin", "cos", "tan", "pow", "fabs",
            }:
                float_calls += 1
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in FORBIDDEN_IMPORTS:
                    bad_imports += 1
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.module.split(".")[0] in FORBIDDEN_IMPORTS:
                bad_imports += 1
    return (float_literals, float_calls, bad_imports)


# ============================================================================
# Exact rational power series arithmetic
# ============================================================================
def bessel_series(m: int, scale: int, deg: int) -> list[Fraction]:
    """Exact Taylor series of I_{|m|}(scale * h) through degree deg."""
    m = abs(m)
    res = [Fraction(0)] * (deg + 1)
    r = 0
    while 2 * r + m <= deg:
        k = 2 * r + m
        res[k] = (Fraction(scale, 2) ** k) / (math.factorial(r) * math.factorial(r + m))
        r += 1
    return res


def poly_add(a: list[Fraction], b: list[Fraction], s: Fraction = Fraction(1)) -> list[Fraction]:
    return [x + s * y for x, y in zip(a, b)]


def poly_mul(a: list[Fraction], b: list[Fraction], deg: int) -> list[Fraction]:
    res = [Fraction(0)] * (deg + 1)
    for i, ai in enumerate(a):
        if ai == 0:
            continue
        for j, bj in enumerate(b):
            if i + j > deg:
                break
            if bj != 0:
                res[i + j] += ai * bj
    return res


def poly_det(mat: list[list[list[Fraction]]], deg: int) -> list[Fraction]:
    n = len(mat)
    if n == 0:
        out = [Fraction(0)] * (deg + 1)
        out[0] = Fraction(1)
        return out
    if n == 1:
        return list(mat[0][0])
    res = [Fraction(0)] * (deg + 1)
    for c in range(n):
        sub = [[mat[i][j] for j in range(n) if j != c] for i in range(1, n)]
        term = poly_mul(mat[0][c], poly_det(sub, deg), deg)
        res = poly_add(res, term, Fraction(1 if c % 2 == 0 else -1))
    return res


def poly_log(z: list[Fraction], deg: int) -> list[Fraction]:
    assert z[0] == Fraction(1)
    u = [Fraction(0)] + z[1:]
    res = [Fraction(0)] * (deg + 1)
    upow = [Fraction(0)] * (deg + 1)
    upow[0] = Fraction(1)
    for m in range(1, deg + 1):
        upow = poly_mul(upow, u, deg)
        res = poly_add(res, upow, Fraction(1 if m % 2 == 1 else -1, m))
    return res


def series_cumulants(z: list[Fraction], deg: int) -> list[Fraction]:
    lg = poly_log(z, deg)
    return [lg[k] * math.factorial(k) for k in range(deg + 1)]


# ============================================================================
# Exact RSK / Hook-Length combinatorics
# ============================================================================
def partitions(n: int, max_part: int | None = None) -> list[tuple[int, ...]]:
    if max_part is None:
        max_part = n
    if n == 0:
        return [()]
    out = []
    for first in range(min(n, max_part), 0, -1):
        for rest in partitions(n - first, first):
            out.append((first,) + rest)
    return out


def conjugate_partition(lam: tuple[int, ...]) -> tuple[int, ...]:
    if not lam:
        return ()
    return tuple(sum(1 for p in lam if p >= j) for j in range(1, lam[0] + 1))


def hook_length_f(lam: tuple[int, ...]) -> int:
    n = sum(lam)
    if n == 0:
        return 1
    conj = conjugate_partition(lam)
    denom = 1
    for i, row_len in enumerate(lam):
        for j in range(row_len):
            hook = (row_len - j) + (conj[j] - i) - 1
            denom *= hook
    num = math.factorial(n)
    assert num % denom == 0
    return num // denom


# ============================================================================
# Exact Cartan-matrix, Weyl-dimension, Freudenthal, and Brauer-Klimyk engine
# ============================================================================
CARTAN_DATA = {
    "G2": ([[2, -1], [-3, 2]], [1, 3]),
    "F4": ([[2, -1, 0, 0], [-1, 2, -2, 0], [0, -1, 2, -1], [0, 0, -1, 2]], [2, 2, 1, 1]),
    "E6": (
        [[2, 0, -1, 0, 0, 0],
         [0, 2, 0, -1, 0, 0],
         [-1, 0, 2, -1, 0, 0],
         [0, -1, -1, 2, -1, 0],
         [0, 0, 0, -1, 2, -1],
         [0, 0, 0, 0, -1, 2]],
        [1, 1, 1, 1, 1, 1],
    ),
    "E7": (
        [[2, 0, -1, 0, 0, 0, 0],
         [0, 2, 0, -1, 0, 0, 0],
         [-1, 0, 2, -1, 0, 0, 0],
         [0, -1, -1, 2, -1, 0, 0],
         [0, 0, 0, -1, 2, -1, 0],
         [0, 0, 0, 0, -1, 2, -1],
         [0, 0, 0, 0, 0, -1, 2]],
        [1, 1, 1, 1, 1, 1, 1],
    ),
    "E8": (
        [[2, 0, -1, 0, 0, 0, 0, 0],
         [0, 2, 0, -1, 0, 0, 0, 0],
         [-1, 0, 2, -1, 0, 0, 0, 0],
         [0, -1, -1, 2, -1, 0, 0, 0],
         [0, 0, 0, -1, 2, -1, 0, 0],
         [0, 0, 0, 0, -1, 2, -1, 0],
         [0, 0, 0, 0, 0, -1, 2, -1],
         [0, 0, 0, 0, 0, 0, -1, 2]],
        [1, 1, 1, 1, 1, 1, 1, 1],
    ),
    "B3": ([[2, -1, 0], [-1, 2, -2], [0, -1, 2]], [2, 2, 1]),
    "B4": ([[2, -1, 0, 0], [-1, 2, -1, 0], [0, -1, 2, -2], [0, 0, -1, 2]], [2, 2, 2, 1]),
    "D5": (
        [[2, -1, 0, 0, 0],
         [-1, 2, -1, 0, 0],
         [0, -1, 2, -1, -1],
         [0, 0, -1, 2, 0],
         [0, 0, -1, 0, 2]],
        [1, 1, 1, 1, 1],
    ),
}


def positive_roots(A: list[list[int]]) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
    r = len(A)
    roots = set()
    queue = []
    for i in range(r):
        e = tuple(1 if k == i else 0 for k in range(r))
        roots.add(e)
        queue.append(e)
    idx = 0
    while idx < len(queue):
        rt = queue[idx]
        idx += 1
        for j in range(r):
            val = sum(rt[k] * A[k][j] for k in range(r))
            p = 0
            cur = list(rt)
            while True:
                cur[j] -= 1
                if all(x == 0 for x in cur) or tuple(cur) in roots:
                    p += 1
                else:
                    break
            q = p - val
            cur = list(rt)
            for _ in range(q):
                cur[j] += 1
                t = tuple(cur)
                if t not in roots:
                    roots.add(t)
                    queue.append(t)
    out = []
    for rt in sorted(roots, key=lambda x: (sum(x), x)):
        w = tuple(sum(rt[k] * A[k][j] for k in range(r)) for j in range(r))
        out.append((rt, w))
    return out


def weyl_dim(A: list[list[int]], d: list[int], hw: tuple[int, ...], proots=None) -> int:
    r = len(A)
    if proots is None:
        proots = positive_roots(A)
    num = 1
    den = 1
    for rt, _ in proots:
        num *= sum(rt[k] * d[k] * (hw[k] + 1) for k in range(r))
        den *= sum(rt[k] * d[k] for k in range(r))
    assert num % den == 0
    return num // den


def freudenthal_weights(A: list[list[int]], d: list[int], hw: tuple[int, ...]) -> dict[tuple[int, ...], int]:
    r = len(A)
    for i in range(r):
        for j in range(r):
            assert d[j] * A[i][j] == d[i] * A[j][i]
    proots = positive_roots(A)
    M = [[Fraction(A[i][j]) for j in range(r)] + [Fraction(1 if i == j else 0) for j in range(r)] for i in range(r)]
    for col in range(r):
        piv = next(row for row in range(col, r) if M[row][col] != 0)
        M[col], M[piv] = M[piv], M[col]
        div = M[col][col]
        M[col] = [x / div for x in M[col]]
        for row in range(r):
            if row != col and M[row][col] != 0:
                fac = M[row][col]
                M[row] = [M[row][k] - fac * M[col][k] for k in range(2 * r)]
    Ainv = [row[r:] for row in M]
    G = [[Ainv[i][j] * d[j] for j in range(r)] for i in range(r)]
    for i in range(r):
        for j in range(r):
            assert G[i][j] == G[j][i]

    def ip(w1, w2) -> Fraction:
        return sum(w1[i] * G[i][j] * w2[j] for i in range(r) for j in range(r))

    weights = {hw}
    q = [hw]
    idx = 0
    while idx < len(q):
        w = q[idx]
        idx += 1
        for i in range(r):
            wi = w[i]
            if wi > 0:
                for step in range(1, wi + 1):
                    nw = tuple(w[j] - step * A[i][j] for j in range(r))
                    if nw not in weights:
                        weights.add(nw)
                        q.append(nw)

    def height_drop(w):
        diff = [hw[j] - w[j] for j in range(r)]
        return sum(sum(diff[j] * Ainv[j][k] for j in range(r)) for k in range(r))

    ordered = sorted(weights, key=height_drop)
    hw_rho_norm = ip([hw[i] + 1 for i in range(r)], [hw[i] + 1 for i in range(r)])
    mult = {hw: 1}
    for w in ordered[1:]:
        denom = hw_rho_norm - ip([w[i] + 1 for i in range(r)], [w[i] + 1 for i in range(r)])
        if denom == 0:
            mult[w] = 0
            continue
        num = Fraction(0)
        for rt, aw in proots:
            k = 1
            while True:
                wp = tuple(w[j] + k * aw[j] for j in range(r))
                m_wp = mult.get(wp, 0)
                if m_wp == 0:
                    if wp not in weights:
                        break
                else:
                    mu_alpha = sum(rt[j] * d[j] * wp[j] for j in range(r))
                    num += 2 * m_wp * mu_alpha
                k += 1
        val = num / denom
        assert val.denominator == 1 and val.numerator >= 0
        if val.numerator > 0:
            mult[w] = val.numerator
    return {w: m for w, m in mult.items() if m > 0}


def brauer_klimyk(A: list[list[int]], W1: dict[tuple[int, ...], int], hw2: tuple[int, ...]) -> dict[tuple[int, ...], int]:
    r = len(A)

    def reflect_to_dominant(v):
        cur = list(v)
        sign = 1
        while True:
            neg = -1
            for i in range(r):
                if cur[i] == 0:
                    return 0, None
                if cur[i] < 0:
                    neg = i
                    break
            if neg == -1:
                return sign, tuple(cur)
            ci = cur[neg]
            for j in range(r):
                cur[j] -= ci * A[neg][j]
            sign = -sign

    res = Counter()
    for w, m in W1.items():
        shifted = tuple(w[i] + hw2[i] + 1 for i in range(r))
        sgn, dom = reflect_to_dominant(shifted)
        if sgn != 0:
            irrep = tuple(dom[i] - 1 for i in range(r))
            res[irrep] += sgn * m
    return {k: v for k, v in res.items() if v != 0}


def exp_rational_upper(x: Fraction, terms: int = 16) -> Fraction:
    """Certified rational upper bound on exp(x) for 0 <= x <= 1."""
    assert Fraction(0) <= x <= Fraction(1)
    s = Fraction(0)
    for k in range(terms):
        s += (x ** k) / math.factorial(k)
    rem = 2 * (x ** terms) / math.factorial(terms)
    return s + rem


def run_all_certificates() -> dict:
    certs = {}

    # C01: Exact Sp(n) Bessel determinant cumulants (n=1..4)
    c01 = {}
    for n in [1, 2, 3, 4]:
        deg = 2 * n + 4
        M = [[poly_add(bessel_series(abs(j - k), 2, deg), bessel_series(j + k + 2, 2, deg), Fraction(-1))
              for k in range(n)] for j in range(n)]
        Z = poly_det(M, deg)
        kap = series_cumulants(Z, deg)
        assert kap[2] == Fraction(1)
        for k in range(3, 2 * n + 2):
            assert kap[k] == Fraction(0)
        assert kap[2 * n + 2] == Fraction(-1)
        assert kap[2 * n + 3] == Fraction(0)
        assert kap[2 * n + 4] == Fraction(2 * n + 3)
        c01[f"Sp({n})"] = {"kappa_2": "1", f"kappa_{2*n+2}": "-1", f"kappa_{2*n+4}": str(2 * n + 3)}
    certs["C01_Sp_cumulants"] = {"status": "PASS", "data": c01}

    # C02: Exact U(N) Bessel determinant cumulants (N=1..4)
    c02 = {}
    for N in [1, 2, 3, 4]:
        deg = 2 * N + 2
        M = [[bessel_series(abs(j - k), 1, deg) for k in range(N)] for j in range(N)]
        Z = poly_det(M, deg)
        kap = series_cumulants(Z, deg)
        assert kap[2] == Fraction(1, 2)
        for k in range(3, 2 * N + 2):
            assert kap[k] == Fraction(0)
        expected = -Fraction(math.comb(2 * N + 2, N + 1), 2 ** (2 * N + 2))
        assert kap[2 * N + 2] == expected
        c02[f"U({N})"] = {"kappa_2": "1/2", f"kappa_{2*N+2}": str(expected)}
    certs["C02_U_cumulants"] = {"status": "PASS", "data": c02}

    # C03: Exact O(N) cumulants and Catalan numbers (N=1..5)
    c03 = {}
    for N in [1, 2, 3, 4, 5]:
        deg = 2 * N + 2
        if N % 2 == 0:
            n = N // 2
            Mp = [[poly_add(bessel_series(abs(j - k), 2, deg), bessel_series(j + k, 2, deg), Fraction(1))
                   for k in range(n)] for j in range(n)]
            Zso = [x * Fraction(1, 2) for x in poly_det(Mp, deg)]
            Mm = [[poly_add(bessel_series(abs(j - k), 2, deg), bessel_series(j + k + 2, 2, deg), Fraction(-1))
                   for k in range(n - 1)] for j in range(n - 1)]
            Zmin = poly_det(Mm, deg)
            Z = [(a + b) * Fraction(1, 2) for a, b in zip(Zso, Zmin)]
        else:
            n = (N - 1) // 2
            exp_p = [Fraction(1, math.factorial(k)) for k in range(deg + 1)]
            Mp = [[poly_add(bessel_series(abs(j - k), 2, deg), bessel_series(j + k + 1, 2, deg), Fraction(-1))
                   for k in range(n)] for j in range(n)]
            Zp = poly_mul(exp_p, poly_det(Mp, deg), deg)
            Zm = [Zp[k] * ((-1) ** k) for k in range(deg + 1)]
            Z = [(a + b) * Fraction(1, 2) for a, b in zip(Zp, Zm)]
        kap = series_cumulants(Z, deg)
        assert kap[2] == Fraction(1)
        for k in range(3, 2 * N + 2):
            assert kap[k] == Fraction(0)
        cat = Fraction(math.comb(2 * (N + 1), N + 1), N + 2)
        assert kap[2 * N + 2] == -cat
        c03[f"O({N})"] = {"kappa_2": "1", f"kappa_{2*N+2}": str(-cat)}
    certs["C03_O_Catalan_cumulants"] = {"status": "PASS", "data": c03}

    # C04: Exact SO(N) (N=3..6) and SU(N) (N=3..5) Tier III determinant-anomaly cumulants
    c04 = {}
    for N in [3, 4, 5, 6]:
        deg = N + 2
        if N % 2 == 0:
            n = N // 2
            Mp = [[poly_add(bessel_series(abs(j - k), 2, deg), bessel_series(j + k, 2, deg), Fraction(1))
                   for k in range(n)] for j in range(n)]
            Z = [x * Fraction(1, 2) for x in poly_det(Mp, deg)]
        else:
            n = (N - 1) // 2
            exp_p = [Fraction(1, math.factorial(k)) for k in range(deg + 1)]
            Mp = [[poly_add(bessel_series(abs(j - k), 2, deg), bessel_series(j + k + 1, 2, deg), Fraction(-1))
                   for k in range(n)] for j in range(n)]
            Z = poly_mul(exp_p, poly_det(Mp, deg), deg)
        kap = series_cumulants(Z, deg)
        assert kap[2] == Fraction(1)
        for k in range(3, N):
            assert kap[k] == Fraction(0)
        assert kap[N] == Fraction(1)
        assert kap[N + 1] == Fraction(0)
        assert kap[N + 2] == Fraction(-(N + 1))
        c04[f"SO({N})"] = {"kappa_N": "1", "kappa_N_plus_2": str(-(N + 1))}

    for N in [3, 4, 5]:
        deg = N + 2
        Z = [Fraction(0)] * (deg + 1)
        for q in [-2, -1, 0, 1, 2]:
            M = [[bessel_series(abs(j - k + q), 1, deg) for k in range(N)] for j in range(N)]
            Z = poly_add(Z, poly_det(M, deg), Fraction(1))
        kap = series_cumulants(Z, deg)
        assert kap[2] == Fraction(1, 2)
        for k in range(3, N):
            assert kap[k] == Fraction(0)
        assert kap[N] == Fraction(1, 2 ** (N - 1))
        assert kap[N + 1] == Fraction(0)
        assert kap[N + 2] == Fraction(-(N + 2), 2 ** (N + 1))
        c04[f"SU({N})"] = {"kappa_N": str(kap[N]), "kappa_N_plus_2": str(kap[N + 2])}
    certs["C04_SO_SU_det_anomaly_cumulants"] = {"status": "PASS", "data": c04}

    # C05: Exact RSK Hook-Length partition positivity identity vs Bessel determinants (deg 10)
    c05 = {}
    deg = 10
    all_parts = {m: partitions(m) for m in range(deg + 1)}
    f_cache = {lam: hook_length_f(lam) for m in range(deg + 1) for lam in all_parts[m]}

    for N in [1, 2, 3]:
        M = [[bessel_series(abs(j - k), 1, deg) for k in range(N)] for j in range(N)]
        Z = poly_det(M, deg)
        for k in range(deg // 2 + 1):
            rsk = sum(Fraction(f_cache[lam] ** 2, math.factorial(k) ** 2) for lam in all_parts[k] if len(lam) <= N)
            rsk = rsk / (4 ** k)
            assert Z[2 * k] == rsk
            gauss = Fraction(1, (4 ** k) * math.factorial(k))
            if k <= N:
                assert gauss - Z[2 * k] == 0
            else:
                assert gauss - Z[2 * k] > 0
        c05[f"U({N})_RSK_deg10"] = "EXACT_MATCH"

    for n in [1, 2, 3]:
        M = [[poly_add(bessel_series(abs(j - k), 2, deg), bessel_series(j + k + 2, 2, deg), Fraction(-1))
              for k in range(n)] for j in range(n)]
        Z = poly_det(M, deg)
        for k in range(deg // 2 + 1):
            m = 2 * k
            rsk = Fraction(
                sum(
                    f_cache[lam]
                    for lam in all_parts[m]
                    if len(lam) <= 2 * n and all(c % 2 == 0 for c in conjugate_partition(lam))
                ),
                math.factorial(m),
            )
            assert Z[m] == rsk
            gauss = Fraction(1, (2 ** k) * math.factorial(k))
            if k <= n:
                assert gauss - Z[m] == 0
            else:
                assert gauss - Z[m] > 0
        c05[f"Sp({n})_RSK_deg10"] = "EXACT_MATCH"

    for N in [1, 2, 3, 4]:
        if N % 2 == 0:
            n = N // 2
            Mp = [[poly_add(bessel_series(abs(j - k), 2, deg), bessel_series(j + k, 2, deg), Fraction(1))
                   for k in range(n)] for j in range(n)]
            Zso = [x * Fraction(1, 2) for x in poly_det(Mp, deg)]
            Mm = [[poly_add(bessel_series(abs(j - k), 2, deg), bessel_series(j + k + 2, 2, deg), Fraction(-1))
                   for k in range(n - 1)] for j in range(n - 1)]
            Zmin = poly_det(Mm, deg)
            Z = [(a + b) * Fraction(1, 2) for a, b in zip(Zso, Zmin)]
        else:
            n = (N - 1) // 2
            exp_p = [Fraction(1, math.factorial(k)) for k in range(deg + 1)]
            Mp = [[poly_add(bessel_series(abs(j - k), 2, deg), bessel_series(j + k + 1, 2, deg), Fraction(-1))
                   for k in range(n)] for j in range(n)]
            Zp = poly_mul(exp_p, poly_det(Mp, deg), deg)
            Zm = [Zp[k] * ((-1) ** k) for k in range(deg + 1)]
            Z = [(a + b) * Fraction(1, 2) for a, b in zip(Zp, Zm)]
        for k in range(deg // 2 + 1):
            m = 2 * k
            rsk = Fraction(
                sum(
                    f_cache[lam]
                    for lam in all_parts[m]
                    if len(lam) <= N and all(row % 2 == 0 for row in lam)
                ),
                math.factorial(m),
            )
            assert Z[m] == rsk
            gauss = Fraction(1, (2 ** k) * math.factorial(k))
            if k <= N:
                assert gauss - Z[m] == 0
            else:
                assert gauss - Z[m] > 0
        c05[f"O({N})_RSK_deg10"] = "EXACT_MATCH"
    certs["C05_RSK_partition_positivity"] = {"status": "PASS", "data": c05}

    # C06-C10: Exact Cartan-matrix + Freudenthal + Brauer-Klimyk for ALL 5 Exceptional Groups + Spin(7,9,10)
    exc_specs = [
        ("C06_G2", "G2", (1, 0), 7, True, [1, 7, 14, 27], Fraction(1), Fraction(1)),
        ("C06b_G2_adj", "G2", (0, 1), 14, True, [1, 14, 27, 77, 77], Fraction(1), Fraction(2)),
        ("C07_F4", "F4", (0, 0, 0, 1), 26, True, [1, 26, 52, 273, 324], Fraction(1), Fraction(2)),
        ("C08_E6", "E6", (1, 0, 0, 0, 0, 0), 27, False, [1, 78, 650], Fraction(1, 4), Fraction(3, 8)),
        ("C09_E7", "E7", (0, 0, 0, 0, 0, 0, 1), 56, True, [1, 133, 1463, 1539], Fraction(0), Fraction(1)),
        ("C10_E8", "E8", (0, 0, 0, 0, 0, 0, 0, 1), 248, True, [1, 248, 3875, 27000, 30380], Fraction(1), Fraction(2)),
        ("C10b_Spin7_8", "B3", (0, 0, 1), 8, True, [1, 7, 21, 35], Fraction(0), Fraction(1)),
        ("C10c_Spin9_16", "B4", (0, 0, 0, 1), 16, True, [1, 9, 36, 84, 126], Fraction(0), Fraction(2)),
        ("C10d_Spin10_16", "D5", (0, 0, 0, 1, 0), 16, False, [1, 45, 210], Fraction(0), Fraction(5, 8)),
    ]
    for cid, gname, hw, exp_dim, exp_sd, exp_dims, exp_k3, exp_k4 in exc_specs:
        A, d = CARTAN_DATA[gname]
        proots = positive_roots(A)
        wdim = weyl_dim(A, d, hw, proots)
        W = freudenthal_weights(A, d, hw)
        assert wdim == exp_dim == sum(W.values())
        is_sd = all(tuple(-x for x in w) in W for w in W)
        assert is_sd == exp_sd
        r = len(A)
        zero = (0,) * r
        dec_vv = brauer_klimyk(A, W, hw)
        if is_sd:
            assert dec_vv.get(zero, 0) == 1
            m3 = dec_vv.get(hw, 0)
            m4 = sum(v * v for v in dec_vv.values())
            dims = sorted([weyl_dim(A, d, ir, proots) for ir, mult_ir in dec_vv.items() for _ in range(mult_ir)])
            assert dims == exp_dims
            k3 = Fraction(m3)
            k4 = Fraction(m4 - 3)
        else:
            neg_W = {tuple(-x for x in w): m for w, m in W.items()}
            hw_dual = None
            dec_vvbar = None
            for w in neg_W:
                if all(x >= 0 for x in w):
                    dc = brauer_klimyk(A, W, w)
                    if dc.get(zero, 0) == 1:
                        hw_dual = w
                        dec_vvbar = dc
                        break
            assert hw_dual is not None and dec_vvbar is not None
            dims = sorted([weyl_dim(A, d, ir, proots) for ir, mult_ir in dec_vvbar.items() for _ in range(mult_ir)])
            assert dims == exp_dims
            c3 = dec_vv.get(hw_dual, 0)
            c21 = dec_vv.get(hw, 0)
            norm_vvbar = sum(v * v for v in dec_vvbar.values())
            dec_vbar_vbar = brauer_klimyk(A, neg_W, hw_dual)
            c4 = sum(dec_vv[ir] * dec_vbar_vbar.get(ir, 0) for ir in dec_vv)
            c31 = sum(dec_vv[ir] * dec_vvbar.get(ir, 0) for ir in dec_vv)
            k3 = Fraction(c3, 4) + Fraction(3 * c21, 4)
            k4 = Fraction(3 * (norm_vvbar - 2), 8) + Fraction(c31, 2) + Fraction(c4, 8)
        assert k3 == exp_k3 and k4 == exp_k4
        certs[cid] = {
            "status": "PASS",
            "group": gname,
            "dim": exp_dim,
            "self_dual": is_sd,
            "tensor_decomp_dims": dims,
            "kappa_3": str(k3),
            "kappa_4": str(k4),
        }

    # C11: Uniform Rational Spectral-Isolation Gap Certificates (Tier I & Tier II)
    e_half_up = exp_rational_upper(Fraction(1, 2), terms=16)
    e_quarter_up = exp_rational_upper(Fraction(1, 4), terms=16)
    assert Fraction(5, 3) > e_half_up
    assert Fraction(5, 3) > exp_rational_upper(Fraction(1021, 2000), terms=18)
    assert Fraction(83, 64) > e_quarter_up
    assert Fraction(83, 64) > exp_rational_upper(Fraction(1039, 4000), terms=18)
    assert Fraction(43, 24) > e_half_up
    assert Fraction(43, 24) > exp_rational_upper(Fraction(1166, 2000), terms=18)
    # Tier I complex (m2=1/2, m3>=1/4, m4>=3/4): Z(1) >= 1 + 1/4 + 1/24 + 3/(4*24) = 127/96 > exp(1119/4000)
    assert Fraction(127, 96) > Fraction(83, 64)
    assert Fraction(127, 96) > exp_rational_upper(Fraction(1119, 4000), terms=18)
    A_g2, d_g2 = CARTAN_DATA["G2"]
    W_g2 = freudenthal_weights(A_g2, d_g2, (1, 0))
    dec2 = brauer_klimyk(A_g2, W_g2, (1, 0))
    dec3 = Counter()
    for ir, mult_ir in dec2.items():
        sub = brauer_klimyk(A_g2, W_g2, ir)
        for ir2, m2 in sub.items():
            dec3[ir2] += mult_ir * m2
    m5_g2 = sum(dec2[ir] * dec3[ir] for ir in dec2)
    m6_g2 = sum(v * v for v in dec3.values())
    assert m5_g2 == 10 and m6_g2 == 35
    g2_z1_lb = Fraction(1) + Fraction(1, 2) + Fraction(1, 6) + Fraction(4, 24) + Fraction(10, 120) + Fraction(35, 720)
    assert g2_z1_lb == Fraction(1415, 720)
    assert g2_z1_lb > exp_rational_upper(Fraction(1351, 2000), terms=18)
    certs["C11_uniform_rational_gaps"] = {
        "status": "PASS",
        "tier2_real_lb": "5/3 > exp(1021/2000) => R >= 1021/1000",
        "tier2_complex_lb": "83/64 > exp(1039/4000) => R >= 1039/1000",
        "tier1_real_lb": "43/24 > exp(1166/2000) => R >= 1166/1000",
        "tier1_complex_lb": "127/96 > exp(1119/4000) => R >= 1119/1000",
        "G2_7_exact_M5_M6": [m5_g2, m6_g2],
        "G2_7_z1_lb": "1415/720 > exp(1351/2000) => R >= 1351/1000",
    }

    # C12: Exact Lie-algebra dimension exhaustion table
    c12 = []
    checks = [
        ("G2(7)", 14, 7, "R"),
        ("F4(26)", 52, 26, "R"),
        ("E6(27)", 78, 27, "C"),
        ("E7(56)", 133, 56, "H"),
        ("E8(248)", 248, 248, "R"),
        ("Spin(7)(8)", 21, 8, "R"),
        ("Spin(9)(16)", 36, 16, "R"),
        ("Spin(10)(16)", 45, 16, "C"),
        ("SU(2)(j=3/2)", 3, 4, "H"),
        ("SU(2)(j=2)", 3, 5, "R"),
        ("SU(3)(6)", 8, 6, "C"),
        ("SU(3)(8)", 8, 8, "R"),
        ("Sp(2)(10)", 10, 10, "R"),
        ("Sp(3)(14)", 21, 14, "R"),
        ("Sp(3)(21)", 21, 21, "R"),
    ]
    for label, dg, dv, kind in checks:
        if kind == "C":
            ambient = dv * dv - 1
        elif kind == "R":
            ambient = dv * (dv - 1) // 2
        else:
            ambient = dv * (dv + 1) // 2
        assert dg < ambient
        c12.append({"pair": label, "dim_g": dg, "ambient_dim": ambient, "codim": ambient - dg})
    certs["C12_Lie_dimension_exhaustion"] = {"status": "PASS", "data": c12}

    # C13: Non-circular SO(2n) parity identity Z_SO(2n) = 2 Z_O(2n) - Z_Sp(n-1)
    # Compare Bessel-determinant Z_SO and Z_Sp against INDEPENDENT RSK even-row Hook-Length Z_O!
    c13 = {}
    for n in [2, 3, 4]:
        d_ord = 2 * n + 2
        Mp = [[poly_add(bessel_series(abs(j - k), 2, d_ord), bessel_series(j + k, 2, d_ord), Fraction(1))
               for k in range(n)] for j in range(n)]
        Zso = [x * Fraction(1, 2) for x in poly_det(Mp, d_ord)]
        Mm = [[poly_add(bessel_series(abs(j - k), 2, d_ord), bessel_series(j + k + 2, 2, d_ord), Fraction(-1))
               for k in range(n - 1)] for j in range(n - 1)]
        Zsp = poly_det(Mm, d_ord)
        # Independent RSK even-row Hook-Length series for O(2n) (up to deg <= 10)
        Zo_rsk = [
            Fraction(
                sum(
                    f_cache[lam]
                    for lam in all_parts[m]
                    if len(lam) <= 2 * n and all(row % 2 == 0 for row in lam)
                ),
                math.factorial(m),
            )
            if m % 2 == 0 else Fraction(0)
            for m in range(d_ord + 1)
        ]
        assert all(2 * o - s == so for o, s, so in zip(Zo_rsk, Zsp, Zso))
        gauss_2n = Fraction(1, (2 ** n) * math.factorial(n))
        assert Zo_rsk[2 * n] == gauss_2n
        assert Zsp[2 * n] == gauss_2n - Fraction(1, math.factorial(2 * n))
        assert Zso[2 * n] == gauss_2n + Fraction(1, math.factorial(2 * n))
        c13[f"SO({2*n})_vs_RSK_O({2*n})_Sp({n-1})"] = "EXACT_NONCIRCULAR_PARITY_VERIFIED"
    certs["C13_SO_O_Sp_parity_identity"] = {"status": "PASS", "data": c13}

    # C14: Exact 1D transfer-operator L=1 and L=2 trace series for SU(N) vs U(N) and SO(2n+1) vs O(2n+1)
    c14 = {}
    # For complex V: Tr(T_k^2) = sum_{a,b>=0} k^{a+b}/(a!b!) |E[chi^a conj(chi)^b]|^2.
    # For U(N): E[chi^a conj(chi)^b] = delta_{ab} * sum_{l(lam)<=N, |lam|=a} (f^lam)^2.
    # For SU(N): additionally (a,b)=(N,0) and (0,N) have E=1, while for 0 < a+b < N all a!=b vanish.
    for N in [3, 4, 5]:
        m_crit = N + 1
        rsk_sum = sum(f_cache[lam] ** 2 for lam in all_parts[m_crit] if len(lam) <= N)
        assert rsk_sum == math.factorial(m_crit) - 1
        # Compute exact L=2 trace difference through degree N directly from Toeplitz-Bessel determinants Z_q(h):
        # Z_q(h) = det(I_{j-k+q}(h)) = sum_{k>=0} (h/2)^{2k+qN} / (k!(k+qN)!) * E_{SU(N)}[chi^{k+qN} conj(chi)^k]
        Z0_tb = poly_det([[bessel_series(abs(j - k), 1, N) for k in range(N)] for j in range(N)], N)
        Z1_tb = poly_det([[bessel_series(abs(j - k + 1), 1, N) for k in range(N)] for j in range(N)], N)
        tr2_u = [Fraction(0)] * (N + 1)
        tr2_su = [Fraction(0)] * (N + 1)
        for a in range(N + 1):
            for b in range(N + 1 - a):
                deg_ab = a + b
                if a == b:
                    val = Z0_tb[2 * a] * (2 ** (2 * a)) * (math.factorial(a) ** 2)
                    term = Fraction(val * val, math.factorial(a) * math.factorial(b))
                    tr2_u[deg_ab] += term
                    tr2_su[deg_ab] += term
                elif abs(a - b) == N:
                    k_min = min(a, b)
                    val = Z1_tb[deg_ab] * (2 ** deg_ab) * math.factorial(k_min) * math.factorial(k_min + N)
                    tr2_su[deg_ab] += Fraction(val * val, math.factorial(a) * math.factorial(b))
        diff_su = [su - u for su, u in zip(tr2_su, tr2_u)]
        assert all(diff_su[k] == 0 for k in range(N))
        assert diff_su[N] == Fraction(2, math.factorial(N))
        c14[f"SU({N})_vs_U({N})"] = {
            f"L1_trace_m{m_crit}_coeff": f"{rsk_sum}/{math.factorial(m_crit)}",
            f"L2_baryon_excess_k{N}": str(diff_su[N]),
        }

    # For real V = SO(2n+1) vs O(2n+1):
    # Tr(T_k^2) = int int exp(2*k*chi(g)*chi(h)) dg dh = sum_{m>=0} ((2*k)^m / m!) * (E[chi^m])^2!
    for n in [1, 2]:
        N = 2 * n + 1
        d_ord = N + 2
        exp_p = [Fraction(1, math.factorial(k)) for k in range(d_ord + 1)]
        Mp = [[poly_add(bessel_series(abs(j - k), 2, d_ord), bessel_series(j + k + 1, 2, d_ord), Fraction(-1))
               for k in range(n)] for j in range(n)]
        Zso = poly_mul(exp_p, poly_det(Mp, d_ord), d_ord)
        Zo = [(Zso[k] + Zso[k] * ((-1) ** k)) * Fraction(1, 2) for k in range(d_ord + 1)]
        # Moments M_m = m! * Z[m]
        tr2_so = [Fraction(2 ** m, math.factorial(m)) * ((Zso[m] * math.factorial(m)) ** 2) for m in range(d_ord + 1)]
        tr2_o = [Fraction(2 ** m, math.factorial(m)) * ((Zo[m] * math.factorial(m)) ** 2) for m in range(d_ord + 1)]
        diff_so = [a - b for a, b in zip(tr2_so, tr2_o)]
        assert all(diff_so[k] == 0 for k in range(N))
        expected_excess = Fraction(2 ** N, math.factorial(N))
        assert diff_so[N] == expected_excess
        c14[f"SO({N})_vs_O({N})"] = {
            f"L2_det_excess_k{N}": str(diff_so[N]),
        }
    certs["C14_1D_transfer_trace_and_baryon_split"] = {"status": "PASS", "data": c14}

    # C15: Exact multicritical exponent tower arithmetic for Sp(n), U(N), O(N)
    c15 = {}
    for r in range(1, 9):
        beta = Fraction(1, 2 * r)
        delta = Fraction(2 * r + 1)
        gamma = Fraction(1)
        alpha_plus = Fraction(r - 1, r)
        assert alpha_plus + 2 * beta + gamma == Fraction(2)
        assert gamma == beta * (delta - 1)
        c15[f"r={r}"] = {
            "beta": str(beta),
            "delta": str(delta),
            "gamma": str(gamma),
            "alpha_plus": str(alpha_plus),
            "dyn_slowing_exp": str(Fraction(r, r + 1)),
        }
    certs["C15_multicritical_exponent_tower"] = {"status": "PASS", "data": c15}

    # C16: Exact odd-N general-involution identity for SO(2n+1)(-h) through degree 10 (N = 1, 3, 5, 7)
    # e^{-h^2/2} * Z_{SO(2n+1)}(-h) == e^{-h - h^2/2} * sum_{ell(lam) <= 2n} (h^|lam| / |lam|!) * f^lam
    c16 = {}
    exp_neg_h = [Fraction((-1) ** k, math.factorial(k)) for k in range(deg + 1)]
    exp_neg_h2 = [
        Fraction((-1) ** (k // 2), (2 ** (k // 2)) * math.factorial(k // 2)) if k % 2 == 0 else Fraction(0)
        for k in range(deg + 1)
    ]
    exp_factor = poly_mul(exp_neg_h, exp_neg_h2, deg)
    for n in [0, 1, 2, 3]:
        N = 2 * n + 1
        M_neg = [
            [
                poly_add(
                    [c * ((-1) ** abs(j - k)) for c in bessel_series(abs(j - k), 2, deg)],
                    [c * ((-1) ** (j + k + 1)) for c in bessel_series(j + k + 1, 2, deg)],
                    Fraction(-1),
                )
                for k in range(n)
            ]
            for j in range(n)
        ]
        Z_so_neg = poly_mul(exp_neg_h, poly_det(M_neg, deg), deg)
        lhs = poly_mul(exp_neg_h2, Z_so_neg, deg)
        inv_sum = [
            Fraction(sum(f_cache[lam] for lam in all_parts[m] if len(lam) <= 2 * n), math.factorial(m))
            for m in range(deg + 1)
        ]
        rhs = poly_mul(exp_factor, inv_sum, deg)
        assert lhs == rhs
        c16[f"SO({N})_neg_general_involution_deg10"] = "EXACT_MATCH"
    certs["C16_odd_SO_general_involution"] = {"status": "PASS", "data": c16}

    return certs


def main() -> int:
    self_path = Path(__file__).resolve()
    ast_counts = audit_zero_float(self_path)
    assert ast_counts == (0, 0, 0), f"ZERO-FLOAT AST VIOLATION: {ast_counts}"
    certs = run_all_certificates()
    summary = {
        "ast_audit": list(ast_counts),
        "total_certificates": len(certs),
        "all_pass": all(v["status"] == "PASS" for v in certs.values()),
        "certificates": certs,
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if summary["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
