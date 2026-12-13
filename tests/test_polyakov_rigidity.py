"""Pytest verification suite (-W error clean) for Polyakov-Killing-Cartan Rigidity."""

from fractions import Fraction
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import verify_zero_float as vzf  # noqa: E402


def test_zero_float_ast_audit():
    ast_counts = vzf.audit_zero_float(ROOT / "src" / "verify_zero_float.py")
    assert ast_counts == (0, 0, 0)


def test_all_20_exact_certificates_pass():
    certs = vzf.run_all_certificates()
    assert len(certs) == 20
    for name, payload in certs.items():
        assert payload["status"] == "PASS", f"Certificate {name} failed"


def test_tier1_complex_and_odd_so_L2_excess():
    assert Fraction(127, 96) > vzf.exp_rational_upper(Fraction(1119, 4000), terms=18)
    certs = vzf.run_all_certificates()
    assert certs["C14_1D_transfer_trace_and_baryon_split"]["data"]["SO(3)_vs_O(3)"]["L2_det_excess_k3"] == "4/3"
    assert certs["C14_1D_transfer_trace_and_baryon_split"]["data"]["SO(5)_vs_O(5)"]["L2_det_excess_k5"] == "4/15"
    assert certs["C16_odd_SO_general_involution"]["status"] == "PASS"


def test_sp_n_cumulants_exact():
    for n in [1, 2, 3]:
        deg = 2 * n + 4
        M = [
            [
                vzf.poly_add(
                    vzf.bessel_series(abs(j - k), 2, deg),
                    vzf.bessel_series(j + k + 2, 2, deg),
                    Fraction(-1),
                )
                for k in range(n)
            ]
            for j in range(n)
        ]
        kap = vzf.series_cumulants(vzf.poly_det(M, deg), deg)
        assert kap[2] == Fraction(1)
        assert all(kap[k] == Fraction(0) for k in range(3, 2 * n + 2))
        assert kap[2 * n + 2] == Fraction(-1)
        assert kap[2 * n + 4] == Fraction(2 * n + 3)


def test_u_n_and_o_n_leading_cumulants():
    for N in [1, 2, 3]:
        deg = 2 * N + 2
        M = [[vzf.bessel_series(abs(j - k), 1, deg) for k in range(N)] for j in range(N)]
        kap = vzf.series_cumulants(vzf.poly_det(M, deg), deg)
        assert kap[2] == Fraction(1, 2)
        assert kap[2 * N + 2] == -Fraction(math.comb(2 * N + 2, N + 1), 2 ** (2 * N + 2))


def test_exceptional_lie_groups_cartan_from_first_principles():
    expected_roots = {"G2": 6, "F4": 24, "E6": 36, "E7": 63, "E8": 120, "B3": 9, "B4": 16, "D5": 20}
    for gname, count in expected_roots.items():
        A, _ = vzf.CARTAN_DATA[gname]
        assert len(vzf.positive_roots(A)) == count


def test_e7_quartic_freudenthal_invariant():
    A, d = vzf.CARTAN_DATA["E7"]
    hw = (0, 0, 0, 0, 0, 0, 1)
    assert vzf.weyl_dim(A, d, hw) == 56
    W = vzf.freudenthal_weights(A, d, hw)
    assert sum(W.values()) == 56
    dec = vzf.brauer_klimyk(A, W, hw)
    assert dec.get(hw, 0) == 0  # Z_2 center kills cubic invariant
    assert sum(v * v for v in dec.values()) == 4  # kappa_4 = 4 - 3 = +1 > 0


def test_e8_and_f4_cubic_and_quartic():
    for gname, hw, dim in [("F4", (0, 0, 0, 1), 26), ("E8", (0, 0, 0, 0, 0, 0, 0, 1), 248)]:
        A, d = vzf.CARTAN_DATA[gname]
        W = vzf.freudenthal_weights(A, d, hw)
        assert sum(W.values()) == dim
        dec = vzf.brauer_klimyk(A, W, hw)
        assert dec.get(hw, 0) == 1
        assert sum(v * v for v in dec.values()) == 5


def test_rational_spectral_isolation_gaps():
    assert Fraction(5, 3) > vzf.exp_rational_upper(Fraction(1021, 2000), terms=18)
    assert Fraction(83, 64) > vzf.exp_rational_upper(Fraction(1039, 4000), terms=18)
    assert Fraction(43, 24) > vzf.exp_rational_upper(Fraction(1166, 2000), terms=18)


def test_rsk_hook_length_plancherel_identities():
    for k in range(1, 7):
        parts = vzf.partitions(k)
        assert sum(vzf.hook_length_f(lam) ** 2 for lam in parts) == math.factorial(k)
    for k in range(1, 5):
        m = 2 * k
        parts = vzf.partitions(m)
        double_fact = math.prod(range(1, m, 2))
        even_rows = sum(vzf.hook_length_f(lam) for lam in parts if all(r % 2 == 0 for r in lam))
        even_cols = sum(
            vzf.hook_length_f(lam)
            for lam in parts
            if all(c % 2 == 0 for c in vzf.conjugate_partition(lam))
        )
        assert even_rows == double_fact
        assert even_cols == double_fact


def test_rushbrooke_and_widom_multicritical_laws():
    for r in range(1, 15):
        beta = Fraction(1, 2 * r)
        delta = Fraction(2 * r + 1)
        gamma = Fraction(1)
        alpha_p = Fraction(r - 1, r)
        assert alpha_p + 2 * beta + gamma == Fraction(2)
        assert gamma == beta * (delta - 1)
