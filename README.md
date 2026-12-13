# Killing–Cartan Classification of Character Sub-Gaussianity, Polyakov-Loop Deconfinement, Multicritical Sp(n) Exponents, and the Painlevé II SO(N) Scaling Law

[![CI Verification](https://github.com/lluiseriksson/polyakov-killing-cartan-rigidity/actions/workflows/ci.yml/badge.svg)](https://github.com/lluiseriksson/polyakov-killing-cartan-rigidity/actions/workflows/ci.yml)

Companion open-source verification repository (MIT License) for the paper:

> **Lluis Eriksson**, *Killing–Cartan Classification of Character Sub-Gaussianity, Polyakov-Loop Deconfinement, Multicritical $\mathrm{Sp}(n)$ Exponents, and the Painlevé II $\mathrm{SO}(N)$ Scaling Law* (2026).

## Main Results

1. **Killing–Cartan Classification (Theorem 1):** Among all compact connected simple Lie groups $G$ (simply connected or not) and all non-trivial irreducible unitary representations $V$, $\chi_V$ is strictly sub-Gaussian ($\mathcal{R}(G,V) = 1$) **if and only if** $(G,V) \cong (\mathrm{Sp}(n), \mathbf{2n})$ ($n \ge 1$). Exact RSK partition positivity (Rains; Baik–Rains) proves $\mathcal{R} = 1$ for $(\mathrm{Sp}(n), \mathbf{2n})$, $(\mathrm{U}(N), \mathbf{N})$, and $(\mathrm{O}(N), \mathbf{N})$, with exact leading non-Gaussian cumulants $\kappa_{2n+2}(\mathrm{Sp}(n)) = -1$, $\kappa_{2n+4}(\mathrm{Sp}(n)) = 2n+3$, $\kappa_{2N+2}(\mathrm{O}(N)) = -C_{N+1}$, and $\kappa_{2N+2}(\mathrm{U}(N)) = -2^{-(2N+2)}\binom{2N+2}{N+1}$. Every other simple pair $(G,V)$ falls into an exhaustive 3-tier obstruction hierarchy (Tier I cubic, Tier II quartic tensor-square via Larsen-type Lie-algebra rigidity, Tier III determinant anomaly for $\mathrm{SU}(N)$ $N \ge 4$ and $\mathrm{SO}(N)$ $N \ge 5$), with a uniform spectral-isolation gap $\mathcal{R} \ge 2\log(5/3) > 1.02165$ (real/pseudoreal) and $\mathcal{R} \ge 4\log(83/64) > 1.03982$ (complex) across all Tier I and Tier II pairs.
2. **Mean-Field Deconfinement, Multicritical Exponents, and Mixing Collapse (Theorem 2):** Continuous transitions at $\kappa_c = 1$ with $f_{\mathrm{MF}}(1+\varepsilon) \sim c\,\varepsilon^{1+1/r}$, exact exponents $(\beta, \delta, \gamma, \alpha_+) = (\frac{1}{2r}, 2r+1, 1, 1-\frac{1}{r})$, and at least polynomial critical slowing down $\lambda_1(M;1) \le C_r M^{-r/(r+1)}$ for $(\mathrm{Sp}(n),\mathbf{2n}), (\mathrm{U}(N),\mathbf{N}), (\mathrm{O}(N),\mathbf{N})$, versus strictly first-order deconfinement at $\kappa_c = \mathcal{R}^{-1} < 1$ and unconditional exponential Glauber/Langevin mixing collapse $\lambda_1(M;\kappa_c) \le C M^{2D} e^{-M\Delta\Phi}$ for all other simple $(G,V)$.
3. **Exact Large-$N$ Painlevé II / Ferrari–Spohn Scaling Law for $\mathrm{SO}(N)$ (Theorem 3):**
   $$\lim_{N\to\infty} N^2\bigl(1 - \kappa_c(\mathrm{SO}(N),\mathbf{N})\bigr) = 8\,\mathcal{C}_{\mathrm{TW}} = 3.2986933626\ldots, \qquad \lim_{N\to\infty}\Delta\Phi(\mathrm{SO}(N),\mathbf{N}) = \mathcal{C}_{\mathrm{TW}} = 0.4123366703\ldots,$$
   where $\mathcal{C}_{\mathrm{TW}} = \max_{s\in\mathbb{R}}\log\det(I+\mathcal{A}_s)$ is attained uniquely (proved via Miura transform $u = q' + q^2$) at $s^* = -1.8729287041\ldots$.
4. **Non-Perturbative $\mathbb{Z}^d$ Lattice Deconfinement & 1D Transfer Operators (Theorems 4 & 5):** Self-contained positive-spectrum Hubbard–Stratonovich upper bound, FSS reflection-positivity infrared bound + convexity bridge establishing unconditional $3$D spontaneous $\mathbb{Z}_2$ center-symmetry breaking strictly below $\kappa_{\mathrm{sp}} = 1$ for $\mathrm{SO}(2n)$ at $n = 2, 3, 4$ (50-digit outward-rounded `mpmath.iv` bounds $\kappa_c^{\mathrm{SSB}} \le 0.978003, 0.989932, 0.994234$) and all sufficiently large $n$ (via a rigorous interval-certified Rayleigh-trace lower bound $2\mathcal{C}_{\mathrm{TW}} \ge 0.819571 > 0.720511 \ge \vartheta_3$), Biskup–Chayes high-$d$ first-order coexistence, and exact 1D transfer-operator $L=1$ parity/phase degeneracy versus strict $L \ge 2$ excess (equal at $L=2$ to $2\kappa^N/N!$ for $\mathrm{SU}(N)$ and $2^{2n+1}\kappa^{2n+1}/(2n+1)!$ for $\mathrm{SO}(2n+1)$).

## Four-Layer Verification

```bash
# Layer 1: Zero-float exact-Q algebraic certifier (20 certificates, AST = (0,0,0))
python3 src/verify_zero_float.py

# Layer 2: Strict pytest suite (-W error, 11 tests)
pytest -W error -v tests/test_polyakov_rigidity.py

# Layer 3: Pure Init-only Lean 4.36.0 discrete algebraic skeleton (34/34 audited theorems, 0 sorry, 0 Classical.choice)
cd lean && lake build PolyakovRigidity && lake env lean -DwarningAsError=true PolyakovRigidity.lean && lake env lean -DwarningAsError=true AuditAxioms.lean

# Layer 4 (fast CI subset): 50-digit outward-rounded mpmath.iv interval certificates
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -c "import src.hp_certify as h; h.certify_iv_lower_bounds(); h.certify_iv_3d_ssb_and_painleve(); print('IV_CERTS_PASS')"

# Layer 4 (full): interval + high-precision tables & Bornemann Nyström root-finding
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 src/hp_certify.py
```

## License

- Code & Lean 4 formalization: **MIT License** (`LICENSE`).
- Manuscript (`paper/main.tex`): **CC-BY-4.0**.
