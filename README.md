# Complete Killing–Cartan Classification of Strict Character Sub-Gaussianity and Polyakov-Loop Deconfinement Phase Transitions

[![CI Verification](https://github.com/lluiseriksson/polyakov-killing-cartan-rigidity/actions/workflows/ci.yml/badge.svg)](https://github.com/lluiseriksson/polyakov-killing-cartan-rigidity/actions/workflows/ci.yml)

Companion open-source verification repository (MIT License) for the paper:

> **Lluis Eriksson**, *Complete Killing–Cartan Classification of Strict Character Sub-Gaussianity, Exact Mean-Field and $\mathbb{Z}^d$ Polyakov-Loop Deconfinement Phase Transitions, Multicritical $\mathrm{Sp}(n)$ Exponents, and the Painlevé II $\mathrm{SO}(N)$ Scaling Law* (2026).

## Main Results

1. **Complete Killing–Cartan Classification (Theorem 1):** Among all compact connected simple Lie groups $G$ (simply connected or not) and all non-trivial irreducible unitary representations $V$, the character $\chi_V(g) = \operatorname{tr}_V(g)$ is strictly sub-Gaussian ($\mathcal{R}(G,V) := \sup_{h\neq 0} \Lambda_{G,V}(h)/(\tfrac{1}{2}\sigma_{G,V}^2 h^2) = 1$) **if and only if** $(G,V) \cong (\mathrm{Sp}(n), \mathbf{2n})$ for some $n \ge 1$.
   - Exact RSK / Baik–Rains partition positivity proves strict sub-Gaussianity term-by-term for $(\mathrm{Sp}(n), \mathbf{2n})$, $(\mathrm{U}(N), \mathbf{N})$, and $(\mathrm{O}(N), \mathbf{N})$, with exact leading non-Gaussian cumulants $\kappa_{2n+2}(\mathrm{Sp}(n)) = -1$, $\kappa_{2N+2}(\mathrm{O}(N)) = -C_{N+1}$, and $\kappa_{2N+2}(\mathrm{U}(N)) = -2^{-(2N+2)}\binom{2N+2}{N+1}$.
   - Zero-casework Lie-algebra embedding classifies every other pair $(G,V)$ into a 3-tier obstruction hierarchy (Tier I cubic, Tier II quartic tensor-square, Tier III determinant anomaly for $\mathrm{SU}(N), \mathrm{SO}(N)$, $N \ge 5$), with a uniform spectral-isolation gap $\mathcal{R}(G,V) \ge 2\log(5/3) > 1.02165$ (real/pseudoreal) and $\mathcal{R}(G,V) \ge 4\log(83/64) > 1.03982$ (complex) across all Tier I and Tier II pairs.
2. **Mean-Field Deconfinement, Multicritical $\mathrm{Sp}(n)$ Tower, and Dynamical Mixing Dichotomy (Theorem 2):** Exact continuous $(r+1)$-th order multicritical transitions ($\beta = \frac{1}{2r}, \delta = 2r+1, \gamma = 1, \alpha_+ = 1 - \frac{1}{r}$) and polynomial critical slowing down $\lambda_1(M;1) \lesssim M^{-r/(r+1)}$ for $(\mathrm{Sp}(n), \mathbf{2n}), (\mathrm{U}(N), \mathbf{N}), (\mathrm{O}(N), \mathbf{N})$, versus strictly first-order deconfinement at $\kappa_c = \mathcal{R}^{-1} < 1$ and exponential Glauber/Langevin mixing collapse $\lambda_1(M;\kappa_c) \le C M^c e^{-M\Delta\Phi}$ for all other $(G,V)$.
3. **Exact Large-$N$ Painlevé II / Ferrari–Spohn Scaling Law for $\mathrm{SO}(N)$ (Theorem 3):**
   $$\lim_{N\to\infty} N^2\bigl(1 - \kappa_c(\mathrm{SO}(N),\mathbf{N})\bigr) = 8\,\mathcal{C}_{\mathrm{TW}} = 3.2986933626\ldots, \qquad \lim_{N\to\infty}\Delta\Phi(\mathrm{SO}(N),\mathbf{N}) = \mathcal{C}_{\mathrm{TW}} = 0.4123366703\ldots,$$
   where $\mathcal{C}_{\mathrm{TW}} = \max_{s\in\mathbb{R}}\log\det(I+\mathcal{A}_s) = \max_{s\in\mathbb{R}}\log(F_2(s)/F_1(s))$ is attained at the unique root $s^* = -1.8729286664\ldots$ of the Painlevé II equation $q(s^*) = \int_{s^*}^\infty q(t)^2\,dt$.
4. **Non-Perturbative $\mathbb{Z}^d$ Lattice Deconfinement & 1D Transfer-Operator Spectral Theory (Theorems 4 & 5):** Self-contained positive-spectrum Hubbard–Stratonovich upper bound, FSS reflection-positivity infrared bound + convexity bridge yielding $\lim_{d\to\infty}\kappa_c(\mathbb{Z}^d;G,V) = \mathcal{R}(G,V)^{-1}$ and explicit 3D deconfinement thresholds (including $\kappa_3^{\mathrm{deconf}}(G_2,\mathbf{7}) = 0.6256 < 1$), plus exact 1D transfer-operator trace and $L=2$ baryon-sector splitting.

## Four-Layer Verification

```bash
# Layer 1: Zero-float exact-Q algebraic certifier (15 certificates, AST = (0,0,0))
python3 src/verify_zero_float.py

# Layer 2: Strict pytest suite (-W error)
pytest -W error -v tests/test_polyakov_rigidity.py

# Layer 3: Pure Init-only Lean 4.36.0 formalization (31 theorems, 0 sorry, 0 Classical.choice)
cd lean && lake build PolyakovRigidity && lake env lean -DwarningAsError=true PolyakovRigidity.lean && lake env lean AuditAxioms.lean

# Layer 4: High-precision numerical tables (mpmath + Bornemann Airy determinant)
python3 src/hp_certify.py
```

## License

- Code & Lean 4 formalization: **MIT License** (`LICENSE`).
- Manuscript (`paper/main.tex`): **CC-BY-4.0**.
