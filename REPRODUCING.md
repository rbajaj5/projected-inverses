# Projected inverse norms in the GOE and GUE

The experiment analyzes the norm expressions in Theorem 1 and Table 1 of Yixuan Liang and Jin-Peng Liu, [Quantum Algorithms for Projected Linear Systems and Linear ODEs with Additive Complexity](https://arxiv.org/abs/2612.45795). The random matrix results and numerical calculations are derived in the accompanying note. The code calculates spectral quantities. No quantum circuit was run.

## Reproduce

The supplied CSV, plot, and test logs can be used without rerunning anything. Raw draw arrays are generated locally by simulate.py. To regenerate all outputs from this directory, use Python 3.12 with NumPy, SciPy, and ReportLab. The tested versions are listed in requirements.txt. The simulation seed is 261245795 and independent seeds are assigned by size, symmetry class and block index. Varying the worker count preserves these seeds.

```sh
python -m pip install -r requirements.txt
python simulate.py --workers 4
python summarize.py
python check.py
python palm.py
python determinant.py
```

For a short smoke test, run `python simulate.py --quick`. This produces separate quick_ files and leaves the full results untouched. To typeset the report, run `xelatex Projected-Inverses.tex` twice. The TeX source uses Liberation Serif, Liberation Sans and Latin Modern Math. The table and captions in the source contain the reported values for the included run. If you change the design, update those values before rebuilding.

## Model and sampling

- Use H drawn from a centered Wigner-normalized GOE (beta=1) or GUE (beta=2) with off-diagonal second moment 1/n. Set B=H/||H||. The ratios are unchanged by scalar normalization.
- The rank-k projection selects the first k coordinates. The basis of eigenvectors is Haar and is independent of the spectrum. The right-hand side b is an independent real or complex Haar unit vector. Its coordinates are sampled in the eigenbasis.
- Draw the eigenvalues using the Gaussian Hermite tridiagonal model. Do not use the tridiagonal eigenvectors. Generate the required rows of a separate Haar matrix by Gaussian QR. Compute (minimum absolute eigenvalue)/lambda for each eigenvalue so that the largest inverse singular value is scaled to one. This avoids forming a badly conditioned dense inverse.
- Use 4,000, 12,000, and 3,000 independent samples per ensemble at n=64, 256, and 512, respectively. Different ranks of the same matrix are paired observations. No condition-number cutoff or tail trimming was used.
- The independent validation uses 1,200 direct dense matrices per ensemble at n=64. It compares spectral and direct inversions, dense and tridiagonal sampling, the empirical beta law, and two quadrature step sizes. The raw arrays exclude these validation matrices.
- The QR diagonal phase convention cancels from each projected norm. Minor floating-point differences across numerical libraries are possible.

## File and column guide

Each `draws_N_beta.npz` contains `ks` (projection ranks), `fields` and `draws`. The axes are sample, rank, field. The arrays contain only numeric data and Unicode field names. No pickling is needed.

Write x=B^{-1} b, kappa=||B^{-1}||, D=||Pi B^{-1}||/kappa, F=||Pi x||/||x||, J=D/F and V=||Pi B^{-1}||/||Pi x||.

| Field | Value |
| --- | --- |
| ratio | D |
| projected_fraction | F |
| amplification_over_kappa | J |
| vector_over_sqrt_n | V/sqrt(n) for one sampled b |
| conditional_mean_vector_over_sqrt_n | E_b[V given the matrix and projection]/sqrt(n) |
| kappa_over_n | kappa/n |
| inverse_stable_rank | squared Frobenius norm of B^{-1} divided by kappa squared |
| amplification_over_n | kappa J/n |
| solution_over_sqrt_n | ||x||/sqrt(n) |

In `summary.csv`, p10, p50, p90 are empirical quantiles. The sampled means shown for the vector quantity use the conditional integral to reduce variance. The column for the solve-first vector mean uses the k=n mean times the exact inverse beta half-moment of F. SE means the sample standard deviation divided by the square root of the number of matrices. An infinite mean is written as inf and its SE is left empty. No finite empirical matrix mean is offered as a population estimate. The inverse stable rank is repeated across ranks.

## Conditional integration and the rank-one limit

Let w_j be the squared singular values of Pi B^{-1} divided by the largest squared singular value. Separating direction and length of a standard real Gaussian vector (or its circular complex analogue), then Laplace-transforming the inverse square root, gives the following integral.

```math
\frac{\mathbb{E}_b V}{\sqrt n}
=\frac{2\Gamma(\beta n/2)}{\sqrt{\pi n}\,\Gamma((\beta n-1)/2)}
\int_{-\infty}^\infty e^z\prod_j(1+ w_j e^{2z})^{-\beta/2}\,dz.
```

The conditional calculation uses a logarithmic integration variable. Rank one is handled exactly, including the divergent real mean. The real rank-two integral is also cross-checked against a complete elliptic integral. `palm.py` is independent of the sampling code. It evaluates the limiting rank-one root-mean-square constant via the sine-process gap and exterior intensity. Its refinement study and two kernel checks are recorded in palm-check.txt. These numerical checks do not certify an error bound.

## Background

- [Najnudel and Virág, Theorem 7](https://arxiv.org/abs/1904.00858) gives the count discrepancy used to bound the inverse stable rank.
- [Valkó and Virág, Theorem 1](https://arxiv.org/abs/0712.2000) gives the bulk point-process limit. Equation 21 gives the Hermite tridiagonal model.
- [Aizenman, Peled, Schenker, Shamis and Sodin, Theorem 1](https://arxiv.org/abs/1509.01799) gives a uniform interval count bound.
- [Tracy and Widom, Sections II and IV](https://arxiv.org/abs/solv-int/9509007) supply the gap kernels and parity formulas.

## Exact determinant formulas and tail checks

Run `python determinant.py` to check the directional determinant and cofactor formulas against the singular values of inverse row blocks. The same program samples one million independent 3-by-3 matrices in each symmetry class in batches of 20,000. For rank one it reports the ratio of projected and full tail probabilities for both Wigner and unit-operator normalization. For rank two it checks the matrix factor at error 0.1 against the tail of the condition number. The reported threshold 100 is finite. The limiting tail identities are derived on pages 6 and 7, independently of the simulations.

The chi-circle variable comes from [Bajaj's 2016 report](https://web.mit.edu/18.338/www/projects/bajaj_report.pdf), Section 2. The determinant moments use [Bornemann and La Croix](https://arxiv.org/abs/1502.05946), Corollary 5.1 and equation (6.1). See also [the corrected density calculation](https://github.com/rbajaj5/goe-determinant-factor-density).
