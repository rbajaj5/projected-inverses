# Projected inverse norms in the GOE and GUE

[Research note (PDF)](Projected-Inverses.pdf) · [Proof source](Projected-Inverses.tex) · [Numerical results](summary.csv) · [Reproduce the experiments](REPRODUCING.md)

How much does a rank-$k$ projection help when a quantum linear solver only needs part of its answer? For a centered Gaussian matrix, the projection typically shrinks the inverse norm and the solution norm by the same factor. This explains why the projected algorithm can avoid most of the overhead of solving first and then projecting.

This note analyzes the two upper-bound expressions in [Liang and Liu, Theorem 1 and Table 1](https://arxiv.org/abs/2612.45795), assuming tight norm information. The estimates concern the expressions themselves. They do not establish an average-case query lower bound or a measured quantum speedup.

## A typical input

Let $H$ be an unshifted GOE or GUE matrix, $B=H/\|H\|$, and $\Pi$ an independent rank-$k$ orthogonal projection over the same field. For solution statements take an independent uniform unit vector $b$. Write

```math
x=B^{-1}b,\qquad
D=\frac{\|\Pi B^{-1}\|}{\|B^{-1}\|},\qquad
F=\frac{\|\Pi x\|}{\|x\|},\qquad \kappa=\|B^{-1}\|.
```

The note derives the following results.

- **Growing rank.** The mean absolute deviation of $nD^2/k$ from one is $O(k^{-1/2})$. When $k$ grows with $k/n$ tending to a limit below one, a Gaussian fluctuation law separates the two symmetry classes.
- **Fixed rank.** A sine process with independent Gaussian vectors gives the limiting law of $\sqrt n D$. Numerical quadrature gives rank-one root-mean-square constants of 1.25520 for GOE and 1.22508 for GUE.
- **Query bounds.** For growing rank, $D/F$ tends to one in probability. The mean vector factor is of order $\sqrt n$ when $\beta k>1$, compared with $n/\sqrt k$ for the solve-first baseline. Its mean diverges in the real rank-one case.

At dimension 256 and rank 16, 12,000 independent matrices per ensemble gave the following estimates. The rightmost columns are mean norm factors before any unspecified constants in the query bounds.

| Ensemble | Mean D | Median D/F | Solve-first vector factor | Projected vector factor |
| --- | ---: | ---: | ---: | ---: |
| GOE | 0.2540 | 1.010 | 97.2 | 24.0 |
| GUE | 0.2544 | 1.009 | 72.9 | 18.2 |

## Rare, nearly singular inputs

At fixed dimension, the ratio of projected to full inverse-norm tail probabilities has an exact limit. Here $\beta=1$ for GOE and $\beta=2$ for GUE.

```math
\lim_{t\to\infty}
\frac{\Pr(\|\Pi B^{-1}\|>t)}{\Pr(\kappa>t)}
=\frac{\Gamma((\beta k+1)/2)\Gamma(\beta n/2)}
{\Gamma(\beta k/2)\Gamma((\beta n+1)/2)}.
```

For the matrix-query expression $M=\kappa(D/F+\log(1/\epsilon))$, the leading singular mode also governs the normalized solution. When $\beta k>1$ and the accuracy is fixed, the projection gain cancels even in the leading tail coefficient.

```math
\lim_{t\to\infty}\frac{\Pr(M>t)}{\Pr(\kappa>t)}
=1+\log(1/\epsilon).
```

The untruncated matrix expression has infinite mean. Its capped mean grows logarithmically in the cap. The [tail checks](determinant-check.txt) include one million 3-by-3 matrices per ensemble. At rank two and error 0.1, the ratios of exceedance counts for the rescaled matrix factor and the condition number at threshold 100 were 1.0088 and 1.0006, respectively.

## Connection to the MIT determinant project

Pages 6–7 give a directional determinant formula for the projected norm. They also express the odd-dimensional GOE eigenvalue intensity at zero in terms of the second moment of the exceptional chi variable in [Ravi Andrew Bajaj's 2016 MIT 18.338 report](https://web.mit.edu/18.338/www/projects/bajaj_report.pdf). The argument uses the defining variable and the [Bornemann–La Croix factorization](https://arxiv.org/abs/1502.05946). The [companion repository](https://github.com/rbajaj5/goe-determinant-factor-density) records the corrected density.

## Status

Research note with proofs, numerical checks and reproducible scripts. The random matrix calculations apply to this model. A projector selected using the spectrum, a shifted matrix or a right-hand side correlated with the matrix can change the result. The note has not undergone peer review. No claim of priority is made.
