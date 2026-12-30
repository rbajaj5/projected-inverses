"""Compute a rank-one RMS constant for the GOE and GUE bulk limits.

Run with "python palm.py". Dependencies are NumPy and SciPy.

For an independent rank-one projection, the conditional mean of n times the
squared projected-to-full inverse operator norm ratio is exactly the stable
rank of B^{-1}. This follows from E|<p,u_j>|^2 = 1/n for Haar eigenvectors.
Here we integrate the *limiting* stable rank, including all bulk points.

Let X be the unit-intensity sine process, D = min_{x in X}|x| and
H = sum_{x in X} D^2/x^2. Define E(r) = P[X misses A], A = (-r,r), and
1 + h_r(x) = conditional intensity at x outside A given that gap.
Writing D^2 as the integral of 2r times the indicator of the gap and using
reflection symmetry gives

  E[H] = 4 int_0^infty E(r) [1 + r int_r^infty h_r(x) dx/x^2] dr.

Equivalently E(r)[1 + h_r(x)] is the reduced Palm gap probability at x.
The unit background is integrated analytically. Only h_r is truncated.

For GUE, K(t) = sinc(t). For GOE, with S = sinc, use the matrix kernel
[[S, S'], [int_0^t S - sign(t)/2, S]]. The gap is det(I-K_A)^(1/p)
for p = 1 (GUE) or 2 (GOE), in the Fredholm series convention. Taking
the first variation when adding a tiny exterior interval at x gives

  h_r(x) = tr[K(x,A) (I-K_A)^(-1) K(A,x)] / p.

This follows by a Schur complement, using K(x,x) = I_p. For GOE the
lower-left entry has a jump. We integrate its sign term against the
interpolating polynomial exactly and use Gauss-Legendre for smooth terms.

Reference for the kernels and parity checks: C. A. Tracy and H. Widom,
"On Orthogonal and Symplectic Matrix Ensembles", sections II and IV,
equations (9), (26), (27), (30), https://arxiv.org/abs/solv-int/9509007 .
Lengths are rescaled to unit density here. The weighted integral for E[H]
is derived above. Quadrature refinements are empirical checks, not certified
error bounds. The printed RMS is sqrt(E[H]), not a mean norm ratio.
"""
import os

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"

import numpy as np
from scipy.special import eval_legendre, roots_legendre, sici


def kernel(t, beta):
    """Translation-invariant scalar or 2-by-2 block kernel at all differences t."""
    s = np.sinc(t)
    if beta == 2:
        return s
    if beta != 1:
        raise ValueError("beta must be 1 or 2")
    ds = (np.cos(np.pi*t) - s) / np.where(t == 0, 1.0, t)
    js = sici(np.pi*t)[0]/np.pi - 0.5*np.sign(t)
    return np.block([[s, ds], [js, s]])


def interval_rule(m):
    """Return nodes, weights and matrix for half the sign integral on [-1,1]."""
    z, w = roots_legendre(m)
    degree = np.arange(m)[None, :]
    basis = eval_legendre(degree, z[:, None])
    # Half the sign integral of P_j equals (P_{j+1} - P_{j-1})/(2j+1)
    # for j>=1 and z for j=0. Orthogonality cancels 2j+1.
    primitive = np.empty_like(basis)
    primitive[:, 0] = z
    primitive[:, 1:] = eval_legendre(degree[:, 1:]+1, z[:, None])-basis[:, :-1]
    return z, w, 0.5*(primitive @ basis.T)*w


def gap_and_excess(r, x, beta, rule):
    """Nyström approximation for the gap and conditional excess at x >= r."""
    z, w, sign = rule
    nodes = r*z
    delta = nodes[:, None]-nodes[None, :]
    weights = r*np.tile(w, 3-beta)
    matrix = kernel(delta, beta)*weights
    if beta == 1:
        m = len(z)
        matrix[m:, :m] = sici(np.pi*delta)[0]/np.pi*(r*w) - r*sign
    op = np.eye(len(matrix)) - matrix
    det = np.linalg.det(op)
    if det <= 0:
        raise ArithmeticError("Nonpositive gap determinant. Check quadrature resolution.")
    gap = det**(1/(3-beta))
    left = kernel(x[:, None]-nodes[None, :], beta)
    right = kernel(nodes[:, None]-x[None, :], beta)
    # Weight the resolvent on the left to account for the last integral.
    weighted = weights[:, None]*np.linalg.inv(op)
    diag = np.sum((left @ weighted)*right.T, axis=1)
    return gap, diag.reshape(3-beta, len(x)).mean(axis=0)


def estimate(beta, m, nr, cutoff, rmax, nq=9):
    rule = interval_rule(m)
    radii, outer = roots_legendre(nr)
    nodes, weights = roots_legendre(nq)
    total = 0.0
    for r, wr in zip(rmax*(1+radii)/2, rmax*outer/2):
        # Unit panels in x-r with geometric subpanels close to a small r.
        steps = int(np.ceil(max(0.0, -np.log2(r))))
        near = np.geomspace(min(1.0, r), 1.0, steps+1)
        edges = np.unique(np.r_[np.arange(cutoff+1), near])
        half = np.diff(edges)[:, None]/2
        x = r+(edges[:-1, None]+half*(nodes+1)).ravel()
        wx = (half*weights).ravel()
        gap, excess = gap_and_excess(r, x, beta, rule)
        total += 4*wr*gap*(1+r*(wx @ (excess/x**2)))
    return total


def parity_gap(r, beta):
    """Evaluate the gap independently via parity on the positive half interval."""
    z, w = roots_legendre(24)
    y, w = r*(1+z)/2, r*w/2
    a = np.sinc(y[:, None]-y[None, :])
    b = np.sinc(y[:, None]+y[None, :])
    eye = np.eye(len(w))
    even = np.linalg.det(eye - (a+b)*w)
    return even if beta == 1 else even*np.linalg.det(eye - (a-b)*w)


def check_kernel(beta):
    """Check gap and boundary intensity using E'(r) = -2 E(r)(1+h_r(r))."""
    rule = interval_rule(22)
    err = 0.0
    for r in (0.075, 0.3, 0.65, 1.1):
        gap, excess = gap_and_excess(r, np.array([r]), beta, rule)
        step = 1e-5
        slope = (parity_gap(r+step, beta)-parity_gap(r-step, beta))/(2*step)
        err = max(err, abs(gap-parity_gap(r, beta)), abs(2*gap*(1+excess[0])+slope))
    if err > 5e-8:
        raise ArithmeticError(f"Kernel check failed with maximum discrepancy {err:.3e}")
    return err


if __name__ == "__main__":
    for beta, name in ((1, "GOE"), (2, "GUE")):
        print(f"{name}   max gap and slope check error {check_kernel(beta):.3e}")
        print(" m  nr   x-r max  r max      E[H]        sqrt(E[H])")
        vals = []
        for params in ((16, 42, 24, 3.0), (20, 72, 64, 3.5), (24, 88, 120, 3.5)):
            value = estimate(beta, *params)
            vals.append(value)
            print("%2d %3d   %5d    %4.1f   %11.8f    %11.8f" %
                  (*params, value, np.sqrt(value)))
        change = abs(vals[-1]-vals[-2])
        print(f"Last change in E[H] {change:.3e}")
        if change > 2e-6:
            raise ArithmeticError("Quadrature did not stabilize.")
