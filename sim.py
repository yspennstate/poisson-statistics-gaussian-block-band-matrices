"""Eigenvalues near zero of periodic Gaussian block band matrices.

For N = 4096 and block sizes W = 8, 64, 512 this draws independent samples of
the matrix X of the paper, computes the eigenvalues closest to zero and writes
the rescaled points sqrt(N/pi)*lambda to points_W<W>.npy.

Usage: python3 sim.py W [samples]
"""
import sys
import numpy as np
import scipy.linalg as sl
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, eigs, splu

N = 4096
K = 48  # eigenvalues kept per sample


def sample(W, rng):
    m = N // W
    rows, cols, vals = [], [], []
    for i in range(m):
        for j in {(i - 1) % m, i, (i + 1) % m}:
            r, c = np.meshgrid(np.arange(i * W, (i + 1) * W),
                               np.arange(j * W, (j + 1) * W), indexing="ij")
            g = (rng.standard_normal((W, W)) + 1j * rng.standard_normal((W, W)))
            rows.append(r.ravel())
            cols.append(c.ravel())
            vals.append(g.ravel() / np.sqrt(6 * W))
    return sp.csc_matrix((np.concatenate(vals),
                          (np.concatenate(rows), np.concatenate(cols))),
                         shape=(N, N))


def near_zero(X, W):
    if W >= 256:
        lu = sl.lu_factor(X.toarray(), overwrite_a=True, check_finite=False)
        solve = lambda v: sl.lu_solve(lu, v, check_finite=False)
    else:
        solve = splu(X).solve
    op = LinearOperator((N, N), matvec=solve, dtype=complex)
    mu = eigs(op, k=K, which="LM", return_eigenvectors=False, ncv=2 * K + 16,
              v0=np.ones(N, dtype=complex), tol=1e-9)
    lam = 1 / mu
    return lam[np.argsort(abs(lam))]


def main():
    W = int(sys.argv[1])
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 300
    rng = np.random.default_rng(20261224 + W)
    out = np.empty((n, K), dtype=complex)
    for s in range(n):
        out[s] = np.sqrt(N / np.pi) * near_zero(sample(W, rng), W)
        if s % 25 == 24 or s == n - 1:
            np.save("points_W%d.npy" % W, out[: s + 1])
            print(W, s + 1, flush=True)


if __name__ == "__main__":
    main()
