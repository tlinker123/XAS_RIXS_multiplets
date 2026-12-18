"""Compiled kernels for the Krylov loops (optional; needs numba).

Each kernel performs the same floating-point operations, in the same order, as
the numpy expression it replaces in :mod:`xas_rixs.solver`, so results are
bitwise identical; it only avoids the temporaries and the repeated passes over
memory.  The matrices are the real and (optional) imaginary parts of a
Hermitian CSR matrix (:func:`xas_rixs.solver._real_split`).  Without numba,
:data:`HAVE_NUMBA` is false and the solver keeps its numpy code.
"""

from __future__ import annotations

import numpy as np

try:
    import numba
    HAVE_NUMBA = True
except ImportError:                                     # pragma: no cover
    HAVE_NUMBA = False

if HAVE_NUMBA:
    _jit = numba.njit(cache=True, nogil=True)

    @_jit
    def _spmm_into(indptr, indices, data, X, Y):
        """Y = A @ X for real CSR A and complex X, Y (n, k), as scipy's csr_matvecs
        on the interleaved real block: each element summed over the row in order."""
        n, k = Y.shape
        for i in range(n):
            for c in range(k):
                Y[i, c] = 0.0
            for jj in range(indptr[i], indptr[i + 1]):
                a = data[jj]
                j = indices[jj]
                for c in range(k):
                    Y[i, c] = complex(Y[i, c].real + a * X[j, c].real,
                                      Y[i, c].imag + a * X[j, c].imag)

    @_jit
    def _spmm_add_imag(indptr, indices, data, X, Y, Z):
        """Y += 1j * (B @ X) for real CSR B, as hmul: Z = B @ X first, then the add."""
        _spmm_into(indptr, indices, data, X, Z)
        n, k = Y.shape
        for i in range(n):
            for c in range(k):
                Y[i, c] = complex(Y[i, c].real - Z[i, c].imag, Y[i, c].imag + Z[i, c].real)

    @_jit
    def _spmm_alpha(indptr, indices, data, X, Y, Z, has_im, a):
        """Y = A @ X (+ 1j * Z, Z = B @ X precomputed) and a[c] = Re sum_i conj(X) Y,
        accumulated row by row while the row of Y is in cache."""
        n, k = Y.shape
        for c in range(k):
            a[c] = 0.0
        for i in range(n):
            for c in range(k):
                Y[i, c] = 0.0
            for jj in range(indptr[i], indptr[i + 1]):
                v = data[jj]
                j = indices[jj]
                for c in range(k):
                    Y[i, c] = complex(Y[i, c].real + v * X[j, c].real,
                                      Y[i, c].imag + v * X[j, c].imag)
            for c in range(k):
                if has_im:
                    Y[i, c] = complex(Y[i, c].real - Z[i, c].imag, Y[i, c].imag + Z[i, c].real)
                a[c] += X[i, c].real * Y[i, c].real + X[i, c].imag * Y[i, c].imag

    @_jit
    def _multi_lanczos_core(re_p, re_i, re_d, im_p, im_i, im_d, has_im, F, m, tol):
        """The loop of :func:`xas_rixs.solver.multi_lanczos`; returns alpha, beta, length, nrm."""
        dim, ncol = F.shape
        nrm = np.zeros(ncol)
        for i in range(dim):
            for c in range(ncol):
                nrm[c] += F[i, c].real * F[i, c].real + F[i, c].imag * F[i, c].imag
        nrm = np.sqrt(nrm)
        live = nrm > 1e-14
        Q = np.zeros_like(F)
        for i in range(dim):
            for c in range(ncol):
                if live[c]:                 # numpy's complex division: times 1/nrm
                    scl = 1.0 / nrm[c]
                    Q[i, c] = complex(F[i, c].real * scl, F[i, c].imag * scl)
        Qp = np.zeros_like(F)
        W = np.empty_like(F)
        Z = np.empty_like(F)
        alpha = np.zeros((m, ncol))
        beta = np.zeros((m, ncol))
        length = np.zeros(ncol, dtype=np.int64)
        for c in range(ncol):
            if live[c]:
                length[c] = m
        a = np.zeros(ncol)
        bb = np.zeros(ncol)
        for k in range(m):
            if has_im:
                _spmm_into(im_p, im_i, im_d, Q, Z)
            # W = H Q and a = Re sum_i conj(Q) W, in one pass
            _spmm_alpha(re_p, re_i, re_d, Q, W, Z, has_im, a)
            for c in range(ncol):
                alpha[k, c] = a[c]
            # W -= Q * a + Qp * beta[k];  b = ||W|| per column
            for c in range(ncol):
                bb[c] = 0.0
            bk = beta[k]
            for i in range(dim):
                for c in range(ncol):
                    tr = Q[i, c].real * a[c] + Qp[i, c].real * bk[c]
                    ti = Q[i, c].imag * a[c] + Qp[i, c].imag * bk[c]
                    wr = W[i, c].real - tr
                    wi = W[i, c].imag - ti
                    W[i, c] = complex(wr, wi)
                    bb[c] += wr * wr + wi * wi
            for c in range(ncol):
                bb[c] = np.sqrt(bb[c])
            if k + 1 == m:
                break
            any_live = False
            for c in range(ncol):
                if live[c] and bb[c] < tol:
                    length[c] = k + 1
                    live[c] = False
                any_live = any_live or live[c]
            if not any_live:
                break
            for c in range(ncol):
                beta[k + 1, c] = bb[c] if live[c] else 0.0
            # Qp, Q = Q, W / b   (zero for finished columns)
            Qp, Q, W = Q, Qp, W
            for i in range(dim):
                for c in range(ncol):
                    if live[c]:
                        scl = 1.0 / (bb[c] if bb[c] > 0 else 1.0)
                        Q[i, c] = complex(W[i, c].real * scl, W[i, c].imag * scl)
                    else:
                        Q[i, c] = 0.0
            # the old Qp buffer (now Q) was overwritten; W is free again
        return alpha, beta, length, nrm

    @_jit
    def _outer_add(out, q, y):
        """out += np.outer(q, y), element by element."""
        n, k = out.shape
        for i in range(n):
            for c in range(k):
                out[i, c] += q[i] * y[c]

if HAVE_NUMBA:
    @_jit
    def _resolvent_pass2(re_p, re_i, re_d, im_p, im_i, im_d, has_im, F, nrm, alpha, beta,
                         length, Y, out, perm):
        """Second pass of the block resolvent: regenerate each column's Lanczos vectors
        exactly as :func:`_multi_lanczos_core` made them and accumulate
        ``out[perm[i], c, :] += q_k[i, c] * Y[k, c, :]`` (``F`` and the vectors are in
        the permuted order, ``out`` in the original one)."""
        dim, ncol = F.shape
        nz = Y.shape[2]
        Q = np.zeros_like(F)
        for i in range(dim):
            for c in range(ncol):
                if length[c] > 0:
                    scl = 1.0 / nrm[c]
                    Q[i, c] = complex(F[i, c].real * scl, F[i, c].imag * scl)
        Qp = np.zeros_like(F)
        W = np.empty_like(F)
        Z = np.empty_like(F)
        kmax = 0
        for c in range(ncol):
            kmax = max(kmax, length[c])
        for k in range(kmax):
            for i in range(dim):
                r = perm[i]
                for c in range(ncol):
                    if k < length[c]:
                        q = Q[i, c]
                        for t in range(nz):
                            y = Y[k, c, t]
                            out[r, c, t] = complex(
                                out[r, c, t].real + (q.real * y.real - q.imag * y.imag),
                                out[r, c, t].imag + (q.real * y.imag + q.imag * y.real))
            if k + 1 == kmax:
                break
            _spmm_into(re_p, re_i, re_d, Q, W)
            if has_im:
                _spmm_add_imag(im_p, im_i, im_d, Q, W, Z)
            for i in range(dim):
                for c in range(ncol):
                    a = alpha[k, c]
                    bk = beta[k, c]
                    tr = Q[i, c].real * a + Qp[i, c].real * bk
                    ti = Q[i, c].imag * a + Qp[i, c].imag * bk
                    W[i, c] = complex(W[i, c].real - tr, W[i, c].imag - ti)
            Qp, Q, W = Q, Qp, W
            for i in range(dim):
                for c in range(ncol):
                    if k + 1 < length[c]:
                        scl = 1.0 / beta[k + 1, c]
                        Q[i, c] = complex(W[i, c].real * scl, W[i, c].imag * scl)
                    else:
                        Q[i, c] = 0.0
