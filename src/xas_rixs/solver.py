"""
Exact diagonalisation of the single-ion and Anderson impurity models.

:func:`solve_ion` diagonalises the initial Hamiltonian completely when its
dimension is at most ``max_dense_i`` (every single-ion case); above that --
an impurity model with bath shells -- the lowest states come from deflated
ARPACK, whole multiplets, as many as the temperature populates.  The intermediate
(core-hole) Hamiltonian is treated in one of two ways:

``'exact'``
    full diagonalisation; the transition operators are stored in the two
    eigenbases.
``'lanczos'``
    for intermediate spaces above ``max_dense``.  For every initial state and
    incident polarisation a Lanczos run on :math:`H_n` from
    :math:`T_\\epsilon|i\\rangle` gives Ritz energies :math:`\\theta_j` and
    vectors.  XAS is then :math:`\\sum_j |c_j|^2 \\delta(\\omega-\\theta_j+E_i)`
    -- identical to the continued fraction -- and the Kramers-Heisenberg
    amplitude uses the same Ritz states as its intermediate states.

Both paths hand the spectroscopy code the same thing: a list of intermediate
poles ``(theta, c)`` and, for RIXS, the emission matrix
:math:`\\langle f|T^\\dagger_{\\epsilon'}|\\theta_j\\rangle`.  When the
initial space is sparse there is no complete set of final states, and RIXS
runs a Krylov space of the initial Hamiltonian from every scattered vector
instead (see :func:`xas_rixs.rixs`).
"""

from __future__ import annotations

__all__ = ['IonSolution', 'solve_ion', 'lowest_states', 'thermal_states',
           'multi_lanczos', 'lanczos_resolvent', 'complete_lowest']

import os
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
import scipy.sparse.linalg as sla
import warnings

import edrixs

from . import _kernels
from .fock import four_fermion_sparse, two_fermion_sparse
from .lineshape import broaden
from .model import IonModel, build_hamiltonians
from .polarization import polarization_terms


def build_operator(H: dict, which: str) -> sp.csr_matrix:
    """The many-body Hamiltonian ``'i'`` (initial) or ``'n'`` (core hole)."""
    space = H['space_' + which]
    return (four_fermion_sparse(H['umat_' + which], space,
                                orbitals=H.get('umat_orbitals'))
            + two_fermion_sparse(H['emat_' + which], space, space)).tocsr()


def initial_digest(H: dict) -> str:
    """Fingerprint of the initial Hamiltonian of a :func:`build_hamiltonians` result.

    Two builds with the same digest (e.g. ``process='xas'`` and ``'xps'`` of one
    model) have the same initial Hamiltonian in the same Fock basis, so one set
    of initial eigenstates serves both.
    """
    import hashlib
    h = hashlib.sha1()
    for arr in (H['emat_i'], H['umat_i'], H['space_i'].states,
                np.asarray(H.get('umat_orbitals', ()))):
        a = np.ascontiguousarray(arr)
        h.update(str((a.dtype, a.shape)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def _use_gpu() -> bool:
    """Block Krylov kernels on the GPU (``XAS_RIXS_DEVICE=gpu``, needs CuPy)."""
    if os.environ.get('XAS_RIXS_DEVICE', 'cpu').lower() not in ('gpu', 'cuda'):
        return False
    from . import _gpu
    if not _gpu.HAVE_CUPY:
        raise RuntimeError('XAS_RIXS_DEVICE=gpu needs CuPy')
    return True


def _use_numba() -> bool:
    """Block Krylov kernels: numba on the CPU (``XAS_RIXS_NUMBA=0`` turns them off) or
    the GPU; otherwise the numpy loops."""
    return _use_gpu() or (_kernels.HAVE_NUMBA and os.environ.get('XAS_RIXS_NUMBA', '1') != '0')


def _real_split(H: sp.csr_matrix):
    """``(Re H, Im H or None)`` as real CSR matrices, cached on ``H``.

    Without a magnetic field the Hamiltonian is real in the EDRIXS basis
    (Coulomb, spin-orbit, cubic and tetragonal fields, hopping), and with one
    only the Zeeman terms of a field with a y component are imaginary.
    """
    split = getattr(H, '_xr_split', None)
    if split is None:
        if np.iscomplexobj(H.data):
            re = sp.csr_matrix((np.ascontiguousarray(H.data.real), H.indices, H.indptr),
                               shape=H.shape)
            im = None
            if np.any(H.data.imag):
                im = sp.csr_matrix((H.data.imag.copy(), H.indices.copy(), H.indptr.copy()),
                                   shape=H.shape)      # copies: eliminate_zeros works in place
                im.eliminate_zeros()
        else:
            re, im = H, None
        split = (re, im)
        H._xr_split = split
    return split


def hmul(H: sp.csr_matrix, X: np.ndarray) -> np.ndarray:
    """``H @ X`` for a complex vector or block ``X``.

    The real part of ``H`` multiplies the interleaved real and imaginary parts
    of ``X`` as one real block, so the matrix values are read as 8 bytes, not
    16.  For a real ``H`` every element is the same sum, in the same order, as
    the complex product: the result is bitwise identical.  An imaginary part
    (a field with a y component) is added from its own, much sparser, matrix.
    """
    re, im = _real_split(H)
    X = np.ascontiguousarray(X, dtype=complex)
    Xr = X.view(np.float64).reshape(X.shape[0], -1)
    Y = np.ascontiguousarray(re @ Xr).view(complex).reshape(X.shape)
    if im is not None:
        Y += 1j * np.ascontiguousarray(im @ Xr).view(complex).reshape(X.shape)
    return Y


def _hop(H: sp.csr_matrix) -> sla.LinearOperator:
    """``H`` as a LinearOperator that multiplies with :func:`hmul` (for ARPACK)."""
    return sla.LinearOperator(H.shape, dtype=complex, matvec=lambda x: hmul(H, x),
                              matmat=lambda x: hmul(H, x))


def _rayleigh_ritz(H, V):
    V, _ = la.qr(V, mode='economic')
    E, U = la.eigh(V.conj().T @ hmul(H, V))
    return E, V @ U


def _eigsh_sa(op, k: int, ncv: int, v0: np.ndarray, maxiter: int = 1000):
    """``eigsh(which='SA')`` that survives ARPACK non-convergence.

    ARPACK can stall when the k-th requested state sits inside a large
    degenerate level (e.g. a deflation pass whose window runs past a gap into
    a 15-fold multiplet of a metallic-bath Co³⁺ sample).  The iteration count
    is capped, and on a stall the converged pairs (the lowest ones) are
    returned; the caller's Rayleigh-Ritz and deflation passes use only states
    at or below what was already found, so the rest is not needed.  If
    nothing converged, it retries once with a doubled Krylov space and the
    ARPACK default iteration limit before raising.
    """
    n = op.shape[0]
    try:
        return sla.eigsh(op, k=k, which='SA', ncv=ncv, v0=v0, tol=1e-12, maxiter=maxiter)
    except sla.ArpackNoConvergence as ex:
        if len(ex.eigenvalues):
            return ex.eigenvalues, ex.eigenvectors
    ncv2 = int(min(n - 1, max(2 * ncv, 4 * k + 1)))
    try:
        return sla.eigsh(op, k=k, which='SA', ncv=ncv2, v0=v0, tol=1e-12)
    except sla.ArpackNoConvergence as ex:
        if len(ex.eigenvalues):
            return ex.eigenvalues, ex.eigenvectors
        raise RuntimeError(f'ARPACK found no converged eigenpair (k={k}, ncv={ncv2}, '
                           f'dim={n})') from None


def complete_lowest(H: sp.csr_matrix, k: int, tol: float = 1e-8, seed: int = 0):
    """Lowest ``k`` eigenpairs of a Hermitian sparse ``H``, with whole multiplets.

    ARPACK (a single-vector Krylov method) sees one vector of each degenerate
    eigenspace in exact arithmetic and finds the others only through
    round-off, so it can return 3 states of a quartet.  After the first run
    the found states are shifted far up and ARPACK is run again on that
    deflated operator; any eigenvalue it finds at or below the highest one
    already found is a missing partner and is added.  Repeats until none is
    left, then a Rayleigh-Ritz step on the whole set makes the vectors exactly
    orthonormal.  May return a few more than ``k`` states.
    """
    n = H.shape[0]
    rng = np.random.default_rng(seed)
    v0 = rng.standard_normal(n).astype(complex)
    ncv = int(min(n - 1, max(2 * k + 1, 40)))
    _, V = _eigsh_sa(_hop(H), k, ncv, v0)
    E, V = _rayleigh_ritz(H, V)
    scale = float(np.abs(E).max() + 1.0)
    for _ in range(32):
        shift = 10.0 * scale + 100.0
        Vc = V
        op = sla.LinearOperator((n, n), dtype=complex,
                                matvec=lambda x: hmul(H, x) + shift * (Vc @ (Vc.conj().T @ x)))
        kd = int(min(max(4, k // 2), n - V.shape[1] - 2))
        if kd < 1:
            break
        e2, v2 = _eigsh_sa(op, kd, int(min(n - 1, max(2 * kd + 1, 30))),
                           rng.standard_normal(n).astype(complex))
        new = e2 <= E[-1] + max(tol, 1e-9 * scale)
        if not new.any():
            break
        E, V = _rayleigh_ritz(H, np.hstack([V, v2[:, new]]))
    return E, V


def lowest_states(Hi: sp.csr_matrix, model: IonModel):
    """Eigenpairs of the initial Hamiltonian: all of them, or the lowest few.

    Dense up to ``model.max_dense_i`` (default 4000 for a single ion, 1000
    with a bath).  Above it, deflated ARPACK (:func:`complete_lowest`, which
    keeps degenerate multiplets whole) finds the lowest ``n_init`` states and doubles that number until the highest one
    found is thermally empty (population below ``p_tol``) or ``n_gs`` are
    covered.  Returns ``(E, V, complete)``.
    """
    dim = Hi.shape[0]
    max_dense_i = model.max_dense_i
    if max_dense_i is None:
        max_dense_i = 1000 if model.has_bath else 4000
    if dim <= max_dense_i:
        E, V = la.eigh(Hi.toarray())
        return E, V, True
    k = int(min(max(model.n_init, 2, (model.n_gs or 0) + 1), dim - 2))
    while True:
        E, V = complete_lowest(Hi, k)
        p = edrixs.boltz_dist(E, model.temperature)
        enough = (len(E) > model.n_gs) if model.n_gs is not None else \
            (p[-1] < model.p_tol)
        if enough or k >= dim - 2:
            return E, V, False
        k = int(min(2 * k, dim - 2))


def thermal_states(E: np.ndarray, model: IonModel):
    """Indices and normalised Boltzmann populations of the initial states used."""
    p_all = edrixs.boltz_dist(E, model.temperature)
    if model.n_gs is not None:
        gs = np.arange(min(int(model.n_gs), len(E)))
    else:
        gs = np.flatnonzero(p_all > model.p_tol)
        if len(gs) == 0:
            gs = np.array([0])
    return gs, p_all[gs] / p_all[gs].sum()


def reference_offset(e: np.ndarray, w: np.ndarray, gamma: float, ref: str) -> float:
    """Raw energy placed at zero by ``reference`` (peak, centroid, ...)."""
    if ref == 'raw':
        return 0.0
    if ref == 'centroid':
        return float(np.sum(e * w) / w.sum())
    if ref == 'first_pole':
        return float(e[w > 1e-4 * w.max()].min())
    if ref in ('peak', 'edge'):
        scan = np.linspace(e.min() - 5 * gamma, e.max() + 5 * gamma,
                           max(4000, int((e.max() - e.min()) / (0.02 * gamma))))
        k = int(np.argmax(broaden(e, w, scan, gamma)))
        # refine inside the grid cell, so that the zero does not depend on
        # the scan spacing (i.e. on the range of the poles)
        x0, step = scan[k], scan[1] - scan[0]
        for _ in range(2):
            fine = np.linspace(x0 - step, x0 + step, 201)
            y = broaden(e, w, fine, gamma)
            j = int(np.clip(np.argmax(y), 1, len(fine) - 2))
            x0, step = fine[j], fine[1] - fine[0]
        y0, y1, y2 = broaden(e, w, np.array([x0 - step, x0, x0 + step]), gamma)
        den = y0 - 2 * y1 + y2
        return float(x0 + (0.5 * step * (y0 - y2) / den if den < 0 else 0.0))
    raise ValueError(f"reference={ref!r}")


def multi_lanczos(H: sp.csr_matrix, F: np.ndarray, m: int, tol: float = 1e-10):
    """Independent Lanczos runs of ``H`` from every column of ``F`` at once.

    The columns share each sparse product (``H @ Q`` on a block), which is
    several times faster than separate runs.  No reorthogonalisation: the
    Ritz energies and their weights in the start vector converge the
    spectral function exactly as a continued fraction does.  Returns one
    ``(theta, weight)`` pair per column; ``weight`` sums to ``|F[:, j]|^2``.
    """
    dim, ncol = F.shape
    m = int(min(m, dim))
    if _use_numba():
        return _ritz_weights(*_lanczos_coefficients(H, F, m, tol))
    nrm = np.linalg.norm(F, axis=0)
    live = nrm > 1e-14
    Q = np.zeros_like(F)
    Q[:, live] = F[:, live] / nrm[live]
    Qp = np.zeros_like(F)
    alpha = np.zeros((m, ncol))
    beta = np.zeros((m, ncol))
    length = np.where(live, m, 0)
    for k in range(m):
        W = hmul(H, Q)
        a = np.real(np.einsum('ij,ij->j', Q.conj(), W))
        alpha[k] = a
        W -= Q * a + Qp * beta[k]
        b = np.linalg.norm(W, axis=0)
        if k + 1 == m:
            break
        stop = live & (b < tol)
        length[stop] = k + 1
        live &= ~stop
        if not live.any():
            break
        beta[k + 1] = np.where(live, b, 0.0)
        Qp = Q
        Q = np.where(live, W / np.where(b > 0, b, 1.0), 0.0)
    return _ritz_weights(alpha, beta, length, nrm)


def _banded(H: sp.csr_matrix):
    """``(perm, Re H, Im H or None)`` in reverse Cuthill-McKee order, cached on ``H``.

    The Krylov loops are limited by memory traffic, mostly the rows of the
    vector block gathered for every non-zero; with the non-zeros near the
    diagonal those rows are reused from cache.  The recursion is the same in
    any basis order, so only the rounding changes.
    """
    band = getattr(H, '_xr_band', None)
    if band is None:
        from scipy.sparse.csgraph import reverse_cuthill_mckee
        re, im = _real_split(H)
        perm = reverse_cuthill_mckee(re if im is None else (abs(re) + abs(im)).tocsr(),
                                     symmetric_mode=True)

        def permute(M):
            if M is None:
                return None
            P = M[perm][:, perm].tocsr()
            P.sort_indices()
            return P
        band = (perm, permute(re), permute(im))
        H._xr_band = band
    return band


def _lanczos_coefficients(H, F, m, tol):
    """``(alpha, beta, length, nrm)`` of independent Lanczos runs from every column of ``F``."""
    if _use_gpu():
        from . import _gpu
        return _gpu.lanczos_coefficients(H, F, m, tol, _banded)
    perm, re, im = _banded(H)
    has_im = im is not None
    im = im if has_im else re
    return _kernels._multi_lanczos_core(re.indptr, re.indices, re.data, im.indptr, im.indices,
                                        im.data, has_im, np.ascontiguousarray(F[perm], dtype=complex),
                                        m, tol)


def multi_ritz(H: sp.csr_matrix, F: np.ndarray, m: int, tol: float = 1e-10):
    """``(theta, c)`` per column of ``F``: Ritz energies and amplitudes ``|F_j| S_0``.

    The block form of the poles of :func:`_lanczos_ritz` (without a basis):
    one sparse product per step for all columns.
    """
    dim = F.shape[0]
    alpha, beta, length, nrm = _lanczos_coefficients(H, F, int(min(m, dim)), tol)
    out = []
    for j in range(F.shape[1]):
        n = int(length[j])
        if n == 0:
            out.append((np.zeros(0), np.zeros(0)))
            continue
        theta, S = la.eigh_tridiagonal(alpha[:n, j], beta[1:n, j])
        out.append((theta, nrm[j] * S[0]))
    return out


def multi_resolvent(H: sp.csr_matrix, B: np.ndarray, zs: np.ndarray, m: int,
                    tol: float = 1e-10) -> np.ndarray:
    """:func:`lanczos_resolvent` for every column of ``B`` at once.

    ``zs`` is ``(ncol, nz)``: column ``j`` is solved at ``zs[j]``.  Returns
    ``(dim, ncol, nz)``.  Without numba it loops over the columns.
    """
    zs = np.asarray(zs, dtype=complex)
    dim, ncol = B.shape
    if not _use_numba():
        return np.stack([lanczos_resolvent(H, B[:, j], zs[j], m, tol)
                         for j in range(ncol)], axis=1)
    m = int(min(m, dim))
    B = np.ascontiguousarray(B, dtype=complex)
    alpha, beta, length, nrm = _lanczos_coefficients(H, B, m, tol)
    Y = np.zeros((m, ncol, zs.shape[1]), dtype=complex)
    for j in range(ncol):
        used = int(length[j])
        if used == 0:
            continue
        rhs = np.zeros(used, dtype=complex)
        rhs[0] = nrm[j]
        for t, z in enumerate(zs[j]):
            ab = np.zeros((3, used), dtype=complex)
            ab[0, 1:] = -beta[1:used, j]
            ab[1] = z - alpha[:used, j]
            ab[2, :-1] = -beta[1:used, j]
            Y[:used, j, t] = la.solve_banded((1, 1), ab, rhs)
    if _use_gpu():
        from . import _gpu
        return _gpu.resolvent_pass2(H, B, nrm, alpha, beta, length, Y, _banded)
    out = np.zeros((dim, ncol, zs.shape[1]), dtype=complex)
    perm, re, im = _banded(H)
    has_im = im is not None
    im = im if has_im else re
    _kernels._resolvent_pass2(re.indptr, re.indices, re.data, im.indptr, im.indices, im.data,
                              has_im, np.ascontiguousarray(B[perm]), nrm, alpha, beta, length,
                              Y, out, perm.astype(np.int64))
    return out


def _ritz_weights(alpha, beta, length, nrm):
    """``(theta, weight)`` per column from the Lanczos coefficients."""
    out = []
    for j in range(alpha.shape[1]):
        n = int(length[j])
        if n == 0:
            out.append((np.zeros(0), np.zeros(0)))
            continue
        theta, S = la.eigh_tridiagonal(alpha[:n, j], beta[1:n, j])
        out.append((theta, nrm[j] ** 2 * np.abs(S[0]) ** 2))
    return out


def lanczos_resolvent(H: sp.csr_matrix, b: np.ndarray, zs: np.ndarray, m: int,
                      tol: float = 1e-10) -> np.ndarray:
    """``x(z) = (z - H)^{-1} b`` for many complex ``z`` from one Krylov space.

    Two-pass Lanczos: the first pass builds the tridiagonal matrix ``T`` and
    solves :math:`(z-T)y = |b|e_1` for every ``z``; the second regenerates the
    same Lanczos vectors and accumulates :math:`x(z)=\\sum_k q_k y_k(z)`.
    Two sparse products per step and no stored basis, so the cost is
    independent of the number of ``z`` and linear in ``m``.  Returns
    ``(dim, len(zs))``.
    """
    zs = np.atleast_1d(np.asarray(zs, dtype=complex))
    n = b.size
    m = int(min(m, n))
    nrm = np.linalg.norm(b)
    out = np.zeros((n, len(zs)), dtype=complex)
    if nrm < 1e-300:
        return out
    alpha, beta = np.zeros(m), np.zeros(m)
    q, q_prev = b / nrm, np.zeros(n, dtype=complex)
    used = m
    for k in range(m):
        w = hmul(H, q)
        alpha[k] = np.real(np.vdot(q, w))
        w = w - alpha[k] * q - (beta[k] * q_prev if k else 0.0)
        bk = np.linalg.norm(w)
        if k + 1 == m:
            break
        if bk < tol:
            used = k + 1
            break
        beta[k + 1] = bk
        q_prev, q = q, w / bk
    alpha, beta = alpha[:used], beta[:used]
    # (z - T) y = nrm e1, for every z: banded solves
    Y = np.zeros((used, len(zs)), dtype=complex)
    rhs = np.zeros(used, dtype=complex)
    rhs[0] = nrm
    for j, z in enumerate(zs):
        ab = np.zeros((3, used), dtype=complex)
        ab[0, 1:] = -beta[1:]
        ab[1] = z - alpha
        ab[2, :-1] = -beta[1:]
        Y[:, j] = la.solve_banded((1, 1), ab, rhs)
    # second pass: the same vectors again
    q, q_prev = b / nrm, np.zeros(n, dtype=complex)
    fused = _use_numba()
    for k in range(used):
        if fused:
            _kernels._outer_add(out, q, Y[k])
        else:
            out += np.outer(q, Y[k])
        if k + 1 == used:
            break
        w = hmul(H, q) - alpha[k] * q - (beta[k] * q_prev if k else 0.0)
        q_prev, q = q, w / beta[k + 1]
    return out


def _lanczos_ritz(H: sp.csr_matrix, v0: np.ndarray, nkryl: int,
                  keep_basis: bool, tol: float = 1e-10):
    """Ritz energies, first components and (optionally) Ritz vectors of ``H``.

    Lanczos from ``v0``.  With ``keep_basis`` the Krylov basis is fully
    reorthogonalised and stored, so that the Ritz *vectors* are meaningful;
    without it only three vectors are held and only the Ritz energies and
    their weights in ``v0`` -- which is all XAS needs -- are returned.
    """
    n = v0.size
    m = int(min(nkryl, n))
    nrm = np.linalg.norm(v0)
    Q = np.zeros((m, n), dtype=complex) if keep_basis else None
    alpha, beta = np.zeros(m), np.zeros(m)
    q, q_prev = v0 / nrm, np.zeros(n, dtype=complex)
    used = m
    for k in range(m):
        if keep_basis:
            Q[k] = q
        w = hmul(H, q)
        alpha[k] = np.real(np.vdot(q, w))
        w = w - alpha[k] * q - (beta[k] * q_prev if k else 0.0)
        if keep_basis:
            w -= (Q[:k + 1].conj() @ w) @ Q[:k + 1]
            w -= (Q[:k + 1].conj() @ w) @ Q[:k + 1]
        b = np.linalg.norm(w)
        if k + 1 == m:
            break
        if b < tol:
            used = k + 1
            break
        beta[k + 1] = b
        q_prev, q = q, w / b
    alpha, beta = alpha[:used], beta[:used]
    theta, S = la.eigh_tridiagonal(alpha, beta[1:])
    c = nrm * S[0]
    R = Q[:used].T @ S if keep_basis else None
    return theta, c, R


_ABS_BLOCK_COLS = 64       #: columns per block Lanczos run of the absorption poles


@dataclass
class IonSolution:
    """A solved ion: eigenstates and transition operators.

    Hand it to :func:`xas_rixs.xas` and :func:`xas_rixs.rixs` (or use the
    :meth:`xas` / :meth:`rixs` shortcuts) for spectra in any polarisation and
    geometry without re-diagonalising.

    Energies: ``E_i`` are absolute eigenvalues of the initial Hamiltonian.
    Photon energies on the user-facing axis relate to raw excitation energies
    :math:`E_n - E_i` through :meth:`to_raw` / :meth:`from_raw`, as fixed by
    ``model.reference`` and ``model.shift``.
    """
    model: IonModel
    info: dict
    E_i: np.ndarray                 #: initial eigenvalues (eV): all, or the lowest
    V_i: np.ndarray                 #: initial eigenvectors, Fock basis
    gs: np.ndarray                  #: indices of the thermally populated states
    p: np.ndarray                   #: their Boltzmann populations
    method: str                     #: 'exact' or 'lanczos'
    E_n: Optional[np.ndarray] = None     #: intermediate eigenvalues (exact)
    T: Optional[np.ndarray] = None
    #: (npol, dim_n, dim_i) transition operators in the eigenbases (exact)
    H_n: Optional[sp.csr_matrix] = field(default=None, repr=False)
    trans: Optional[list] = field(default=None, repr=False)
    complete_i: bool = True
    #: ``E_i`` / ``V_i`` hold every initial state (dense); otherwise only the
    #: lowest few, and RIXS uses Krylov final states from ``H_i``
    H_i: Optional[sp.csr_matrix] = field(default=None, repr=False)
    V_n: Optional[np.ndarray] = field(default=None, repr=False)
    #: intermediate eigenvectors (kept only for an exact intermediate state
    #: with an incomplete initial set)
    space_i: object = field(default=None, repr=False)
    space_n: object = field(default=None, repr=False)
    offset: float = 0.0             #: raw energy placed at zero of the axis
    axis_origin: float = 0.0        #: tabulated edge energy if reference='edge'
    _cache: dict = field(default_factory=dict, repr=False)

    # ---- energy axis -----------------------------------------------------
    def to_raw(self, omega):
        """Photon energy on the result axis -> raw :math:`E_n - E_i`."""
        return np.asarray(omega, dtype=float) - self.model.shift - self.axis_origin \
            + self.offset

    def from_raw(self, e):
        return np.asarray(e, dtype=float) + self.model.shift + self.axis_origin \
            - self.offset

    @property
    def gamma_c(self) -> float:
        """Default core-hole Lorentzian HWHM (eV)."""
        g = self.model.gamma_c
        return float(min(self.info['par']['gamma_c'])) if g is None else float(g)

    @property
    def npol(self) -> int:
        return self.info['npol']

    # ---- intermediate-state poles ----------------------------------------
    def prefetch_absorption(self, pairs):
        """Compute the (Lanczos) absorption poles of many ``(g, vec)`` pairs at once.

        One block Lanczos run (:func:`multi_ritz`) instead of one run per pair;
        :meth:`absorption_poles` then finds them in its cache.  A no-op for an
        exact intermediate state or without numba.
        """
        if self.method == 'exact' or not _use_numba():
            return
        todo, cols = [], []
        for g, vec in pairs:
            key = ('abs', int(g), np.round(vec, 12).tobytes(), False)
            if key in self._cache or any(k == key for k, _ in todo):
                continue
            b = sum(vec[k] * (self.trans[k] @ self.V_i[:, g]) for k in range(self.npol))
            if np.linalg.norm(b) < 1e-14:
                continue
            todo.append((key, b))
        for k0 in range(0, len(todo), _ABS_BLOCK_COLS):
            part = todo[k0:k0 + _ABS_BLOCK_COLS]
            res = multi_ritz(self.H_n, np.column_stack([b for _, b in part]), self.model.n_kryl)
            for (key, _), (theta, c) in zip(part, res):
                self._cache[key] = (theta, c, None)

    def absorption_poles(self, g: int, vec: np.ndarray, keep_basis: bool = False):
        """``(theta, c, R)`` for absorption from initial state ``g``.

        ``theta`` are intermediate energies and ``c`` the amplitudes
        :math:`\\langle n|\\epsilon\\cdot T|g\\rangle`; ``R`` holds the Ritz
        vectors in the Fock basis (``None`` for the exact eigenbasis, or when
        ``keep_basis`` is false).
        """
        key = ('abs', int(g), np.round(vec, 12).tobytes(), keep_basis)
        if key in self._cache:
            return self._cache[key]
        if self.method == 'exact':
            c = np.tensordot(vec, self.T[:, :, g], axes=(0, 0))
            out = (self.E_n, c, self.V_n if keep_basis else None)
        else:
            b = sum(vec[k] * (self.trans[k] @ self.V_i[:, g]) for k in range(self.npol))
            if np.linalg.norm(b) < 1e-14:
                out = (np.zeros(0), np.zeros(0, dtype=complex),
                       np.zeros((self.H_n.shape[0], 0), dtype=complex) if keep_basis else None)
            else:
                out = _lanczos_ritz(self.H_n, b, self.model.n_kryl, keep_basis)
        self._cache[key] = out
        return out

    def emission_matrix(self, vec: np.ndarray, R: Optional[np.ndarray]) -> np.ndarray:
        """:math:`\\langle f|(\\epsilon'\\cdot T)^\\dagger|n\\rangle`, shape (dim_i, m).

        Rows are initial-Hamiltonian eigenstates ``f``; columns the
        intermediate states of :meth:`absorption_poles` (``R`` from it).
        """
        if self.method == 'exact':
            key = ('emi', np.round(vec, 12).tobytes())
            if key not in self._cache:
                self._cache[key] = np.tensordot(vec, self.T, axes=(0, 0)).conj().T
            return self._cache[key]
        A = sum(vec[k] * self.trans[k] for k in range(self.npol))
        return self.V_i.conj().T @ (A.conj().T @ R)

    # ---- shortcuts ---------------------------------------------------------
    def xas(self, omega=None, **kw):
        """Shortcut for :func:`xas_rixs.xas`."""
        from .spectra import xas
        return xas(self, omega, **kw)

    def rixs(self, ominc, eloss=None, **kw):
        """Shortcut for :func:`xas_rixs.rixs`."""
        from .spectra import rixs
        return rixs(self, ominc, eloss, **kw)

    def describe(self) -> str:
        return self.model.describe()


def solve_ion(model: IonModel, verbose: bool = True,
              intermediate: bool = True) -> IonSolution:
    """Diagonalise the initial and intermediate Hamiltonians of ``model``.

    ``intermediate=False`` stops after the initial state: enough for
    :func:`xas_rixs.ground_state_labels` and much cheaper, but no spectra.
    """
    t0 = time.time()
    if verbose:
        print(f"[xas_rixs] {model.describe()}")
    H = build_hamiltonians(model, verbose=verbose, process='xas')
    info = H['info']
    space_i, space_n = H['space_i'], H['space_n']

    # ---- initial state: dense, or the lowest states by deflated ARPACK ------------
    Hi = build_operator(H, 'i')
    E_i, V_i, complete = lowest_states(Hi, model)
    info['initial_digest'] = initial_digest(H)
    gs, p = thermal_states(E_i, model)
    if not complete and model.n_gs is None and len(gs) == len(E_i):
        warnings.warn("every initial state found is thermally populated; the "
                      "manifold may be truncated -- raise n_init")
    nv = space_i.occupation(info['v_mask'])
    nd_th = float(sum(pg * np.sum(np.abs(V_i[:, g]) ** 2 * nv) for g, pg in zip(gs, p)))
    info['E0'] = float(E_i[0])
    info['gs_degeneracy'] = int(np.sum(np.abs(E_i - E_i[0]) < 1e-6))
    info['n_initial_states'] = int(len(gs))
    info['populations'] = p.tolist()
    info['n_d'] = nd_th
    info['n_holes'] = float(info['norb_v'] - nd_th) if model.has_bath else \
        int(info['norb_v'] - nv[0])
    info['initial_solver'] = 'dense' if complete else f'sparse ({len(E_i)} states)'

    if not intermediate:
        info['method'] = None
        info['t_solve'] = time.time() - t0
        return IonSolution(model=model, info=info, E_i=E_i, V_i=V_i, gs=gs, p=p,
                           method='none', complete_i=complete,
                           H_i=None if complete else Hi, space_i=space_i,
                           space_n=space_n)

    # ---- intermediate state ----------------------------------------------
    method = model.method.strip().lower()
    if method == 'auto':
        method = 'exact' if (len(space_n) <= model.dense_limit and complete) else 'lanczos'
    if method not in ('exact', 'lanczos'):
        raise ValueError(f"method={model.method!r}")
    Hn = build_operator(H, 'n')
    info['method'] = method
    info['nnz_Hn'] = int(Hn.nnz)
    info['nnz_Hi'] = int(Hi.nnz)
    if verbose:
        print(f"  H_i: {Hi.shape[0]} states ({info['initial_solver']}), "
              f"H_n: {Hn.shape[0]} x {Hn.shape[0]}, {Hn.nnz} non-zeros, "
              f"method={method}")
    sol = IonSolution(model=model, info=info, E_i=E_i, V_i=V_i, gs=gs, p=p,
                      method=method, complete_i=complete,
                      H_i=None if complete else Hi, space_i=space_i, space_n=space_n)
    if method == 'exact':
        E_n, V_n = la.eigh(Hn.toarray())
        sol.E_n = E_n
        sol.T = np.array([V_n.conj().T @ (t @ V_i) for t in H['trans']])
        if not complete:
            sol.V_n, sol.trans = V_n, H['trans']
    else:
        sol.H_n, sol.trans = Hn, H['trans']

    # ---- isotropic XAS: sum rule and the energy reference ------------------
    gamma = sol.gamma_c
    sol.prefetch_absorption([(g, vec) for g in gs
                             for vec, _ in polarization_terms('isotropic', 0.0, npol=sol.npol)])
    e_all, w_all = [], []
    for g, pg in zip(gs, p):
        for vec, wt in polarization_terms('isotropic', 0.0, npol=sol.npol):
            theta, c, _ = sol.absorption_poles(g, vec)
            e_all.append(theta - E_i[g])
            w_all.append(pg * wt * np.abs(c) ** 2)
    e_all, w_all = np.concatenate(e_all), np.concatenate(w_all)
    keep = w_all > 1e-10 * w_all.max()
    e_all, w_all = e_all[keep], w_all[keep]
    info['xas_sum_iso'] = float(w_all.sum())
    info['centroid_raw'] = float(np.sum(e_all * w_all) / w_all.sum())

    ref = model.reference.strip().lower()
    offset = reference_offset(e_all, w_all, gamma, ref)
    sol.offset = offset
    sol.axis_origin = float(min(info['par']['edge_ene'])) if ref == 'edge' else 0.0
    info['reference'] = ref
    info['offset'] = offset
    info['axis_origin'] = sol.axis_origin
    info['t_solve'] = time.time() - t0
    if verbose:
        print(f"  isotropic XAS weight = {info['xas_sum_iso']:.6f} "
              f"({info['n_holes']:.4g} holes), {len(gs)} initial state(s), "
              f"done in {info['t_solve']:.1f} s")
    return sol
