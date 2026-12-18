"""
Core-level photoemission (XPS) of the single-ion and Anderson impurity models.

The same :class:`~xas_rixs.IonModel` that drives XAS and RIXS gives the XPS
spectrum

.. math::  I(E_B) = \\sum_i p_i \\sum_{a\\in\\mathrm{core}} \\sum_f
           |\\langle f|c_a|i\\rangle|^2\\, L_{\\Gamma}(E_B - E_f + E_i),

with final states :math:`v^{n}\\underline{c}` (one core electron removed, the
valence count unchanged) -- a different core-hole configuration from the
XAS intermediate state :math:`v^{n+1}\\underline{c}`, so its Slater integrals
are read from the :math:`v^n\\underline{c}` row of the tables.  The impurity
model gives the charge-transfer satellites (well and poorly screened final
states).  The total weight is the number of core electrons, exactly.

The binding-energy axis is relative (``reference``, ``shift``), like XAS.
"""

from __future__ import annotations

__all__ = ['XPSResult', 'xps']

import time
import warnings
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import scipy.linalg as la

from .lineshape import broaden, gamma_at
from .model import IonModel, build_hamiltonians
from .solver import (build_operator, initial_digest, lowest_states, multi_lanczos,
                     reference_offset, thermal_states)


@dataclass
class XPSResult:
    """Output of :func:`xps`."""
    omega: np.ndarray            #: binding energy (eV), relative axis
    intensity: np.ndarray        #: broadened spectrum
    poles: np.ndarray            #: (n, 2) array of (binding energy, weight)
    model: IonModel
    info: dict
    pole_config: Optional[np.ndarray] = field(default=None, repr=False)
    #: (n, n_config) fraction of each pole on each impurity occupancy
    #: (``info['configurations']``); exact final states only

    @property
    def label(self) -> str:
        return self.info['label']

    def by_configuration(self, grid=None, gamma_c=None, gauss_fwhm: float = 0.0):
        """``{n_d: spectrum}`` split by the impurity occupancy of the final state."""
        if self.pole_config is None:
            raise ValueError("configuration-resolved spectra need exact final "
                             "states (method='exact')")
        grid = self.omega if grid is None else np.asarray(grid, float)
        g = self.info['gamma_c'] if gamma_c is None else gamma_c
        gam = gamma_at(g, self.poles[:, 0]) if np.ndim(g) else float(g)
        return {n: broaden(self.poles[:, 0], self.poles[:, 1] * self.pole_config[:, k],
                           grid, gam, gauss_fwhm) / self.info['norm']
                for k, n in enumerate(self.info['configurations'])}

    def save(self, prefix=None, outdir='.'):
        from .spectra import save_result
        return save_result(self, prefix=prefix, outdir=outdir)


def xps(model: IonModel, omega=None, *, gamma_c=None, gauss_fwhm: float = 0.0,
        n_points: int = 2000, normalize: bool = False,
        verbose: bool = False, initial=None) -> XPSResult:
    """Core-level photoemission of ``model`` at the core level ``model.edge``.

    ``edge`` names the core level as for XAS (``'L23'`` = 2p, ``'M1'`` = 3s,
    ``'M23'`` = 3p, ``'K'`` = 1s, ...).  ``gamma_c`` is a Lorentzian HWHM or
    ``[[energy, gamma], ...]`` breakpoints on the binding-energy axis (the
    2p(1/2) line is broader than 2p(3/2)); default: the tabulated width.
    ``model.method`` picks exact final states (dense, with a configuration
    decomposition) or Ritz poles from a Krylov space (``n_kryl``).

    ``initial`` is an optional :class:`~xas_rixs.IonSolution` of the same
    model; its initial eigenstates are reused when its initial Hamiltonian is
    identical to this one (same :func:`~xas_rixs.solver.initial_digest`),
    which saves the second ground-state solve.
    """
    t0 = time.time()
    if verbose:
        print(f"[xas_rixs] XPS  {model.describe()}")
    H = build_hamiltonians(model, verbose=verbose, process='xps')
    info = H['info']
    space_i, space_f = H['space_i'], H['space_n']
    mask = info['v_mask']

    if initial is not None and initial.info.get('initial_digest') == initial_digest(H):
        E_i, V_i, complete = initial.E_i, initial.V_i, initial.complete_i
    else:
        Hi = build_operator(H, 'i')
        E_i, V_i, complete = lowest_states(Hi, model)
    gs, p = thermal_states(E_i, model)
    nd_i = space_i.occupation(mask)
    configs = [int(k) for k in np.unique(np.concatenate(
        [nd_i, H['space_n'].occupation(mask)]))]
    info['configurations'] = configs
    info['E0'] = float(E_i[0])
    info['n_initial_states'] = int(len(gs))
    info['populations'] = p.tolist()
    prob = sum(pg * np.abs(V_i[:, g]) ** 2 for g, pg in zip(gs, p))
    info['n_d'] = float(np.sum(prob * nd_i))
    info['gs_config'] = {int(k): float(prob[nd_i == k].sum()) for k in configs}

    # ---- c_a |g> for every core spin-orbital -----------------------------
    vecs = []
    for g, pg in zip(gs, p):
        for C in H['trans']:
            v = C @ V_i[:, g]
            n2 = float(np.real(np.vdot(v, v)))
            if n2 > 1e-14:
                vecs.append((pg, float(E_i[g]), v))
    info['sum_weights'] = float(sum(pg * np.real(np.vdot(v, v)) for pg, _, v in vecs))
    info['sum_weights_exact'] = float(info['c_norb'])

    Hf = build_operator(H, 'n')
    method = model.method.strip().lower()
    if method == 'auto':
        method = 'exact' if len(space_f) <= model.dense_limit else 'lanczos'
    info['method'] = method
    info['nnz_Hf'] = int(Hf.nnz)
    pe, pw, pc = [], [], []
    if method == 'exact':
        Ef, Vf = la.eigh(Hf.toarray())
        nd_f = space_f.occupation(mask)
        conf_f = np.column_stack([(np.abs(Vf[nd_f == k]) ** 2).sum(axis=0)
                                  for k in configs])
        for pg, eg, v in vecs:
            w = pg * np.abs(Vf.conj().T @ v) ** 2
            m = w > 1e-12 * max(w.max(), 1e-300)
            pe.append(Ef[m] - eg)
            pw.append(w[m])
            pc.append(conf_f[m])
    elif method == 'lanczos':
        # every c_a|g> at once: one block product per Lanczos step
        F = np.column_stack([v for _, _, v in vecs])
        for (pg, eg, _), (theta, w) in zip(vecs, multi_lanczos(Hf, F, model.n_kryl)):
            pe.append(theta - eg)
            pw.append(pg * w)
    else:
        raise ValueError(f"method={model.method!r}")
    pe, pw = np.concatenate(pe), np.concatenate(pw)
    order = np.argsort(pe)
    pe, pw = pe[order], pw[order]
    pole_config = np.concatenate(pc)[order] if pc else None

    gamma_spec = model.gamma_c if gamma_c is None else gamma_c
    if gamma_spec is None:
        gamma_spec = float(min(info['par']['gamma_c']))
    gamma0 = float(gamma_spec) if np.ndim(gamma_spec) == 0 else \
        float(np.atleast_2d(gamma_spec)[0, 1])
    ref = model.reference.strip().lower()
    offset = reference_offset(pe, pw, gamma0, ref)
    axis_origin = float(min(info['par']['edge_ene'])) if ref == 'edge' else 0.0
    e = pe - offset + model.shift + axis_origin
    poles = np.column_stack([e, pw])
    if omega is None:
        omega = np.linspace(e[pw > 1e-6 * pw.max()].min() - 5.0,
                            e[pw > 1e-6 * pw.max()].max() + 5.0, n_points)
    omega = np.asarray(omega, dtype=float)
    gam = gamma_at(gamma_spec, e) if np.ndim(gamma_spec) else float(gamma_spec)
    intensity = broaden(e, pw, omega, gam, gauss_fwhm)
    info.update(label=f"{info['label']}_XPS", reference=ref, offset=offset,
                axis_origin=axis_origin, centroid_raw=float(np.sum(pe * pw) / pw.sum()),
                gamma_c=np.asarray(gamma_spec).tolist(), gauss_fwhm=gauss_fwhm,
                norm=1.0, initial_solver='dense' if complete else 'sparse',
                t_total=time.time() - t0)
    if normalize and intensity.max() > 0:
        info['norm'] = float(intensity.max())
        intensity = intensity / info['norm']
    if verbose:
        print(f"  weight {info['sum_weights']:.6f} (exact {info['c_norb']}), "
              f"<n_d> = {info['n_d']:.3f}, {method}, {info['t_total']:.1f} s")
    if abs(info['sum_weights'] - info['c_norb']) > 1e-6 * info['c_norb']:
        warnings.warn(f"XPS weight {info['sum_weights']:.6f} differs from the "
                      f"number of core electrons {info['c_norb']}")
    return XPSResult(omega=omega, intensity=intensity, poles=poles, model=model,
                     info=info, pole_config=pole_config)
