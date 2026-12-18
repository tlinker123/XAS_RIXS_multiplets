#!/usr/bin/env python
"""
The fast paths agree with the reference numpy code.

* :func:`xas_rixs.solver.hmul` (real part of H on the interleaved block) is
  bitwise equal to the complex CSR product for a real H, and equal to
  rounding with a field;
* the block kernels (numba, and CuPy when a GPU is present) reproduce the
  numpy Lanczos runs, resolvents and the XAS / RIXS / XPS spectra of a
  sparse NiO impurity model to rounding (small spaces, where the Krylov runs
  are converged, so rounding is not amplified);
* ``xps(initial=ion)`` gives the same result as a fresh ground-state solve.

Run with ``pytest tests/test_fast_paths.py -s`` to see every check.
"""
import warnings

import numpy as np
import pytest

import xas_rixs as xr
from xas_rixs import _kernels, solver
from xas_rixs.solver import build_operator, hmul

_FAILURES = []

NIO = dict(atom='Ni', valence=2, edge='L23', ten_dq=0.56, nbath=1, delta=4.7,
           U_dd=7.3, U_dc=8.5, v_eg=2.06, v_t2g=1.21, ten_dq_bath=1.44,
           temperature=10)
# sparse initial states and Lanczos intermediate states, so every Krylov path runs
SPARSE = dict(NIO, max_dense_i=50, n_init=4, max_dense=100)


def check(name, ok, detail=''):
    print(f"  [{'ok ' if ok else 'FAIL'}] {name}" + (f"   {detail}" if detail else ''))
    if not ok:
        _FAILURES.append(f"{name}   {detail}".rstrip())


@pytest.fixture(autouse=True)
def _report_checks():
    _FAILURES.clear()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        yield
    if _FAILURES:
        pytest.fail(f"{len(_FAILURES)} check(s) failed:\n  " + "\n  ".join(_FAILURES))


def _rel(a, b):
    return float(np.abs(a - b).max() / max(np.abs(a).max(), 1e-300))


def _spectra(model):
    ion = xr.solve_ion(model, verbose=False)
    grid = np.linspace(-5, 25, 600)
    out = dict(xas=xr.xas(ion, grid, pol='LH', thin=np.radians(30)).intensity,
               rixs=xr.rixs(ion, [0.0, 1.5, 6.0], np.linspace(-0.5, 10, 500), pol_in='LV',
                            pol_out='unpolarized', thin=np.radians(20),
                            thout=np.radians(110), gamma_f=0.1).intensity,
               xps=xr.xps(model, np.linspace(-6, 28, 341)).intensity)
    return ion, out


def test_hmul_bitwise_for_real_hamiltonian():
    rng = np.random.default_rng(0)
    for field in ((0, 0, 0), (0.01, 0.02, 0.03)):
        H = xr.build_hamiltonians(xr.IonModel(**NIO, ext_B=field), process='xas')
        for which in 'in':
            A = build_operator(H, which)
            for shape in ((A.shape[0],), (A.shape[0], 5)):
                X = rng.normal(size=shape) + 1j * rng.normal(size=shape)
                ref, new = A @ X, hmul(A, X)
                if not any(field):
                    check(f"hmul bitwise, H_{which}, block {shape[1:] or 1}",
                          np.array_equal(ref, new))
                else:
                    check(f"hmul with a field, H_{which}, block {shape[1:] or 1}",
                          _rel(ref, new) < 1e-14, f"{_rel(ref, new):.1e}")


def test_block_resolvent_matches_single():
    H = build_operator(xr.build_hamiltonians(xr.IonModel(**NIO), process='xas'), 'n')
    rng = np.random.default_rng(1)
    B = rng.normal(size=(H.shape[0], 3)) + 1j * rng.normal(size=(H.shape[0], 3))
    zs = np.array([np.linspace(-2, 8, 7) + 0.3j + s for s in (0.0, 0.5, 1.0)])
    X = solver.multi_resolvent(H, B, zs, 80)
    for j in range(3):
        d = _rel(solver.lanczos_resolvent(H, B[:, j], zs[j], 80), X[:, j, :])
        check(f"block resolvent column {j}", d < 1e-10, f"{d:.1e}")


@pytest.mark.skipif(not _kernels.HAVE_NUMBA, reason="numba not installed")
def test_numba_paths_match_numpy(monkeypatch):
    monkeypatch.setenv('XAS_RIXS_NUMBA', '0')
    ion0, ref = _spectra(xr.IonModel(**SPARSE))
    monkeypatch.setenv('XAS_RIXS_NUMBA', '1')
    ion1, new = _spectra(xr.IonModel(**SPARSE))
    check("sparse ground state and Lanczos intermediate states used",
          not ion1.complete_i and ion1.method == 'lanczos',
          f"{ion1.info['initial_solver']}, {ion1.method}")
    for k in ref:
        d = _rel(ref[k], new[k])
        check(f"{k}: numba block kernels vs numpy", d < 1e-8, f"{d:.1e}")


def test_xps_reuses_initial_states():
    model = xr.IonModel(**SPARSE)
    ion = xr.solve_ion(model, verbose=False)
    grid = np.linspace(-6, 28, 341)
    a = xr.xps(model, grid).intensity
    b = xr.xps(model, grid, initial=ion).intensity
    check("xps(initial=ion) equals a fresh solve", np.array_equal(a, b), f"{_rel(a, b):.1e}")
    other = xr.solve_ion(xr.IonModel(**dict(SPARSE, delta=3.0)), verbose=False)
    c = xr.xps(model, grid, initial=other).intensity
    check("a different initial Hamiltonian is not reused", np.array_equal(a, c))


def _gpu_available():
    try:
        import cupy
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


@pytest.mark.skipif(not _gpu_available(), reason="no CuPy / GPU")
def test_gpu_paths_match_numpy(monkeypatch):
    monkeypatch.setenv('XAS_RIXS_NUMBA', '0')
    _, ref = _spectra(xr.IonModel(**SPARSE))
    monkeypatch.setenv('XAS_RIXS_DEVICE', 'gpu')
    _, new = _spectra(xr.IonModel(**SPARSE))
    for k in ref:
        d = _rel(ref[k], new[k])
        check(f"{k}: GPU block kernels vs numpy", d < 1e-8, f"{d:.1e}")
