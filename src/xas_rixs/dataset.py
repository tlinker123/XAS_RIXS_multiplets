"""
Large-scale generation of labelled spectra: priors, one sample, sharded runs.

A **dataset spec** says which ions to cover, how to draw the Hamiltonian
parameters :math:`\\theta` (``priors``), which model fields are fixed, and
which observables to compute on which fixed grids.  :func:`simulate` turns
one :math:`\\theta` into a dict of arrays (spectra, sticks, labels);
:func:`generate` draws :math:`\\theta` reproducibly, runs :func:`simulate` in
worker processes and writes ``shard_#####.npz`` files that can be resumed and
read back with :func:`load_dataset`.

>>> spec = default_spec(ions=[('Ni', 2), ('Co', 2)])               # doctest: +SKIP
>>> generate(spec, n=1000, out_dir='data/aim_run1', n_workers=12)   # doctest: +SKIP
>>> data = load_dataset('data/aim_run1')                            # doctest: +SKIP

Parameters in ``priors``
------------------------
Each entry is ``('uniform', lo, hi)``, ``('loguniform', lo, hi)``,
``('choice', [..])`` or a constant.  Names are :class:`~xas_rixs.IonModel`
fields (``delta``, ``U_dd``, ``v_eg``, ``ten_dq``, ``scale_dd``, ...) plus
three derived ones:

``dQ``
    sets ``U_dc = U_dd + dQ`` (the core-hole potential is 1-2 eV above U in
    every published set);
``r_t2g``
    sets ``v_t2g = r_t2g * v_eg`` (0.5 in the Kotani school, ~0.58 for
    :math:`V_{t2g} = 2pd\\pi`, :math:`V_{eg} = -\\sqrt3 pd\\sigma` with
    :math:`pd\\pi/pd\\sigma \\approx -0.46`);
``scale``
    sets ``scale_dd = scale_dc``;
``band_width``
    replaces the single ligand level by a semi-elliptic band of this width
    (eV), centred on the same level, split into ``fixed['n_band']`` shells
    (default 4) with the same total hopping (:func:`~xas_rixs.band_shells`);
    0 is the single level.  Charge-transfer RIXS needs it (NiO: see
    docs/aim_validation.md section 8); XAS barely changes.

``ion_priors`` overrides entries per ``'Ni2'``-style key (e.g. the larger
hopping and 10Dq of Ti4+).

General baths (mixed topologies)
--------------------------------
With ``spec['bath_types']`` (``{name: weight}``) every sample first draws a
bath topology, stored as the string ``theta['bath_type']`` (and as a label):

``'ligand'``
    one filled ligand band (``band_width``, ``n_shells`` shells; a single
    level below 0.05 eV) -- oxides, halides, chalcogenides, nitrides;
``'two_ligand'``
    two filled ligand groups (mixed-ligand or apical/in-plane sites): the
    second sits ``ddelta2`` higher in charge-transfer energy, with hopping
    ``v2_scale`` times the first and its own ``band_width2``;
``'donor_acceptor'``
    a filled sigma-donor band plus an empty pi* shell (back-bonding: CN,
    CO, bipyridine-type ligands): ``delta_acc`` =
    :math:`E(d^{n-1}\bar\pi)-E(d^n)`, t2g hopping ``v_acc`` and e_g
    hopping ``r_acc_eg * v_acc``;
``'metal'``
    a band split at the Fermi level (``fermi_frac`` of it below
    :math:`E_F`): ``n_filled`` filled and ``n_empty`` empty shells.

``spec['bath_priors'][type]`` adds priors per topology,
``spec['bath_layout'][type]`` sets the shell counts and the truncation.
For the ligand topologies a ligand class is drawn from ``spec['ligands']``
(``{name: dict(weight, delta_shift, priors)}``; stored as
``theta['ligand']``): it shifts the sampled ``delta`` and may override
priors (e.g. a narrower fluoride band).  Order of precedence: ``priors`` <
``ion_priors`` < ``bath_priors[type]`` < ligand ``priors``.  The default
classes and their Delta shifts follow the electronegativity trend of the
Zaanen-Sawatzky-Allen picture (F > O > N, Cl > Br > S > I, Se > Te) and are
provisional.

Observables
-----------
``'xas'``: ``edge``, ``omega`` (grid on the ``reference`` axis), ``pols``,
``gamma_c``, ``gauss_fwhm``.  ``'rixs'``: ``edge``, ``ominc``, ``eloss``,
``pol_in``, ``pol_out``, ``thin``, ``thout``, ``gamma_c``, ``gamma_f``,
``gauss_fwhm``.  ``'xps'``: ``edge``, ``omega``, ``gamma_c``, ``gauss_fwhm``.
Every observable is stored broadened on its grid; with ``sticks=True`` also
its pole list (padded to ``max_sticks``) so other broadenings can be applied
later.  The RIXS core-hole width cannot be changed afterwards (it sits in the
Kramers-Heisenberg denominator), so sample it if it matters.
"""

from __future__ import annotations

__all__ = ['default_spec', 'draw_theta', 'model_from_theta', 'simulate', 'theta_names',
           'BATH_TYPES', 'DEFAULT_BATH_PRIORS', 'DEFAULT_BATH_LAYOUT', 'DEFAULT_LIGANDS',
           'generate', 'load_dataset', 'DEFAULT_PRIORS', 'DEFAULT_ION_PRIORS',
           'LABEL_KEYS']

import json
import os
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from typing import Optional

import numpy as np

#: default priors for one ligand shell (3d oxides / halides), eV.  Ranges
#: span the published impurity-model fits of 3d oxides (Delta from about -3
#: for Cu3+/Ni3+ to 9 for MnO; U 4-9; Q - U 0.5-2.5; V_eg 1.5-3.5; see
#: docs/aim_validation.md for the sources).
DEFAULT_PRIORS = {
    'delta': ('uniform', -2.0, 9.0),
    'U_dd': ('uniform', 4.0, 9.0),
    'dQ': ('uniform', 0.5, 2.5),
    'v_eg': ('uniform', 1.2, 3.5),
    'r_t2g': ('uniform', 0.45, 0.65),
    'ten_dq': ('uniform', 0.2, 1.8),
    'ten_dq_bath': ('uniform', 0.0, 2.0),
    'scale': ('uniform', 0.6, 1.0),
    'temperature': 300.0,
}

#: per-ion overrides (ions with large covalency or splitting)
DEFAULT_ION_PRIORS = {
    'Ti4': {'v_eg': ('uniform', 2.5, 4.5), 'ten_dq': ('uniform', 1.0, 2.5)},
    'V5': {'v_eg': ('uniform', 2.5, 4.5), 'ten_dq': ('uniform', 1.0, 2.5)},
    'Cu3': {'delta': ('uniform', -4.0, 3.0)},
    'Ni3': {'delta': ('uniform', -3.0, 4.0)},
    'Fe4': {'delta': ('uniform', -4.0, 3.0)},
    'Co4': {'delta': ('uniform', -4.0, 3.0)},
}

#: scalar ground-state labels stored for every sample
LABEL_KEYS = ('n_d', 'S_total', 'S', 'L2', 'LS', 'n_eg', 'n_t2g', 'gap',
              'gs_degeneracy', 'w_n', 'w_n1', 'w_n2', 'w_nm1', 'h_bath', 'e_bath',
              'delta_eff', 'U_eff')

#: bath topologies of a mixed dataset (see the module docstring)
BATH_TYPES = ('ligand', 'two_ligand', 'donor_acceptor', 'metal')

#: extra priors per topology, eV (provisional; see docs/aim_workflow.md)
DEFAULT_BATH_PRIORS = {
    'ligand': {'band_width': ('uniform', 2.0, 7.0)},
    'two_ligand': {'band_width': ('uniform', 1.0, 5.0), 'band_width2': ('uniform', 1.0, 5.0),
                   'ddelta2': ('uniform', -3.0, 3.0), 'v2_scale': ('uniform', 0.3, 1.0)},
    'donor_acceptor': {'band_width': ('uniform', 1.0, 4.0), 'delta_acc': ('uniform', 1.0, 6.0),
                       'v_acc': ('uniform', 0.5, 2.5), 'r_acc_eg': ('uniform', 0.0, 0.5)},
    'metal': {'delta': ('uniform', -3.0, 3.0), 'U_dd': ('uniform', 1.0, 6.0),
              'v_eg': ('uniform', 0.8, 2.5), 'ten_dq': ('uniform', 0.0, 0.6),
              'ten_dq_bath': 0.0, 'band_width': ('uniform', 2.0, 8.0),
              'fermi_frac': ('uniform', 0.3, 0.9)},
}

#: shells and truncation per topology (at most 4 shells: 64-bit Fock states)
DEFAULT_BATH_LAYOUT = {
    'ligand': dict(n_shells=4, fixed=dict(max_holes=1)),
    'two_ligand': dict(n_shells=2, n_shells2=2, fixed=dict(max_holes=1)),
    'donor_acceptor': dict(n_shells=3, fixed=dict(max_holes=1, max_electrons=1,
                                                  max_excitations=1)),
    'metal': dict(n_filled=2, n_empty=2, fixed=dict(max_holes=1, max_electrons=1,
                                                    max_excitations=1)),
}

#: ligand classes for the 'ligand' and 'two_ligand' topologies: a shift of
#: the sampled Delta (eV) and optional prior overrides.  Provisional values
#: that follow the Zaanen-Sawatzky-Allen electronegativity trend.
DEFAULT_LIGANDS = {
    'F': dict(weight=1.0, delta_shift=2.0, priors={'band_width': ('uniform', 1.5, 4.0)}),
    'O': dict(weight=2.0, delta_shift=0.0, priors={}),
    'N': dict(weight=0.5, delta_shift=-0.5, priors={}),
    'Cl': dict(weight=1.0, delta_shift=-1.0, priors={'band_width': ('uniform', 2.0, 5.0)}),
    'Br': dict(weight=1.0, delta_shift=-1.5, priors={'band_width': ('uniform', 2.0, 5.0)}),
    'I': dict(weight=0.5, delta_shift=-2.5, priors={'band_width': ('uniform', 2.0, 5.0)}),
    'S': dict(weight=1.0, delta_shift=-2.0, priors={'band_width': ('uniform', 3.0, 7.0)}),
    'Se': dict(weight=0.5, delta_shift=-2.5, priors={'band_width': ('uniform', 3.0, 7.0)}),
    'Te': dict(weight=0.5, delta_shift=-3.0, priors={'band_width': ('uniform', 3.0, 7.0)}),
}

#: the 3d ions of a first campaign
IONS_3D = [('Ti', 4), ('Ti', 3), ('V', 3), ('V', 4), ('Cr', 3), ('Mn', 2), ('Mn', 3),
           ('Mn', 4), ('Fe', 2), ('Fe', 3), ('Co', 2), ('Co', 3), ('Ni', 2), ('Ni', 3),
           ('Cu', 2), ('Cu', 3)]


def default_spec(ions=None, rixs: bool = False, xps: bool = True,
                 max_holes: int = 1, band: bool = False, topologies=None) -> dict:
    """A ready-to-run spec: L-edge XAS (iso, LH, LV), 2p XPS, optional L3 RIXS.

    ``band=True`` samples an O 2p band width (``band_width``, 2-7 eV, 4
    shells) instead of a single ligand level.  ``topologies`` (``'all'``, a
    list of :data:`BATH_TYPES` or a ``{type: weight}`` dict) makes a mixed
    general-bath dataset with the default ligand classes.

    ``max_holes=1`` (d^n + d^{n+1}L) keeps mid-shell ions at a few seconds per
    sample; 2 is closer to converged (see the benchmark in
    docs/aim_validation.md).
    """
    obs = {'xas_L': dict(kind='xas', edge='L23', omega=np.linspace(-8, 25, 331).tolist(),
                         pols=['isotropic', 'LH', 'LV'], gamma_c=0.3, gauss_fwhm=0.3,
                         thin=np.radians(30))}
    if xps:
        obs['xps_2p'] = dict(kind='xps', edge='L23', omega=np.linspace(-6, 28, 341).tolist(),
                             gamma_c=0.4, gauss_fwhm=0.5)
    if rixs:
        obs['rixs_L3'] = dict(kind='rixs', edge='L23', ominc=np.linspace(-2, 8, 11).tolist(),
                              eloss=np.linspace(-0.5, 12, 251).tolist(), pol_in='LV',
                              pol_out='unpolarized', thin=np.radians(20),
                              thout=np.radians(110), gamma_c=0.3, gamma_f=0.08,
                              gauss_fwhm=0.08)
    priors = dict(DEFAULT_PRIORS)
    fixed = dict(nbath=1, max_holes=max_holes, reference='peak', n_kryl=200, n_kryl_f=200)
    if band:
        priors['band_width'] = ('uniform', 2.0, 7.0)
        fixed['n_band'] = 4
    spec = dict(ions=[list(i) for i in (ions or IONS_3D)], priors=priors,
                ion_priors={k: dict(v) for k, v in DEFAULT_ION_PRIORS.items()},
                fixed=fixed, observables=obs, sticks=True, max_sticks=4000, seed=0)
    if topologies is not None:
        if topologies == 'all':
            topologies = list(BATH_TYPES)
        if not isinstance(topologies, dict):
            topologies = {t: 1.0 for t in topologies}
        bad = set(topologies) - set(BATH_TYPES)
        if bad:
            raise ValueError(f"unknown bath types {sorted(bad)}; use {BATH_TYPES}")
        spec['bath_types'] = {k: float(v) for k, v in topologies.items()}
        spec['bath_priors'] = {k: dict(DEFAULT_BATH_PRIORS[k]) for k in topologies}
        spec['bath_layout'] = {k: json.loads(json.dumps(DEFAULT_BATH_LAYOUT[k]))
                               for k in topologies}
        spec['ligands'] = json.loads(json.dumps(DEFAULT_LIGANDS))
        spec['priors'].pop('band_width', None)
    return spec


def theta_names(spec: dict) -> list:
    """The fixed, ordered parameter list of a spec (theta is padded with NaN)."""
    names = set(spec['priors'])
    for d in spec.get('ion_priors', {}).values():
        names |= set(d)
    for d in spec.get('bath_priors', {}).values():
        names |= set(d)
    for d in spec.get('ligands', {}).values():
        names |= set(d.get('priors', {}))
    return sorted(names) + ['valence']


# ----------------------------------------------------------------------------
# sampling
# ----------------------------------------------------------------------------

def _draw(rng, spec_entry):
    if not isinstance(spec_entry, (tuple, list)):
        return spec_entry
    kind = spec_entry[0]
    if kind == 'uniform':
        return float(rng.uniform(spec_entry[1], spec_entry[2]))
    if kind == 'loguniform':
        return float(np.exp(rng.uniform(np.log(spec_entry[1]), np.log(spec_entry[2]))))
    if kind == 'choice':
        opts = spec_entry[1]
        return opts[int(rng.integers(len(opts)))]
    raise ValueError(f"unknown prior {spec_entry!r}")


def draw_theta(spec: dict, index: int) -> dict:
    """Parameters of sample ``index`` (reproducible: seeded by spec seed + index)."""
    rng = np.random.default_rng([int(spec.get('seed', 0)), int(index)])
    atom, val = spec['ions'][int(rng.integers(len(spec['ions'])))]
    pri = dict(spec['priors'])
    pri.update(spec.get('ion_priors', {}).get(f'{atom}{val}', {}))
    extra = {}
    if spec.get('bath_types'):
        types = sorted(spec['bath_types'])
        w = np.array([spec['bath_types'][t] for t in types], float)
        bt = types[int(rng.choice(len(types), p=w / w.sum()))]
        pri.update(spec.get('bath_priors', {}).get(bt, {}))
        extra['bath_type'] = bt
        shift = 0.0
        if bt in ('ligand', 'two_ligand') and spec.get('ligands'):
            ligs = sorted(spec['ligands'])
            wl = np.array([spec['ligands'][l].get('weight', 1.0) for l in ligs], float)
            lig = ligs[int(rng.choice(len(ligs), p=wl / wl.sum()))]
            pri.update(spec['ligands'][lig].get('priors', {}))
            shift = float(spec['ligands'][lig].get('delta_shift', 0.0))
        else:
            lig = {'donor_acceptor': 'pi_acceptor', 'metal': 'metal'}.get(bt, 'none')
        extra['ligand'] = lig
    theta = {name: _draw(rng, entry) for name, entry in sorted(pri.items())}
    if extra.get('ligand') not in (None, 'pi_acceptor', 'metal', 'none') and 'delta' in theta:
        theta['delta'] = theta['delta'] + shift
    theta.update(extra)
    theta.update(atom=atom, valence=int(val))
    return theta


def model_from_theta(theta: dict, spec: dict, edge: str):
    """The :class:`~xas_rixs.IonModel` of one sample at one edge."""
    from .model import IonModel
    kw = dict(spec.get('fixed', {}))
    th = dict(theta)
    if 'dQ' in th:
        th['U_dc'] = th['U_dd'] + th.pop('dQ')
    if 'r_t2g' in th:
        th['v_t2g'] = th['v_eg'] * th.pop('r_t2g')
    if 'scale' in th:
        th['scale_dd'] = th['scale_dc'] = th.pop('scale')
    n_band = int(kw.pop('n_band', 4))
    bt = th.pop('bath_type', None)
    th.pop('ligand', None)
    if bt is not None:
        kw.pop('nbath', None)
        lay = dict(DEFAULT_BATH_LAYOUT[bt])
        lay.update(spec.get('bath_layout', {}).get(bt, {}))
        kw.update(lay.get('fixed', {}))
        kw['bath'] = _general_bath(bt, th, kw, lay)
        kw.update(th)
        kw['edge'] = edge
        return IonModel(**kw)
    if 'band_width' in th:
        from .bath import band_shells
        W = float(th.pop('band_width'))
        hyb = dict(v_eg=th.pop('v_eg', kw.pop('v_eg', None)),
                   v_t2g=th.pop('v_t2g', kw.pop('v_t2g', None)),
                   ten_dq=th.pop('ten_dq_bath', kw.pop('ten_dq_bath', 0.0)))
        hyb = {k: v for k, v in hyb.items() if v is not None}
        kw.pop('nbath', None)
        kw['bath'] = [hyb] if W <= 0 else band_shells(-W / 2, W / 2, n_band, **hyb)
    kw.update(th)
    kw['edge'] = edge
    return IonModel(**kw)


def _band(W, n, hyb, label):
    """A filled band of width W in n shells (one level for W < 0.05 eV)."""
    from .bath import band_shells
    if W < 0.05 or n <= 1:
        return [dict(hyb, label=label)]
    return band_shells(-W / 2, W / 2, n, label=label, **hyb)


def _general_bath(bt, th, kw, lay):
    """Explicit shells of one general-bath topology; consumes its theta keys."""
    from .bath import band_shells

    def take(name, default=None):
        if name in th:
            return th.pop(name)
        return kw.pop(name, default)

    v_eg = take('v_eg')
    v_t2g = take('v_t2g', None)
    hyb = dict(v_eg=v_eg, v_t2g=v_eg if v_t2g is None else v_t2g,
               ten_dq=take('ten_dq_bath', 0.0))
    W = float(take('band_width', 0.0))
    if bt == 'ligand':
        return _band(W, int(lay.get('n_shells', 4)), hyb, 'L')
    if bt == 'two_ligand':
        g1 = _band(W, int(lay.get('n_shells', 2)), hyb, 'L1')
        sc = float(take('v2_scale', 1.0))
        hyb2 = dict(hyb, v_eg=hyb['v_eg'] * sc, v_t2g=hyb['v_t2g'] * sc)
        g2 = _band(float(take('band_width2', 0.0)), int(lay.get('n_shells2', 2)), hyb2, 'L2')
        dd = float(take('ddelta2', 0.0))
        for sh in g2:                      # higher Delta = lower ligand level
            sh['energy'] = sh.get('energy', 0.0) - dd
        return g1 + g2
    if bt == 'donor_acceptor':
        donor = _band(W, int(lay.get('n_shells', 3)), hyb, 'donor')
        va = float(take('v_acc', 1.0))
        acc = dict(delta=float(take('delta_acc', 3.0)), filled=False, label='acceptor',
                   v_t2g=va, v_eg=va * float(take('r_acc_eg', 0.0)))
        return donor + [acc]
    if bt == 'metal':
        ff = float(take('fermi_frac', 0.5))
        W = max(W, 0.1)
        return band_shells(-W * ff, W * (1 - ff), int(lay.get('n_filled', 2)), fermi=0.0,
                           n_empty=int(lay.get('n_empty', 2)), label='metal', **hyb)
    raise ValueError(f"unknown bath type {bt!r}; use {BATH_TYPES}")


# ----------------------------------------------------------------------------
# one sample
# ----------------------------------------------------------------------------

def _pad(poles: np.ndarray, n: int) -> np.ndarray:
    out = np.full((n, poles.shape[1]), np.nan)
    if len(poles) > n:      # keep the strongest, in energy order
        keep = np.sort(np.argsort(poles[:, 1])[::-1][:n])
        poles = poles[keep]
    out[:len(poles)] = poles
    return out


def _labels(ion) -> dict:
    from .labels import charge_transfer_energies, ground_state_labels
    lab = ground_state_labels(ion)
    ct = charge_transfer_energies(ion.model)
    lab['delta_eff'], lab['U_eff'] = ct['delta_eff'], ct['U_eff']
    n = lab['n_nominal']
    out = {k: lab.get(k) for k in LABEL_KEYS if k in lab}
    out['w_n'] = lab['config'].get(n, 0.0)
    out['w_n1'] = lab['config'].get(n + 1, 0.0)
    out['w_n2'] = lab['config'].get(n + 2, 0.0)
    out['w_nm1'] = lab['config'].get(n - 1, 0.0)
    out['h_bath'] = sum(v for k, v in lab.items() if k.startswith('n_holes_'))
    out['e_bath'] = sum(v for k, v in lab.items() if k.startswith('n_electrons_'))
    return {k: (np.nan if v is None else float(v)) for k, v in out.items()}


def simulate(theta: dict, spec: dict) -> dict:
    """Every observable and label of one parameter set, as numpy arrays."""
    from .solver import solve_ion
    from .spectra import rixs, xas
    from .xps import xps
    out = {}
    solved = {}
    t0 = time.time()
    for name, ob in spec['observables'].items():
        edge = ob.get('edge', 'L23')
        kind = ob['kind']
        if kind in ('xas', 'rixs'):
            if edge not in solved:
                solved[edge] = solve_ion(model_from_theta(theta, spec, edge), verbose=False)
            ion = solved[edge]
        if kind == 'xas':
            om = np.asarray(ob['omega'])
            specs = []
            for pol in ob.get('pols', ['isotropic']):
                r = xas(ion, om, pol=pol, thin=ob.get('thin', np.pi / 2),
                        gamma_c=ob.get('gamma_c'), gauss_fwhm=ob.get('gauss_fwhm', 0.0))
                specs.append(r.intensity)
                if spec.get('sticks') and pol == 'isotropic':
                    out[f'{name}_sticks'] = _pad(r.poles, spec.get('max_sticks', 4000))
            out[name] = np.array(specs)
        elif kind == 'rixs':
            r = rixs(ion, ob['ominc'], np.asarray(ob['eloss']), pol_in=ob.get('pol_in', 'LH'),
                     pol_out=ob.get('pol_out', 'unpolarized'),
                     thin=ob.get('thin', np.radians(75)), thout=ob.get('thout', np.radians(75)),
                     gamma_c=ob.get('gamma_c'), gamma_f=ob.get('gamma_f', 0.05),
                     gauss_fwhm=ob.get('gauss_fwhm', 0.0))
            out[name] = r.intensity
        elif kind == 'xps':
            r = xps(model_from_theta(theta, spec, edge), np.asarray(ob['omega']),
                    gamma_c=ob.get('gamma_c'), gauss_fwhm=ob.get('gauss_fwhm', 0.0),
                    initial=solved.get(edge))
            out[name] = r.intensity
            if spec.get('sticks'):
                out[f'{name}_sticks'] = _pad(r.poles, spec.get('max_sticks', 4000))
        else:
            raise ValueError(f"unknown observable kind {kind!r}")
    if solved:
        ion = next(iter(solved.values()))
        out['labels'] = _labels(ion)
        out['xas_sum_iso'] = ion.info['xas_sum_iso']
        out['dim_n'] = ion.info['dim_n']
    out['seconds'] = time.time() - t0
    return out


# ----------------------------------------------------------------------------
# sharded generation
# ----------------------------------------------------------------------------

def _worker_init():
    os.environ.setdefault('OMP_NUM_THREADS', '1')


def _run_one(args):
    index, spec = args
    theta = draw_theta(spec, index)
    try:
        return index, theta, simulate(theta, spec), None
    except Exception:                                   # recorded, not fatal
        return index, theta, None, traceback.format_exc(limit=3)


def _theta_vector(theta: dict, names: list) -> np.ndarray:
    return np.array([float(theta[n]) if isinstance(theta.get(n), (int, float)) else np.nan
                     for n in names])


def _write_shard(path: str, spec: dict, results: list):
    results = sorted(results, key=lambda r: r[0])
    names = theta_names(spec)
    ok = [r for r in results if r[2] is not None]
    arrays = dict(index=np.array([r[0] for r in results]),
                  atom=np.array([r[1]['atom'] for r in results]),
                  bath_type=np.array([r[1].get('bath_type', 'ligand') for r in results]),
                  ligand=np.array([r[1].get('ligand', 'O') for r in results]),
                  theta=np.array([_theta_vector(r[1], names) for r in results]),
                  theta_names=np.array(names),
                  ok=np.array([r[2] is not None for r in results]),
                  errors=np.array([r[3] or '' for r in results]))
    if ok:
        template = ok[0][2]
        for key, val in template.items():
            if key == 'labels':
                lk = list(val)
                arrays['label_names'] = np.array(lk)
                arrays['labels'] = np.array([[r[2]['labels'].get(k, np.nan) if r[2] else np.nan
                                              for k in lk] for r in results])
                continue
            shape = np.shape(val)
            stack = np.full((len(results),) + shape, np.nan)
            for n, r in enumerate(results):
                if r[2] is not None and np.shape(r[2][key]) == shape:
                    stack[n] = r[2][key]
            arrays[key] = stack.astype(np.float32) if stack.ndim > 1 else stack
    tmp = path + '.tmp.npz'
    np.savez_compressed(tmp, spec=json.dumps(spec, default=float), **arrays)
    os.replace(tmp, path)


def generate(spec: dict, n: int, out_dir: str, n_workers: Optional[int] = None,
             shard_size: int = 200, verbose: bool = True) -> list:
    """Draw ``n`` samples and write them as resumable shards in ``out_dir``.

    A shard that already exists is skipped, so an interrupted run continues
    where it stopped.  Failures are recorded per sample (``ok``, ``errors``)
    instead of aborting the run.  Set ``n_workers`` to the number of physical
    cores; each worker runs single-threaded BLAS.
    """
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'spec.json'), 'w') as fh:
        json.dump(spec, fh, indent=1, default=float)
    os.environ.setdefault('OMP_NUM_THREADS', '1')      # inherited by the workers
    n_workers = n_workers or max(1, (os.cpu_count() or 2) - 1)
    written = []
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_worker_init) as pool:
        for s0 in range(0, n, shard_size):
            path = os.path.join(out_dir, f'shard_{s0 // shard_size:05d}.npz')
            if os.path.exists(path):
                written.append(path)
                continue
            t = time.time()
            idx = range(s0, min(n, s0 + shard_size))
            results = list(pool.map(_run_one, [(i, spec) for i in idx], chunksize=1))
            _write_shard(path, spec, results)
            written.append(path)
            if verbose:
                nok = sum(r[2] is not None for r in results)
                print(f"  {os.path.basename(path)}: {nok}/{len(results)} ok, "
                      f"{time.time() - t:.0f} s")
    return written


def load_dataset(out_dir: str) -> dict:
    """Concatenate every shard of ``out_dir`` into one dict of arrays."""
    files = sorted(f for f in os.listdir(out_dir) if f.startswith('shard_') and
                   f.endswith('.npz') and '.tmp' not in f)
    if not files:
        raise FileNotFoundError(f"no shards in {out_dir}")
    parts = [dict(np.load(os.path.join(out_dir, f), allow_pickle=False)) for f in files]
    out = {}
    for key in parts[0]:
        if key in ('theta_names', 'label_names', 'spec'):
            out[key] = parts[0][key]
        else:
            out[key] = np.concatenate([p[key] for p in parts if key in p])
    out['spec'] = json.loads(str(out['spec']))
    return out


def main(argv=None) -> int:
    """``python -m xas_rixs.dataset --out DIR --n N [--spec spec.json] ...``"""
    import argparse
    ap = argparse.ArgumentParser(prog='python -m xas_rixs.dataset',
                                 description='Generate a sharded impurity-model dataset.')
    ap.add_argument('--out', required=True, help='output directory (resumable)')
    ap.add_argument('--n', type=int, required=True, help='number of samples')
    ap.add_argument('--spec', help='JSON spec (default: default_spec())')
    ap.add_argument('--write-spec', action='store_true',
                    help='write the default spec to --out/spec.json and stop')
    ap.add_argument('--ions', help='e.g. "Ni2,Co2,Fe3" (overrides the spec)')
    ap.add_argument('--rixs', action='store_true', help='include the L3 RIXS map')
    ap.add_argument('--max-holes', type=int, default=1)
    ap.add_argument('--topologies', help='general baths: "all" or e.g. '
                    '"ligand,donor_acceptor,two_ligand,metal" (mixed dataset)')
    ap.add_argument('--band', action='store_true',
                    help='sample an O 2p band width (4 shells) instead of one ligand level')
    ap.add_argument('--workers', type=int, default=None)
    ap.add_argument('--shard-size', type=int, default=200)
    a = ap.parse_args(argv)
    if a.spec:
        with open(a.spec) as fh:
            spec = json.load(fh)
    else:
        topo = None if not a.topologies else ('all' if a.topologies == 'all' else
                                              a.topologies.split(','))
        spec = default_spec(rixs=a.rixs, max_holes=a.max_holes, band=a.band, topologies=topo)
    if a.ions:
        import re
        spec['ions'] = [[m.group(1), int(m.group(2))] for m in
                        (re.fullmatch(r'([A-Z][a-z]?)(\d+)\+?', s.strip())
                         for s in a.ions.split(','))]
    if a.write_spec:
        os.makedirs(a.out, exist_ok=True)
        with open(os.path.join(a.out, 'spec.json'), 'w') as fh:
            json.dump(spec, fh, indent=1, default=float)
        return 0
    generate(spec, a.n, a.out, n_workers=a.workers, shard_size=a.shard_size)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
