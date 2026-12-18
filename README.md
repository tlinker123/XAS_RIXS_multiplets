# `xas_rixs` — XAS, RIXS and XPS of transition-metal and rare-earth ions, on top of EDRIXS

X-ray absorption (XAS, XMCD, XLD), resonant inelastic x-ray scattering (RIXS)
and core-level photoemission (XPS) in the **single-ion (crystal-field
multiplet) model** — the ion, its Coulomb multiplets, spin–orbit coupling, a
crystal field and an exchange or Zeeman field — and in the **Anderson
impurity (charge-transfer) model**, with one or more filled or empty bath
shells. It covers the 3d, 4d, 5d, 4f and 5f series at any dipolar edge
(L₂,₃, M₂,₃, M₄,₅, N₄,₅, …) and at the quadrupolar K pre-edge. Atomic
parameters for 50 elements ship with the package.

> **Status.** The single-ion model is complete and validated against EDRIXS
> (see *Validation*). The **Anderson impurity model** (0.2, in development) is
> validated against exact limits, sum rules and edrixs's charge-transfer
> conventions, and against published NiO, CoO, MnO, Fe₂O₃, SrTiO₃ and cuprate
> data — see [docs/aim_validation.md](docs/aim_validation.md) — including
> overlays on digitised measured spectra ([data/digitized](data/digitized/README.md))
> and a shareable NiO write-up ([docs/nio_demo.pdf](docs/nio_demo.pdf)). XPS uses the same
> `IonModel`, so one parameter set drives every observable. A sharded dataset
> driver is in [docs/aim_dataset.md](docs/aim_dataset.md).

![Ni2+ L3 RIXS map](docs/figures/example_4_ni_rixs_map.png)

## Installation

`edrixs` is **not** reliably installable from PyPI, so put it on the path
separately. Only its pure-Python parts are used: no MPI and no Fortran.

```bash
# 1. edrixs, either from conda-forge ...
conda install -c conda-forge edrixs
#    ... or from a checkout on PYTHONPATH
git clone https://github.com/NSLS-II/edrixs
export PYTHONPATH=$PWD/edrixs:$PYTHONPATH

# 2. this package
pip install -e .            # add '[dev]' for pytest + h5py
```

## Quick start

```python
import numpy as np
from xas_rixs import IonModel, solve_ion, xas, rixs

# diagonalise once ...
ion = solve_ion(IonModel(atom='Ni', valence=2, edge='L23', ten_dq=1.1))

# ... then any number of spectra
iso = xas(ion)                                  # isotropic XAS
lh  = xas(ion, pol='LH', thin=np.radians(30))   # linear, 30 deg grazing
mcd = xas(ion, pol='left').intensity - xas(ion, pol='right').intensity  # needs ext_B

r = rixs(ion, ominc=[0.0, 2.1],                 # incident energies on the XAS axis
         eloss=np.linspace(-0.5, 4, 500),
         pol_in='LV', pol_out='unpolarized',
         thin=np.radians(20), thout=np.radians(130),
         gamma_f=0.05, gauss_fwhm=0.03)

iso.omega, iso.intensity, iso.poles             # spectrum and (energy, weight) sticks
r.ominc, r.eloss, r.intensity                   # (n_incident, n_loss) map
r.pole_e, r.pole_w                              # loss of every final state, weight per ominc
r.save(outdir='output')                         # .dat files + _info.json provenance
```

### Anderson impurity model and XPS

```python
from xas_rixs import IonModel, solve_ion, xas, rixs, xps, ground_state_labels

nio = IonModel(atom='Ni', valence=2, nbath=1,          # one filled ligand shell
               delta=4.7, U_dd=7.3, U_dc=8.5,          # Delta, U, Q (eV)
               v_eg=2.06, v_t2g=1.21,                  # hopping
               ten_dq=0.56, ten_dq_bath=1.44)
ion = solve_ion(nio)
xas(ion); rixs(ion, ominc=[0.0])                       # as for a single ion
ground_state_labels(ion)                               # n_d, d8/d9L/d10L2 weights, S, ...
res = xps(nio)                                         # 2p XPS of the same model
res.by_configuration()                                 # main line vs satellite character

# any number of filled and empty shells: a discretised band, MLCT levels, ...
from xas_rixs import band_shells
metal = IonModel(atom='Ni', valence=2, delta=3.0, U_dd=6.0, U_dc=7.0,
                 bath=band_shells(-4.0, 2.0, 2, v_eg=1.5, v_t2g=0.9, fermi=0.0),
                 max_holes=1, max_electrons=1)      # 2 filled + 2 empty shells

# sigma donor + pi acceptor (LMCT + MLCT), with core-hole-state energies set
# per shell as in TT-multiplets / CTM4XAS (delta_n, v_eg_n, ...)
fecn = IonModel(atom='Fe', valence=2, ten_dq=3.9, delta=0.0, U_dd=0.0, U_dc=0.0,
                bath=[dict(delta=-4.06, delta_n=-1.56, v_eg=1.9, v_t2g=0.0),
                      dict(delta=-2.06, delta_n=-1.56, filled=False,
                           v_eg=0.0, v_eg_n=1.0, v_t2g=1.6)],     # K4[Fe(CN)6]
                max_holes=1, max_electrons=1, max_excitations=1)
```

`delta` is the multiplet-averaged $E(d^{n+1}\underline L)-E(d^n)$ (edrixs's
`Delta`), **not** the gap between the lowest $d^n$ and $d^{n+1}\underline L$
states: multiplets, crystal fields and the ligand splitting move that by
~1 eV. `charge_transfer_energies(model)` returns the effective (lowest-state,
zero-hopping) `delta_eff` and `U_eff`; for NiO with Δ = 4.7 eV it gives
5.48 eV, as in edrixs's `example_05_charge_transfer`. Literature Δ values
defined as lowest-state gaps must be converted before use; see
[docs/delta_convention.md](docs/delta_convention.md). The
core hole lowers the d level by `U_dc`, so the XAS intermediate and XPS final
states follow the Zaanen–Sawatzky–Allen definitions (identical to edrixs's
`CT_imp_bath`/`CT_imp_bath_core_hole`). Bath shells take `energy` or their
own charge-transfer energy `delta`, `filled`, hopping (`v_eg`/`v_t2g`, D₄ₕ
`v_irrep`, or a full `hyb` matrix), `ten_dq`/`onsite`, an exchange field
`ext_B`, and optional core-hole-state values (`energy_n`/`delta_n`,
`v_eg_n`/`v_t2g_n`/`v_scale_n`) for codes whose ground- and final-state
energies are independent; `band_shells` discretises a ligand or metallic
band; see `xas_rixs.bath`. The configuration space is truncated by
`max_holes` (in filled shells), `max_electrons` (in empty shells) and
`max_excitations`, identically in the initial and core-hole states, so sum
rules hold exactly in the truncated model. Initial spaces above
`max_dense_i` are solved by ARPACK with deflation (which keeps every
degenerate partner) and RIXS then uses Krylov final states.

From the shell (angles in degrees):

```bash
xas-rixs xas  --atom Ni --valence 2 --edge L23 --ten_dq 1.1 --plot
xas-rixs xas  --atom Co --valence 2 --ext_B "[0,0,0.01]" --pol left
xas-rixs rixs --atom Cu --valence 2 --edge L3 --cf square_planar --ten_dq 1.6 \
              --cf_ds 0.25 --ominc "[0]" --pol_in LH --thin 20 --thout 130 \
              --eloss=-0.5,3,600 --plot
```

Every field of `IonModel` is exposed as `--field value` (lists and dicts as
JSON), and `--config` reads the same names from a JSON file.

## Physics

**XAS** (Fermi golden rule):

$$ \mu(\omega)=\sum_i p_i\sum_n |\langle n|\boldsymbol\epsilon\cdot\mathbf T|i\rangle|^2\,L_{\Gamma_c}(\omega-E_n+E_i) $$

**RIXS** (Kramers–Heisenberg):

$$ I(\omega_{in},\omega_{loss})=\sum_i p_i\sum_f\Big|\sum_n
\frac{\langle f|(\boldsymbol\epsilon'\cdot\mathbf T)^\dagger|n\rangle\langle n|\boldsymbol\epsilon\cdot\mathbf T|i\rangle}
{\omega_{in}-E_n+E_i+i\Gamma_c}\Big|^2 L_{\Gamma_f}(\omega_{loss}-E_f+E_i) $$

**XPS** (sudden approximation, core-level photoemission):

$$ I(E_B)=\sum_i p_i\sum_{f'}\sum_{a\in c}|\langle f'|c_a|i\rangle|^2\,L_{\Gamma_c}(E_B-E_{f'}+E_i) $$

* $|i\rangle$, $|f\rangle$: eigenstates of the initial Hamiltonian $v^n$ (valence
  Coulomb, valence SOC, crystal field, field), with Boltzmann weights $p_i$.
* $|n\rangle$: eigenstates of the intermediate Hamiltonian $v^{n+1}\underline{c}$,
  which adds the core SOC and the core–valence multipoles $F^k_{dc}$, $G^k_{dc}$.
* $\mathbf T$: the EDRIXS transition operators. They are dipolar when the
  valence and core $\ell$ differ by one, and quadrupolar for the K pre-edge
  (1s→3d). Absolute intensities are on the EDRIXS scale and comparable
  between polarisations, geometries and edges of one ion.
* $|f'\rangle$: eigenstates of the XPS final Hamiltonian $v^{n}\underline{c}$ (one
  electron fewer, no valence electron added), with the same core SOC and
  core–valence multipoles; $c_a$ removes a core electron from spin-orbital $a$
  of the core level `edge` (2p for `L23`, 3s for `M1`, 3p for `M23`, 1s for
  `K`), and the photoelectron is not followed. $E_B$ is the binding energy on
  a relative axis; the weights sum to the number of core electrons. In the
  impurity model the core hole lowers the d level by `U_dc`, which gives the
  well-screened main line and the charge-transfer satellites.

The intermediate-state parameters are those of $v^{n+1}\underline{c}$ (e.g.
`3d9_2p5` for Ni²⁺), not of the XPS final state $v^{n}\underline{c}$.

## The model parameters

**Ion and edge**: `atom`, `valence` (or `nd`), `shell`, and `edge`. The edge
is a whole core shell (`L23`, `M45`, `M23`, `N45`, `K`, …) or a spin–orbit
sub-shell (`L3`, `L2`, `M5`, `M4`). A sub-shell gives a smaller intermediate
space but neglects L₃–L₂ mixing. `available_edges(atom)` lists what is
tabulated.

**Coulomb**: `scale_dd`, `scale_dc` (default 0.8 of Hartree–Fock),
`slater_override` (both states) and `slater_override_n` (intermediate state
only), by name (`F2_dd`, `G1_dc`, …). `U_dd`/`U_dc` only shift the edge
rigidly in a single-ion model.

**Spin–orbit**: `scale_soc_v`, `scale_soc_c`, or explicit `soc_v_i`, `soc_v_n`,
`soc_c`.

**Crystal field**: `cf='auto'|'cubic'|'tetragonal'|'square_planar'|'matrix'|'none'`
with `ten_dq`, `cf_d1`, `cf_d3`, `cf_ds`, or `cf_matrix` (real harmonics). Use
`ten_dq_n` if the core hole changes it. `'auto'` is cubic for d shells and none
for f shells. For f-shell crystal fields, pass `cf_matrix`.

**Field and orientation**: `ext_B` (eV) acting on `on_which='spin'|'orbital'|'both'`.
`local_axis` gives the crystal axes in the frame of the scattering geometry.

**Temperature**: `temperature`, `p_tol`, or `n_gs` to fix the number of
initial states averaged over.

**Energy axis**: The model predicts relative energies only. `reference` picks
the zero: `'peak'` (strongest isotropic XAS feature, default), `'centroid'`,
`'first_pole'`, `'edge'` (strongest feature at the tabulated edge energy,
e.g. 852.7 eV for Ni L₃) or `'raw'`. `shift` then moves the axis. XAS and
the RIXS incident energies share this axis. `gamma_c` (default: tabulated
lifetime) sets the width used to find the peak and the default spectral
width.

**Polarisation and geometry** (EDRIXS conventions): `thin`/`thout` are measured
from the sample surface, so the scattering angle is `thin + thout`; `phi` is the
azimuth. A polarisation is `'LH'`/`'pi'`, `'LV'`/`'sigma'`, `'left'`, `'right'`,
`('linear', alpha)`, `'isotropic'` (average over orientations), `'unpolarized'`
(π and σ averaged on the way in, summed on the way out, i.e. no analyser), or
an explicit complex 3-vector.

## Solvers and cost

The initial Hamiltonian is always diagonalised fully (at most 3 432 states, for
4f⁷). The intermediate Hamiltonian is diagonalised fully up to `max_dense`
(6 000) states. Above that, `method='lanczos'` builds, for each initial state
and incident polarisation, a fully reorthogonalised Krylov space from
$\boldsymbol\epsilon\cdot\mathbf T|i\rangle$ (`n_kryl`, default 400). Its Ritz
states then serve as the intermediate states. XAS from them is identical to
the continued fraction; RIXS uses them in Kramers–Heisenberg, so both spectra
come out of one code path.

Measured on one laptop:

| ion, edge | initial | intermediate | solve | XAS | RIXS, 2 incident energies |
|---|---|---|---|---|---|
| Ni²⁺ L₂,₃ | 45 | 60 | 0.1 s | ms | ms |
| Fe³⁺ L₂,₃ | 252 | 1 260 | 1.2 s | 0.1 s | 0.02 s |
| Gd³⁺ M₄,₅ (Lanczos) | 3 432 | 30 030 | 15 s | 0.05 s | 80 s, ~3 GB |

### Faster Krylov loops for the impurity model

For the impurity model the cost is in the Lanczos runs, and on a loaded node
they are limited by memory bandwidth, not arithmetic. Three things cut it:

* **Real Hamiltonian, real product.** Without a field the Hamiltonian is real in
  the EDRIXS basis; `solver.hmul` multiplies its real part with the interleaved
  real and imaginary parts of the vectors (bitwise the same as the complex
  product, half the matrix bytes). A field with a y component adds a small
  imaginary matrix.
* **Block runs.** The Lanczos runs of one sample are independent, so the RIXS
  final-state runs, the intermediate-state resolvents and the XAS absorption runs
  of all initial states and polarisations go through one block recursion: the
  matrix is read once per step for all of them. With numba installed
  (`pip install .[fast]`) the recursion is a compiled kernel with fewer passes over
  memory, on a reverse Cuthill-McKee ordered matrix (`XAS_RIXS_NUMBA=0` restores the
  numpy loops).
* **One ground state for XAS, RIXS and XPS.** `xps(model, ..., initial=ion)` reuses
  the initial eigenstates of a solved `IonSolution` when the initial Hamiltonian is
  identical (`solver.initial_digest`); the dataset driver does this.

`XAS_RIXS_DEVICE=gpu` (with CuPy, `pip install .[gpu]`) runs the block recursion on
an NVIDIA GPU; the rest of a sample stays on the CPU, so give each GPU several
worker processes (CUDA MPS).

The Lanczos runs are not reorthogonalised, so the poles they return depend on
rounding: a change in the last bit of the inputs moves the broadened L-edge XAS of
some samples by up to ~3e-3 (relative to its maximum). The fast paths change the
order of floating-point operations, so they agree with the numpy code to that level,
not bitwise; on converged (small) problems they agree to ~1e-11
(`tests/test_fast_paths.py`).

## Examples

### Single-ion model

```bash
python examples/xas_rixs_examples.py all     # or a number; no argument lists them
```

| | |
|---|---|
| ![](docs/figures/example_1_ni_crystal_field.png) | ![](docs/figures/example_3_co_xmcd.png) |
| Ni²⁺ L₂,₃ vs 10Dq | Co²⁺ XMCD and the orbital sum rule |
| ![](docs/figures/example_2_3d_series.png) | ![](docs/figures/example_6_lanthanide_m45.png) |
| the 3d series | lanthanide M₄,₅ (Yb³⁺ has no M₄, as it should) |
| ![](docs/figures/example_5_cu_rixs_polarization.png) | ![](docs/figures/example_4_ni_rixs_map.png) |
| Cu²⁺ D₄ₕ d–d excitations, π vs σ | Ni²⁺ RIXS map |

For generating labelled single-ion datasets (many sampled parameter sets,
L and K edges), see [docs/single_ion_workflow.md](docs/single_ion_workflow.md).

### Anderson impurity model

```bash
python examples/aim_examples.py all          # or e.g. 1 3; no argument lists them
```

Every parameter set comes from a publication (Haverkort *et al.* 2012,
Ghiasi *et al.* 2019, Hariki *et al.* 2022, …) and nothing is fitted; the
measured feature energies are drawn on the figures as ticks or bands. The
numbers behind them, the sources and the known discrepancies are in
[docs/aim_validation.md](docs/aim_validation.md).

| | |
|---|---|
| ![](docs/figures/aim_1_nio_xas.png) | ![](docs/figures/aim_2_nio_rixs.png) |
| **1** NiO L₂,₃ XAS: single ion vs impurity model. Hybridisation moves the L₃ shoulder from +2.4 to +1.6 eV (measured +1.8) and adds the +6 eV satellite | **2** NiO L₃ RIXS: d–d excitations at 1.0, 1.7, 2.6–3.0 eV (measured 1.1, 1.6–1.8, 2.8–3.0) and the charge-transfer band |
| ![](docs/figures/aim_3_nio_xps.png) | ![](docs/figures/aim_4_delta_series.png) |
| **3** NiO 2p XPS: well-screened main line and satellite, split by final-state configuration | **4** Ni²⁺ as Δ moves: XAS, XPS and the d⁸ / d⁹L̲ / d¹⁰L̲² ground-state weights |
| ![](docs/figures/aim_5_xps_gallery.png) | ![](docs/figures/aim_6_xas_gallery.png) |
| **5** 2p XPS of six oxides (NiO, CoO, Fe₂O₃, FeTiO₃, SrTiO₃, La₂CuO₄) with measured satellite positions | **6** L₂,₃ XAS from the same parameter sets: where covalency shows |
| ![](docs/figures/aim_7_ground_state_map.png) | ![](docs/figures/aim_8_numerics.png) |
| **7** ⟨n_d⟩ over (Δ, V): the covalency range a dataset prior has to span | **8** Exact limits, sum rules and sparse-vs-exact solvers on one page |
| ![](docs/figures/aim_9_benchmark.png) | ![](docs/figures/delta_convention.png) |
| **9** Seconds per dataset sample for each 3d ion and truncation | Averaged Δ (input) vs lowest-state Δ_eff: NiO decomposition and the literature sets ([note](docs/delta_convention.md), [PDF](docs/delta_convention.pdf)) |

![](docs/figures/aim_10_cyanides.png)

**10** Two bath shells against experiment: K₄/K₃[Fe(CN)₆] Fe L₂,₃ XAS with a filled σ-donor shell and an empty π* (back-bonding) shell, using Hocking *et al.* (2006) parameters unchanged. With the published parameters the ferrocyanide π* peak comes out at +1.49 eV and nearly as strong as e_g (measured +1.5 eV); it appears only with the empty shell. Right panel: the sign convention of the published configuration energies decides the answer (see [docs/aim_validation.md](docs/aim_validation.md) §5).

![](docs/figures/aim_11_ni_metal.png)

**11** A band bath against experiment: ferromagnetic Ni metal, with van der Laan *et al.* (1992) parameters unchanged. Model vs measured: branching ratio 0.718 vs 0.72, XMCD L₃/L₂ −1.58 vs −1.61, and satellites in the right 4–8 eV window in XAS and 2p XPS. Lower panels: replacing the single bulk level with a discretised band (`band_shells`) shows that it stands for a band narrower than about 2 eV ([docs/aim_validation.md](docs/aim_validation.md) §6).

Figures 12–15 plot the models directly on measured spectra, digitised from
the published figures. The curves, their sources and how they were digitised
are in [data/digitized](data/digitized/README.md).

![](docs/figures/aim_14_nio_overlay.png)

**14** NiO: XAS and the seven RIXS spectra of Magnuson *et al.* (2002),
against the single ion, the impurity model with one ligand level, and the
same parameters with the level spread into a 5 eV O 2p band (4 shells). Only
the band reproduces the strong charge-transfer peak of spectrum D (5.61 eV;
measured 5.60 eV). The write-up for collaborators is
[docs/nio_demo.pdf](docs/nio_demo.pdf).

![](docs/figures/aim_15_nio_band.png)

**15** Why the band matters:
(a) the charge-transfer peak follows a constant emission energy, as
measured, instead of a constant loss;
(b) the band width that matches spectrum D;
(c) Ni 2p₃/₂ HAXPES (Taguchi *et al.* 2008, from Ghiasi *et al.* 2019). The
band moves the satellite toward experiment (+6.2 eV; measured +7.3 eV). The
+2.1 eV shoulder needs non-local screening.

| | |
|---|---|
| ![](docs/figures/aim_12_cyanide_overlay.png) | ![](docs/figures/aim_13_ni_overlay.png) |
| **12** K₄/K₃[Fe(CN)₆] Fe L₂,₃ XAS (Hocking *et al.* 2006) on the σ + π\* two-shell model | **13** Ni metal XAS, XMCD (Chen *et al.* 1990) and 2p XPS (van der Laan *et al.* 2000) on the band model |

Minimal NiO run, XAS + RIXS + XPS from one model:

```python
import numpy as np
import xas_rixs as xr

nio = xr.IonModel(atom='Ni', valence=2, edge='L23', nbath=1,
                  delta=4.7, U_dd=7.3, U_dc=8.5, v_eg=2.06, v_t2g=1.21,
                  ten_dq=0.56, ten_dq_bath=1.44)     # Haverkort et al. (2012)
ion = xr.solve_ion(nio)
x = xr.xas(ion)
r = xr.rixs(ion, ominc=[0.0], eloss=np.linspace(-0.5, 10, 800))
p = xr.xps(nio)
xr.ground_state_labels(ion)        # n_d ≈ 8.18; 82 % d8, 18 % d9L
xr.charge_transfer_energies(nio)   # delta_eff ≈ 5.40 eV vs the averaged delta = 4.7
```

To generate an impurity-model dataset (XAS, XPS and optionally RIXS for
Ti–Cu, sampled from literature-based priors, in resumable `.npz` shards):

```bash
python -m xas_rixs.dataset --out data/aim --n 10000 --workers 8 [--rixs]
python -m xas_rixs.dataset --out data/aim_mixed --n 10000 --workers 8 --topologies all
```

`--topologies all` draws a bath topology for every sample and stores it as a
label (`bath_type`, `ligand`), so the dataset is not limited to oxides:

| `bath_type` | shells | covers |
|---|---|---|
| `ligand` | one filled ligand band (4 shells) | oxides, halides (F, Cl, Br, I), chalcogenides (S, Se, Te), nitrides |
| `two_ligand` | two filled bands with different Δ and V | mixed-ligand sites, apical vs in-plane ligands |
| `donor_acceptor` | filled σ-donor band + empty π\* shell | cyanides, carbonyls, other π-acceptor complexes (MLCT) |
| `metal` | band split at the Fermi level | metals and intermetallics |

The ligand classes shift the Δ prior and the band width (e.g. Δ falls from F to
I and from O to Te). These shifts are chemical trends, not fitted values; only
the oxide, cyanide and Ni-metal cases have been checked against experiment.

![](docs/figures/aim_16_bath_topologies.png)

**16** One Ni²⁺ parameter set (Haverkort NiO values) in the four bath
topologies: XAS, RIXS and 2p XPS.

See [docs/aim_dataset.md](docs/aim_dataset.md) for the priors and the labels,
and [docs/aim_workflow.md](docs/aim_workflow.md) for the campaign plan: model
tiers (one ligand level, general bath with `--topologies`, two ligand holes),
cost and budget per ion, storage, and the pilot and go/no-go checks.

## Validation

`pytest`: 32 tests (12 single-ion, 20 impurity-model), about 1.5 minutes. The
impurity model's validation — exact limits, sum rules, the sparse solvers, and
the comparison with published spectra — is in
[docs/aim_validation.md](docs/aim_validation.md); the single-ion checks follow.

* **Against EDRIXS's own solvers** (`ed_1v1c_py`, `xas_1v1c_py`,
  `rixs_1v1c_py`), with Ni²⁺ L₂,₃ in a field with a rotated crystal, Cu²⁺ L₃
  (sub-shell), Ni²⁺ K (quadrupolar, rotated scattering frame) and Ce³⁺ M₄,₅
  (f shell). Eigenvalues agree to 1e-9, XAS in linear, circular and isotropic
  polarisation to ~1e-13, and RIXS for several polarisation pairs to ~1e-14.
* **The sparse many-body layer** (Fock spaces, two-/four-fermion and transition
  operators) is pinned against EDRIXS's dense builders.
* **Lanczos vs exact**: exact (1e-14) when the Krylov space spans the
  intermediate space. For Fe³⁺ with 300 of 1 260 states, XAS agrees to 4e-8
  and RIXS to 3e-7.
* **Sum rules**: isotropic XAS weight is exactly 1/3 per valence hole for
  every 3d ion and for 4f ions at M₄,₅. With core–valence multipoles and
  valence SOC switched off, L₃:L₂ is exactly 2:1. The **XMCD orbital sum
  rule** $|\int(\mu_+-\mu_-)|/\int(\mu_++\mu_-+\mu_0)=|\langle L_z\rangle|/2n_h$
  holds to 1e-10 for Fe²⁺, Co²⁺ and Ni²⁺.
* **Symmetry**: no linear dichroism in O_h or within the D₄ₕ plane; isotropic
  XAS is independent of `local_axis`; a d⁰ ion scatters only elastically.
* **Parameters**: the intermediate-state Slater integrals match
  `edrixs.get_atom_data`. Every tabulated ion has its exact $v^{n+1}\underline c$
  configuration at every edge, with one exception: the quadrupolar d→d edges
  of the 4d/5d metals at the top occupancy, which fall back to a neighbour
  with a warning.

## Repository layout

```
src/xas_rixs/
    model.py         IonModel, build_hamiltonians, transition operators
    bath.py          bath shells and charge-transfer energetics of the impurity model
    solver.py        solve_ion -> IonSolution (dense or deflated ARPACK; exact or Lanczos/Ritz)
    spectra.py       xas, rixs (exact or Krylov final states), save_result, plots
    xps.py           xps: core-level photoemission of the same model
    labels.py        ground_state_labels: n_d, configuration weights, spin, ...
    dataset.py       priors, simulate, sharded generate / load_dataset
    polarization.py  polarisation specs and scattering geometry
    atomic.py        Slater/SOC/edge tables, available_atoms/edges
    fock.py          sparse Fock spaces and many-body operators
    lineshape.py     Voigt broadening, Lanczos, continued fraction
    cli.py           the xas-rixs command
    atom_data/       Slater integrals, SOC, edge energies, core-hole widths (50 elements)
tests/test_xas_rixs.py, tests/test_aim.py
examples/xas_rixs_examples.py, examples/aim_examples.py
tools/make_atom_data.py   rebuilds atom_data/ from the upstream tabulations
tools/benchmark_aim.py    cost per sample of the impurity model, per 3d ion
tools/nio_demo_figures.py, tools/delta_convention_figure.py   figures of the PDF notes
data/digitized/           measured spectra digitised from published figures (sources in its README)
docs/                     aim_workflow.md, aim_dataset.md, aim_validation.md, delta_convention.{md,pdf}, nio_demo.pdf
docs/tex/                 LaTeX sources of the PDF notes (build: tectonic docs/tex/<name>.tex --outdir docs)
docs/figures/
```

## Roadmap

* **Anderson impurity model**: the multi-shell bath is checked for exact
  limits and sum rules and compared with experiment for σ donation + π
  back-bonding (ferrocyanide reproduced with published parameters;
  ferricyanide qualitatively) and for a band bath (Ni metal XAS, XMCD and
  2p XPS), and for NiO a 5 eV O 2p band reproduces the fluorescence-like
  charge-transfer RIXS that one ligand level misses. Known limits: at most four bath shells (64-bit Fock states), and
  no state-dependent U for the Ni pd⁸ satellite. Non-local screening (several metal sites) is out of scope and is
  the main known limitation (see docs/aim_validation.md).
* f-shell crystal fields from Stevens/Wybourne parameters (today: `cf_matrix`).
* Momentum dependence for clusters beyond a single ion.

## The atomic parameter tables

`src/xas_rixs/atom_data/<El>.json` comes from three upstream tabulations, none
redistributed in its original form:

| quantity | source |
|---|---|
| Slater integrals, SOC | [Crispy](https://github.com/mretegan/crispy) (MIT), Cowan RCN/RCG Hartree–Fock |
| edge energies | Elam, Ravel & Sieber, *Radiat. Phys. Chem.* **63**, 121 (2002), via [XrayDB](https://github.com/xraypy/XrayDB) |
| core-hole widths | Keski-Rahkonen & Krause, *At. Data Nucl. Data Tables* **14**, 139 (1974), via XrayDB |

`python tools/make_atom_data.py` rebuilds them (needs `h5py` and network
access, or `--offline` with a cache). The EDRIXS atom data is the second
source (`param_source='edrixs'`); its edge energies and widths take
precedence where it has them.

## Experimental data and parameter sets

The impurity-model validation relies on published work. Please cite these
papers if you use the corresponding comparisons.

* **Digitised spectra** ([data/digitized](data/digitized/README.md)). These
  were digitised from published figures and are not the original data:
  * Magnuson, Butorin, Agui & Nordgren, *J. Phys.: Condens. Matter* **14**,
    3669 (2002): NiO XAS and RIXS.
  * Taguchi *et al.*, *Phys. Rev. Lett.* **100**, 206401 (2008), as shown in
    Ghiasi *et al.*, *Phys. Rev. B* **100**, 075146 (2019): NiO 2p HAXPES.
  * Hocking, Wasinger, de Groot, Hodgson, Hedman & Solomon, *J. Am. Chem.
    Soc.* **128**, 10442 (2006): Fe cyanides.
  * Chen, Sette, Ma & Modesti, *Phys. Rev. B* **42**, 7262 (1990), as shown in
    van der Laan & Thole, *J. Phys.: Condens. Matter* **4**, 4181 (1992): Ni
    metal XAS and XMCD.
  * van der Laan, Dhesi & Dudzik, *Phys. Rev. B* **61**, 12277 (2000): Ni
    metal 2p XPS.
* **Parameter sets.** Each source is next to its set in
  `examples/aim_examples.py`, with details in
  [docs/aim_validation.md](docs/aim_validation.md):
  * Haverkort, Zwierzycki & Andersen, *Phys. Rev. B* **85**, 165113 (2012).
  * Ghiasi *et al.* (2019).
  * Hariki *et al.*, *Phys. Rev. B* **106**, 205138 (2022).
  * Hocking *et al.* (2006).
  * van der Laan & Thole (1992).
  * The EDRIXS charge-transfer examples.

## Citing

The many-body engine is [EDRIXS](https://github.com/NSLS-II/edrixs)
(Wang *et al.*, *Comput. Phys. Commun.* **243**, 151 (2019)). Please cite it
alongside any result from this package, and credit Crispy and the Elam and
Keski-Rahkonen & Krause tables when using the built-in parameters.

## License

MIT; see `LICENSE`.
