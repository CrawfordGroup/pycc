# PyCC post-Hartree–Fock analytic derivatives — design & status

_Design-of-record and status for the post-HF analytic-derivative-property effort: the MP2
correlation gradient and electric/nuclear second derivatives (polarizability, APT, Hessian) via the
2n+1 route; and the coupled-cluster analytic gradients, relaxed dipoles, polarizabilities, APTs, and
Hessians (CCSD, CCSD(T)) built on the same Z-vector / relaxed-density machinery — all unified behind
the shared `CorrelatedDerivs` base (§9), with CISD now on the same base as well. (An independent
explicit-derivative route cross-checked the 2n+1 suite during development and was then removed; see
§9/Appendix B.) The second-derivative orbital response is now assembled in the reference-document form
(`docs/cc_gradients_orbital_response.tex`, eq:d2E-canon-final); the earlier `rot4`/`Gamrot`
rotate-the-densities form was removed once the doc form was validated (#220). Started 2026-06; this
revision 2026-08 (rewritten from the original chronological plan — milestone history is in the
Changelog appendix). Preceding spin-orbital infrastructure:
`archive/ENHANCEMENT_PLAN_2026-06.md`. Filename retained for the docstring/test references that point
here._

## 1. Status at a glance

MP2 **correlation** analytic derivatives. Every total property splits as **nuclear + reference (HF)
+ correlation**: the correlation part is computed by the method's `CorrelatedDerivs` driver
(`MPderiv` for MP2; §9), the reference part on `HFwfn` (pure electronic), and the nuclear part is a
closed-form geometry/charge term. The `pycc` property facade
(`pycc.dipole`/`gradient`/`polarizability`/`hessian`/`apt`/`aat`) assembles the three into a
`PropertyComponents` (`.total`/`.nuclear`/`.reference`/`.correlation`), for any wavefunction type
(see the property-facade work). All rows below are implemented for **both spin paths** (spin-orbital
and spin-adapted closed-shell RHF), **all-electron and frozen-core**, unless noted.

| Property (derivative) | order | route / method |
|---|---|---|
| dipole  `dE/dF` | 1st | ✅ relaxed dipole (`relaxed_dipole`) |
| nuclear gradient  `dE/dX` | 1st | ✅ `gradient()` (relaxed-density) |
| polarizability  `d²E/dF²` | 2nd | ✅ `polarizability()` |
| APT  `d²E/dF dX` | 2nd | ✅ `dipole_derivatives(route='2n+1-field'|'2n+1-nuclear')` |
| Hessian  `d²E/dX²` | 2nd | ✅ `hessian()` |
| AAT / VCD  `d²E/dB dX` | 2nd | ✅ `atomic_axial_tensors()` (density/overlap form) |
| velocity-gauge APT  `d²E/dp dX` | 2nd | ✅ `velocity_dipole_derivatives()` |

Everything is the **2n+1 route** — the independent explicit-derivative route (originally a
cross-check) was removed in the refactor (§9, PR #194) once the 2n+1 suite was validated; the sole
remaining `route` arguments select the field-vs-nuclear APT variant. Validation is now the SO ==
spatial keystone plus tight finite difference (§4). The AAT and velocity-gauge APT use the
density/wave-function-overlap formulation (unrelaxed densities, no Z-vector); they are orbital-gauge
invariant, with a numerically stable non-canonical default (`gauge=`).

**Reference layer (`HFwfn`).** Gradient, polarizability, APT, Hessian, and AAT are done for
**RHF and UHF**, in both spatial and spin-orbital bases (ROHF orbital response deferred, guarded —
see Roadmap). These supply the reference contribution to every MP2 total property and anchor the
SO machinery through the RHF-forced-to-SO == spatial keystone.

**Coupled-cluster gradients and dipoles.** Analytic nuclear gradients and relaxed electronic dipoles
through the `CCderiv` driver, reusing the MP2 Z-vector / relaxed-density assembly (`_lagrangian`, the
SCF orbital Hessian) with the CCSD/(T) densities and Λ:

| Method | spatial (closed-shell RHF) | spin-orbital (UHF) | frozen core |
|---|---|---|---|
| CCSD `dE/dX` (gradient) | ✅ | ✅ | ✅ |
| CCSD(T) `dE/dX` (gradient) | ✅ | ✅ | ✅ |
| CCSD, CCSD(T) `dE/dF` (relaxed dipole) | ✅ | ✅ | ✅ |
| CCSD, CCSD(T) `d²E/dF²` (dipole polarizability) | ✅ | ✅ | ✅ |
| CCSD, CCSD(T) `d²E/dF dX` (APT) | ✅ | ✅¹ | ✅ |
| CCSD, CCSD(T) `d²E/dX²` (Hessian) | ✅ | ✅¹ | ✅ |

¹ The CC APT and Hessian spin-orbital validation is spin-orbital-on-RHF (closed-shell reference,
CFOUR-anchored); the SO machinery handles UHF, but no open-shell UHF-CC APT/Hessian test exists yet
(the UHF SO-CC *gradient* is tested — `test_078`). The APT and Hessian assemble the orbital response in
the reference-doc form (§9 / #204/#205/#220); MP2 and CISD inherit the same drivers.

The relaxed dipole reuses the gradient's relaxed density: a static field leaves the AO basis fixed
(`S^F = ⟨pq\|rs⟩^F = 0`), so `mu = Tr(D_rel · mu_ints)` — the same `D_rel` (correlation density + `Pco`
+ (T) κ̄ + ov Z-vector), built by the shared `CCderiv._relaxed_density`/`_so_relaxed_density`, that the
gradient contracts with the skeleton integrals. `pycc.dipole(CCwfn)` returns the usual
nuclear/reference/correlation `PropertyComponents`. Validated against a tight finite difference of
pycc's own correlation energy — 5-point O(h⁴), the gradient ~1e-12 and the relaxed dipole a finite
field of `(E_CC − E_SCF)` ~1e-12 — **not** psi4's analytic derivatives (§4). Unlike CCSD — which reuses
the −½Sˣ ov-only Z-vector because
CCSD is invariant to occ–occ/virt–virt rotations — **CCSD(T) uses canonical perturbed orbitals for
the oo/vv blocks** (dependent-pair κ̄, even all-electron) — not from necessity but for cost: this is
Lee–Rendell's route (diagonal (T) density only), ~2/3 the work of Scuseria's equally-correct
non-canonical route (off-diagonal density, one extra N^7 set); see §5 and §7. (During development the
efficient Z-vector route was cross-checked against an independent explicit-derivative route to machine
precision for CCSD; that route has since been removed — §9/#194.)

**Coupled-cluster polarizability.** The static dipole polarizability `α = −d²E/dF²`
(`CCderiv.polarizability`, `pycc.polarizability`) — the first CC *second*-derivative property — via
the asymmetric (2n+1) route: differentiate the relaxed-density gradient a second time in a field
(`α_ab = Tr(dD_rel·μ_a) + Tr(D_rel·rot(U^b,μ_a))`). Done for **CCSD *and* CCSD(T), spatial RHF and
spin-orbital UHF, all-electron and frozen core.** It adds the perturbed amplitudes `dt/dF`, perturbed
Λ `dΛ/dF` (staying in `cclambda`'s `r_L`, no `Y1/Y2`), the perturbed HBAR (analytic product rule), and
the perturbed Z-vector — all first-order responses, no second-order CPHF. CCSD is FD-validated (spatial
`1.8e-12`; SO==spatial keystone `~1e-13`; open-shell UHF vs an energy finite field `~3e-10`). **CCSD(T)**
additionally threads the perturbed (T) intermediates `dt3` (analytic `(dN − t3·dD)/D`), the perturbed
(T) Λ sources `dS1/dS2`, and the perturbed oo/vv dependent-pairs `dP` into `dD_rel`; validated against
the energy second derivative and, definitively, against **CFOUR** (`POLAR − POLARSCF`, matched GENBAS
6-31G) to `~5e-11` on both routes, AE and FC. One subtlety cost real debugging (§8): the perturbed (T) Λ
L2 source must carry the *same* `P_ij^ab` symmetrization that the unperturbed `r_L2` applies to `S2`, so
the (T) source is now passed *into* the shared `r_L1`/`r_L2` residual (via their `s1`/`s2` argument)
rather than corrected afterward. See §8.

## 2. Formulation

Two independent routes reach the same numbers; PyCC implements both.

**Explicit-derivative route** (`derivints.pdf`). Fold the CPHF coefficients `U^x` into the *full*
derivatives of the Fock matrix and the antisymmetrized two-electron integrals, then contract with
the **unrelaxed** densities:

    d_x E_corr = Σ_pq γ_pq d_x f_pq + Σ_pqrs Γ_pqrs d_x<pq||rs>

a single unrestricted sum with all prefactors absorbed into `γ`, `Γ` (at zeroth order this
reproduces `E_corr` with both coefficients 1). The functional is stationary in the amplitudes, so
the density-response terms drop and only the *integral* derivatives remain. Second derivatives
(Eq. 15) differentiate again into first + second perturbed integrals; the second ones (Eqs. 17/18/20)
carry the **second-order CPHF `U^{xy}`** and the orthonormality term `ξ^{xy}` (Eq. 18). Conceptually
simplest; the Hessian solves `U^{xy}` for all `3N(3N+1)/2` nuclear pairs — an `O(N²)` count of
second-order solves.

**Relaxed-density / 2n+1 route** (Gauss–Stanton–Bartlett, JCP 95, 2623 (1991)). The nuclear
gradient

    d_x E = Σ_pq γ^rel_pq f^(x)_pq + Σ_pqrs Γ_pqrs <pq||rs>^(x) + Σ_pq I_pq S^(x)_pq       (G)

uses **skeleton** (fixed-MO-coefficient) integral derivatives `^(x)`, the **relaxed** 1-PDM
`γ^rel` (unrelaxed correlation density + the orbital-relaxation Z-vector), the cumulant 2-PDM `Γ`,
and the energy-weighted density `I`. The Z-vector (Handy–Schaefer, JCP 81, 5031 (1984)) folds the
orbital response in once, so (G) needs no per-perturbation CPHF. **Second derivatives differentiate
(G):** by the 2n+1 rule only **first-order** responses appear — the perturbed relaxed density
`d_x γ^rel`, perturbed energy-weighted density `d_x I`, and a perturbed Z-vector `z^x` (same orbital
Hessian as the gradient, perturbed RHS) — never `U^{xy}`. Hence `O(N)` solves. Each second
derivative differentiates the gradient from one side: polarizability (field/field), APT
(`'2n+1-nuclear'` differentiates the relaxed dipole w.r.t. nuclei; `'2n+1-field'` differentiates
the nuclear gradient w.r.t. the field), Hessian (nuclear/nuclear). Derivation of the perturbed
Lagrangian / Z-vector / relaxed density: `docs/mp2_2n1_perturbed.tex`.

## 3. Architecture

Two one-directional stacks meet at `CPHF`: **`Derivatives` ← `CPHF` ← `HFwfn`** (the reference layer)
and **`CPHF` ← `CorrelatedDerivs` ← {`MPderiv`, `CCderiv`, `CIderiv`}** (the correlation drivers; §9).

- **`Derivatives`** — skeleton MO derivative integrals only (no `U`): `core`, `overlap`, `eri`,
  `dipole` and second derivatives `core2`/`overlap2`/`eri2` (each with `so_*` spin-orbital twins).
- **`CPHF`** — orbital response. Owns `U`; consumes the skeleton integrals. Solves `G U = B` with the
  singlet orbital Hessian `_mo_hessian(kind)`. `Perturbation('field'|'nuclear'|'magnetic', comp)`
  descriptors key the caches so multi-property runs never recompute the expensive nuclear ERI
  derivatives. `perturbed_fock`/`perturbed_eri` (the response-dressed `d_x f`, `d_x<>`, with the
  `ncore`/`canonical` gauge options); `full_U` (full `nmo×nmo` rotation with the core↔active canonical
  block); `nuclear_hessian_skeletons` (raw second skeletons, cached per atom pair); the magnetic /
  momentum engines (`magnetic_ints`/`momentum_ints`) for the AAT / VG-APT. (The second-order-CPHF
  layer that the explicit route used — `perturbed_fock2`/`_full_U2`/`ξ`/… — was removed with that
  route in §9/#194.)
- **`CorrelatedDerivs`** (base) — the method-agnostic orbital response + assembly + the public
  correlation-property API (Lagrangian, dependent-pair rotations, `_orbital_response`/relaxed density,
  perturbed relaxed density, `relaxed_dipole`/`gradient`/`polarizability`/`dipole_derivatives`/
  `hessian`). Holds a persistent full-occupied `CPHF` (`_full_occ_cphf`) so the response caches
  survive across property calls and frozen core runs over the full occupied space. See §9.
- **`MPderiv`** (leaf) — MP2 densities (`MPwfn._(so_)mp2_corr_opdm`/`_tpdm`) and their closed-form
  first-order responses (`_perturbed_t2`, `_perturbed_unrelaxed_densities`); plus the method-specific
  AAT (`atomic_axial_tensors`) and velocity-gauge APT (`velocity_dipole_derivatives`), which are not
  in the base. `MPwfn` exposes thin shims that delegate to the driver.
- **`CCderiv`** (leaf) — the CCSD / CCSD(T) densities + Λ from `ccdensity` (and for (T) the
  densities/Λ from `CCwfn.t3_density`), with the iterative perturbed-T/Λ response as its
  `_perturbed_unrelaxed_densities` hook. Everything else (gradient, relaxed dipole, polarizability)
  comes from the base; it overrides only `polarizability` to add the model/(T)-intermediate guards.
- **`CIderiv`** (leaf) — CISD densities and their first-order (CP-CI) responses via the two density
  hooks, now implemented; `register_deriv(CIwfn, CIderiv)` is active (#216), so `pycc.hessian`/`apt`
  on a `CIwfn` route through the shared base (the transitional `CIwfn` derivative code is retired).

Conventions: spatial methods unlabeled, spin-orbital prefixed `_so_`.

## 4. Validation methodology

- **Oracle = PyCC's own finite difference** (energy / dipole / gradient), *not* Psi4's analytic
  derivatives. Psi4's frozen-core MP2 gradient is inconsistent with its own energy (~7e-6), so it
  is unusable as a reference; PyCC's own-energy FD is the ground truth.
- **Dipole-FD beats energy-FD.** For a second derivative, differencing the analytic *dipole*
  (`α = dμ/dF`, a `1/h` stencil) is ~3 orders tighter (~1e-12) than a second difference of the
  *energy* (`1/h²`, ~1e-9). Use 7-point O(h⁶) stencils.
- **SO == spatial keystone** on a closed shell (~1e-15) — the primary internal consistency check
  (spin-orbital vs spin-adapted must agree exactly).
- **Explicit == 2n+1** (historical) — every second derivative was originally computed both ways and
  agreed to ~machine precision; that cross-check retired the explicit route (§9/#194), leaving 2n+1
  as the sole route with the keystone + FD as the live checks.
- **Sum rules** (FD-free physics checks): acoustic/translational `Σ_A P = 0` (APT), `Σ_B H = 0`
  (Hessian).
- **Gauge-invariant response scalars.** A nuclear/field displacement rotates PyCC's `−½S^x`
  semicanonical gauge relative to the canonical MOs, so raw perturbed amplitudes/densities aren't
  directly FD-comparable; compare `Tr(γ²)`, ||Γ||² instead.
- Geometry Cartesian in **bohr** with `no_com`/`no_reorient`, so a nuclear displacement keeps the
  frame fixed and matches the analytic (bohr) integral derivatives.

## 5. Key subtleties & lessons

- **Frozen-core core↔active relaxed density is a Sylvester equation, not a divide.** The block
  `D^rel_ci = (I'_ci − I'_ic)/(ε_c − ε_i)` is the *canonical* form of `f_cc D − D f_oo = I'_ci −
  I'_ic`. The divide is exact for the unperturbed gradient, but its **derivative** (2n+1
  polarizability etc.) needs the off-diagonal coupling `−∂_x f[co,co] @ D + D @ ∂_x f[o,o]` — a
  field leaves the active-occupied space non-canonical, so the diagonal `∂_x ε` alone is wrong by
  ~7e-7. (Baeck–Watts–Bartlett, JCP 107, 3853 (1997); `mp2_2n1_perturbed.tex` Eq. 12.)
- **The ov `ξ`-seed (explicit frozen-core polarizability).** The second-order ov CPHF reuses the
  first-order Hessian `G`, which maps only the *antisymmetric* ov rotation; but the core↔active oo
  block makes `ξ_ov ≠ 0`, so `U^{ab}_ov` isn't antisymmetric. Seed `U^{ab}_ov = −ξ_ov` before the
  RHS (all-electron `ξ_ov = 0`, a no-op). It hid because first-order Brillouin held for frozen core
  but the validated *dipole* never exercised the `[v,o]` block.
- **Full-Fock `termA` in the perturbed Lagrangian.** The GSB Lagrangian's one-electron term is
  `Σ_q f_uq(D_vq + D_qv)`; its derivative is the full matrix product `∂_x f @ (D + Dᵀ)`, not just
  the diagonal `∂_x ε`. Neutral for MP2's unrelaxed `D` (no ov block) but required for the relaxed
  `D`'s ov/core-active blocks (the 2n+1 APT's `d_F W`). **CC extension (2026-07-09, §8.2):** the CC
  *unrelaxed* `D` **does** have ov/vo blocks (Λ≠T†), so the full-Fock `termA` is required even for the
  unrelaxed-density Lagrangian — i.e. for the perturbed *Z-vector RHS* `dX = ∂(I'_ov − I'_voᵀ)`, not
  only for `d_F W`. Building `dX` by a finite-stencil of the diagonal-ε `_mp2_lagrangian` silently
  drops `df_offdiag @ (D+Dᵀ)` and puts a ~9 % error into the CC polarizability. **Always build the
  perturbed Lagrangian via `MPwfn._perturbed_lagrangian` (full `df`), never a stencil.** Insidious:
  fixed-basis/frozen-MO checks route through the same diagonal-ε Lagrangian and are blind to it; only
  the field-relaxed `perturb_h` oracle (canonical field basis ⇒ `F` diagonal) exposes it.
- **The `rot4` transpose (2n+1 Hessian efficiency).** *(Historical — the `rot4`/`Gamrot`
  rotate-the-densities orbital response was removed in #220 when the Hessian/APT switched to the
  reference-doc orbital-response form; kept for the record.)* Hoisting the `U^Y` skeleton rotations
  off the `O(N²)` pair loop onto the densities used `Σ A·rot(U,B) = Σ rot(Uᵀ,A)·B`. The four-index
  case needed the **transpose** (`rot4(Uᵀ, Γ)`), since `rot4` contracts B's index via U's *first*
  index; `rot4(U, Γ)` was wrong by ~0.35.
- **`mo_tei_deriv2` bra↔ket asymmetry (HF Hessian).** Psi4's two-electron second derivative doesn't
  satisfy `(pq|rs) = (rs|pq)` term-by-term. Same-spin traces absorb it, but the UHF cross-spin
  Coulomb term does not. Fixed at the integral level (`Derivatives.so_eri2` symmetrizes over the
  bra↔ket swap), which also restores atom-pair-swap symmetry → the Hessian is symmetric with no
  global `0.5(H + Hᵀ)`.
- **`occ-starts-at-0` triples audit.** Building the SO Hamiltonian over the *full* MO space (frozen
  core included in the MO list) exposed a latent assumption in the (T)/CC3 triples kernels that the
  active occupied began at index 0 (e.g. `ERI[j,k,v,v]`, `pert[k,v]`). Made relative to the `o`/`v`
  slices (behavior-preserving for `nfzc=0`).
- **(T) uses canonical perturbed orbitals — a cost choice, not a requirement.** The (T) energy is
  invariant to oo/vv rotations through the *full* second-order T₃, so the perturbed-MO gauge is free
  (as for CCSD). pycc follows **Lee–Rendell**: hold the perturbed orbitals canonical, so the oo/vv
  blocks carry dependent-pair rotations `κ̄_ij=(I'_ij−I'_ji)/(ε_i−ε_j)`, `κ̄_ab=(I'_ab−I'_ba)/(ε_a−ε_b)` —
  exactly the frozen-core core↔active `Pco` divide (§ above) generalized to *all* oo/vv pairs (added to
  the relaxed density, coupled into the ov Z-vector RHS via the antisymmetrized ERI) — and the (T)
  density is then needed only on the diagonal. **Scuseria's** non-canonical (−½Sˣ) route is equally
  correct but instead carries the *off-diagonal* (T) density against the off-diagonal perturbed Fock, at
  one extra N^7 set. An early reading — "all-electron ⇒ ΔX=0 ⇒ −½Sˣ suffices with the standard t₃" — was
  wrong: it conflated Lee–Rendell's *degeneracy* threshold with Scuseria's separate formulation. The
  correct picture is a single orbital term `κ̄_pq F^(1)_pq` with κ̄ over *all* pairs (ov = CPHF/Z-vector
  solve; oo/vv = the divides). FD-validated to 1.8e-12 (all-electron) / 1.9e-12 (frozen core). Full
  derivation: `docs/ccsdt_orbital_response.tex`; §7.
- **The off-diagonal (T) `Doo`/`Dvv` is not needed in the canonical gauge.** The `⟨0|L₃[E_ij,T₃]|0⟩`
  oo/vv off-diagonals `t3_density` once built are real density-matrix elements, but they belong to
  Scuseria's *non-canonical* route (contracted there with the off-diagonal perturbed Fock), not to
  Lee–Rendell / Hald et al. In pycc's canonical gauge they are not needed; leaving them in `D_rel`
  corrupts `Tr(D·μ)` while staying invisible to the energy reconstruction (canonical F ⇒ only `diag(D)`
  enters `eone`). So pycc's (T) 1-PDM carries only `{Dov, diag(Doo), diag(Dvv)}`; the oo/vv orbital
  response is the κ̄ above. `diag(Doo)` and `diag(Dvv)` are built together in the ijk loop — the old
  separate abc loop was Lee–Rendell's avoidable extra N^7 set (branch `perf/t3-density-diagonal-doo`).

## 6. Roadmap

- **CC first + second derivatives — done; shared-layer refactor done.** CCSD *and* CCSD(T) analytic
  gradients, relaxed dipoles, polarizabilities, **APTs (#204), and Hessians (#205)** are implemented
  for **spatial RHF and spin-orbital(-on-RHF), all-electron + frozen core**, all on the unified
  `CorrelatedDerivs` base (§9). The **CISD `CIderiv` hooks are implemented and registered (#216)**, so
  MP2, CC, and CISD all run through the base. The second-derivative **orbital response was recast onto
  the reference-doc form and the `rot4`/`Gamrot` path removed (#220)**. **Remaining:** the smaller §9
  follow-ups — hoisting AAT/VG-APT into the base (parked; the real gate is a CC-AAT carryover that does
  not exist yet). (The magnetic-Hessian unification is merged, #209; the `make_t3_density`/
  fold-the-solve-in + solver-knobs UX shipped with the eager-build deriv-object API, #210/#211 —
  `CCderiv.__init__` runs `solve_cc` itself, auto-sets `make_t3_density` for CCSD(T), and exposes
  `e_conv`/`r_conv`/`maxiter`/`max_diis`/`start_diis`.) A test gap remains: no open-shell **UHF-CC
  APT/Hessian** test (the SO CC
  second-derivative tests are RHF-reference).
- **ROHF orbital response — deferred, guarded.** The semicanonical spin-orbital response is UHF-like
  and does not reproduce the restricted ROHF response; `CPHF.solve` raises for ROHF. The CPHF-free
  ROHF HF gradient is unaffected.
- **Perturbed amplitudes in the store (s.14) -- DESIGN, under review.** The s.12/s.13 sweeps moved
  the `nmo^4` tensors to the `DerivStore` but not the active-space (`o^2 v^2`) perturbed amplitudes.
  `CIderiv` keeps two unevictable RAM dicts and the AAT re-solves all `3*natom` nuclear CPCI
  perturbations the Hessian already solved (issue #252).  CISD first; the `CCderiv` half is gated on
  the CC-AAT carryover, like the AAT/VG-APT hoist above.
- Out of scope: 2n+2 / higher-order (cubic-response) economies.

## 7. CCSD(T) gradient — spatial RHF + spin-orbital UHF (design & status)

**Status.** Done and FD-validated for **closed-shell RHF (spatial MOs) and UHF (spin-orbital),
all-electron *and* frozen core** (`pycc.gradient(CCwfn(wfn, model='CCSD(T)'))` through
`CCderiv`/`ccdensity`). The CCSD(T) APT (#204) and Hessian (#205) are also done — they reuse this same
canonical dependent-pair orbital response, now assembled in the reference-doc form (§9 / #220). The
theory below is written for the spatial path; the spin-orbital path is the same construction with
`H.L → <pq||rs>` (see **Spin-orbital** at the end of this section).

**References.**
- **Paper A** — T. J. Lee & A. P. Rendell, *J. Chem. Phys.* **94**, 6229 (1991): closed-shell
  *spatial* CCSD(T) gradient in the Handy–Schaefer Z-vector / effective-density (Gauss–Stanton–
  Bartlett) formulation — pycc's formulation.
- **Paper B** — Hald, Halkier, Jørgensen, Coriani, Hättig & Helgaker, *J. Chem. Phys.* **118**,
  2985 (2003): variational Lagrangian, canonical orbitals — the frozen-core / canonical-orbital guide.

**Why pycc keeps the perturbed MOs canonical.** The triples solve `⟨μ₃|[F,T₃]+[H,T₂]|HF⟩=0` (B-15) is
non-iterative *only because F is diagonal*, so `[F,T₃]` collapses to `D^abc = f_ii+f_jj+f_kk−f_aa−f_bb−f_cc`
(A-5). Non-canonical F ⇒ triples couple ⇒ iterative. So to keep the cheap non-iterative `t₃ = W/D` build,
pycc holds the perturbed orbitals canonical in the oo/vv blocks and carries an explicit **dependent-pair**
rotation there instead of the −½Sˣ gauge. This is a cost choice (Lee–Rendell), not a necessity: Scuseria
keeps the −½Sˣ gauge and instead pays the off-diagonal (T) density plus one extra N^7 set; because the
(T) energy is oo/vv-invariant through the full T₃, both routes yield the same gradient.

**The orbital response (the crux).** CCSD is invariant to occ–occ / virt–virt rotations, so its
gradient uses the −½Sˣ, ov-only Z-vector. **(T) breaks that invariance**, so the canonical perturbed
orbitals acquire dependent-pair rotations
`κ̄_ij = (I'_ij − I'_ji)/(ε_i − ε_j)`, `κ̄_ab = (I'_ab − I'_ba)/(ε_a − ε_b)`
(the Lagrangian asymmetry, Lee–Rendell A-34). This is **exactly the frozen-core core↔active divide
`Pco = (I'[co,o] − I'[o,co]ᵀ)/(ε_c − ε_i)`** already in pycc — **generalized from core↔active to all
oo (i,j) and vv (a,b) pairs** (numerator-gated `|ΔX|<1e-8` for degeneracies), added to the relaxed
density and coupled into the ov Z-vector RHS through the antisymmetrized ERI. Equivalently (Paper B /
`ccsdt_orbital_response.tex`): the only surviving orbital term is `κ̄_pq F^(1)_pq`, with κ̄ over **all**
pairs (ov = the CPHF/Z-vector solve; oo/vv = these divides). `I'` is the (T)-inclusive Lagrangian, so
(T) enters κ̄ only through `I'`.

**The (T) one-particle density** carries only `{Dov, diag(Doo), diag(Dvv)}` in the canonical gauge
(Paper A Eqs 17–19, Paper B Eq 65). The off-diagonal `Doo`/`Dvv` that `t3_density` originally built
(`⟨0|L₃[E_ij,T₃]|0⟩`) are real density elements but belong to **Scuseria's** non-canonical route, not
Lee–Rendell / Paper B; in pycc's canonical gauge they are not used, and leaving them in `D_rel` corrupts
`Tr(D·μ)` while staying invisible to the energy (canonical F ⇒ only `diag(D)` enters). The oo/vv orbital
response is the κ̄ above. Both diagonals are built together in the ijk loop (branch
`perf/t3-density-diagonal-doo`, `t3_density` + `so_t3_density`); the old separate abc loop was the
extra N^7 set Lee–Rendell avoid (~3.3x spatial / ~2.6x SO speedup on the density build).

**Frozen core — no new machinery.** The occupied dependent pairs split into core↔active (carried by
the existing `Pco`, whose `I'` is (T)-inclusive) and active↔active (the generalized oo κ̄), plus the vv
κ̄; the ov-occupied index of the (T) coupling runs over the full occupied space (`ofull`), reducing to
the active space when `nfzc=0`. `Pco` from the (T)-inclusive `I'` **fully captures the (T) core↔active
response** — FD-confirmed to 1.9e-12, no extra core term needed.

**Implementation.**
- `cctriples.t3_density` (a free function returning `(ET, {intermediates})`; `CCwfn.t3_density` is a
  thin delegate-and-cache wrapper, called from the energy code so T3 is built once) yields the (T)
  contributions: the **diagonal** 1-PDM `diag(Doo)`/`diag(Dvv)` (computed directly — `acd,acd->a` /
  `ikl,ikl->i` — not full blocks then filtered) plus `Dov`; the 2-PDM `Goovv/Gooov/Gvvvo`; and the Λ
  residuals `S1/S2` (Paper A's η/γ), added into Λ₁/Λ₂. Housing the builder in `cctriples` (not
  `CCwfn`) keeps the wavefunction from computing density components and avoids a `ccwfn → ccdensity`
  dependency, while preserving the single T3 build.
- `CCderiv.gradient` — `_dependent_pairs(I'[block], ε)` builds the κ̄ divides (numerator-gated); the
  `model=='CCSD(T)'` branch adds κ̄_oo/κ̄_vv to `Drel` and couples them into the Z-vector RHS (ov index
  over `ofull`). Model-gated, so the CCSD path is untouched. Then the standard GSB assembly runs,
  `E^λ = D h^λ + Γ (pq|rs)^λ + I S^λ + Z·(CPHF RHS)`, identical to the CCSD path.

**Validation** (oracle = FD of pycc's own CCSD(T) correlation energy; **not** psi4 — see §4):
- Gradient vs a 5-point O(h⁴) FD, H2O/6-31G: **1.8e-12 all-electron, 1.9e-12 frozen core**
  (h⁴-convergent — the residual is FD truncation, not a real error). Corrects a prior 2.1e-6.
- The (T) density reconstructs `E_corr`, and `Tr(D·μ)` matches a Fock-perturbation FD to ~1e-13 —
  guarding the diagonal-only density against a re-introduced off-diagonal.
- Limit check: CCSD(T)→CCSD (drop the triples) reproduces the CCSD gradient.
- Tests: `test_083` (gradient, all-electron + frozen core, frozen FD references asserted at 1e-11),
  `test_034` (density + dipole).

**How we got here (superseded readings).** The first pass concluded phase 1 could keep the −½Sˣ
ov-only Z-vector unchanged, deferring the dependent-pair terms to a later frozen-core phase, on the
reading that all-electron ⇒ ΔX_mn=0 ⇒ no dependent-pair contribution. That was **wrong**: it took
Lee–Rendell's `|ΔX_mn|<1e-8` *degeneracy* guard for an all-electron cancellation (that cancellation is
Scuseria's separate formulation, which L–R contrast with theirs). A probe (H2O/6-31G) showed
`gradient('ccsd(t)')` off by 2.1e-6 vs psi4; block-wise Fock-perturbation FD localized it to the
off-diagonal oo/vv (T) density — which proved *extraneous* (not a misplaced term), the real fix being
the canonical dependent-pair orbital response above. Also superseded: "ε (A 12–13) is missing" (it is
present — the energy validates it, and adding it explicitly double-counts). Corroborated by the PI's
own Psi4 `relax_I_RHF` (its `delta_I/delta_f_{IJ,AB}` are the κ̄ divides). See Appendix B.

**Spin-orbital (UHF).** The SO path is the same construction with the spin-adapted `H.L` replaced by
the antisymmetrized `<pq||rs>`. `cctriples.so_t3_density` builds the SO (T) density/Λ (its own T3
kernels `t3{c,d}_{ijk,abc}_so`); `ccdensity`/`cclambda` gate the SO (T) 1-/2-PDM and `S1`/`S2` on
`model=='CCSD(T)'`; and `CCderiv._so_gradient` gains the same `model=='CCSD(T)'` branch — `κ̄_oo`/`κ̄_vv`
from `_dependent_pairs` into `Drel`, coupled into the ov Z-vector RHS through the antisymmetrized ERI.
Frozen core rides the SO `Pco` exactly as the spatial path. **Validation** (§4 oracle): closed-shell
SO==spatial keystone **2.3e-13** (6-31G — STO-3G leaves `‖Pvv‖=0`, the minimal-basis trap), frozen-core
keystone **1.4e-13**, and open-shell NH₂ (²B₁, C2v pinned occ / 6-31G) vs a 5-point O(h⁴) FD of pycc's
own SO CCSD(T) energy **3.7e-12**. Tests in `test_083` (open-shell reference hard-wired). ROHF unsupported
(guarded, §6).

**CCSD(T) Hessian/APT — done** on the unified base (#204/#205), with the second-derivative orbital
response in the reference-doc form (#220): the same canonical oo/vv dependent-pair κ̄ (and, under
frozen core, the independent core↔active `P_ci`) enters as the `P^(X)` terms of eq:d2E-canon-final.
(The explicit-route cross-check and its `_gradient_explicit` were removed in #194, so the earlier
"extend `_gradient_explicit` to the (T) dependent-pair" item is moot.)

## 8. CC static dipole polarizability — design & status

**Status.** **DONE for CCSD (2026-07-09) and CCSD(T) (2026-07-17)** in `CCderiv.polarizability()` —
**spatial RHF and spin-orbital UHF, both all-electron and frozen core** — FD- and CFOUR-validated
(§8.4). First CC *second*-derivative property; built before the `CorrelatedDerivs` refactor because
it exercises the perturbed-relaxed-density machinery the shared base will own, without the
nuclear-skeleton complexity of Hessians/APTs. The asymmetric route (below) stays entirely within
`cclambda`'s `r_L` (no `Y1/Y2` response apparatus), with the perturbed HBAR obtained by the analytic
product rule of the `build_H*` block builders (the finite-difference stencil that seeded it during
development has been retired).

**Route: the ASYMMETRIC approach** — differentiate the (already-2n+1) relaxed-density gradient a second
time; exactly the `docs/mp2_2n1_perturbed.tex` formulation, extended to CC by a density swap. Chosen
because Stanton & Gauss (*Recent Advances in Coupled-Cluster Methods*, ch. on CCSD/CCSD(T) second
derivatives, pp. 54–64) show the asymmetric route is the **preferred, unambiguous** choice for
**CCSD(T)**: the (T) correction has no eigenvalue / similarity-transform structure (its `JI` operator
is intrinsically the interchange construction), so the *symmetric* form — which would drop perturbed Λ
— does not apply cleanly. For pure-CCSD same-class properties (polarizability, force constants) the
symmetric form would be ~2× cheaper (it solves perturbed T only, for all perturbations), but a single
(T)-capable formulation uses asymmetric.

### 8.1 Formalism (worked through with the PI, 2026-07-09)

The relaxed (Z-vector) first derivative of the CC energy for a general real perturbation `x` is, with
all perturbation-dependent factors the **bare skeleton** integral derivatives (no CPHF / orbital
response — that is folded into `D_rel` and `W`):

    ∂_x E = Σ_pq D_rel_pq f^x_pq  +  Σ_pqrs Γ_pqrs V^x_pqrs  +  Σ_pq W_pq S^x_pq

`D_rel` = relaxed 1-PDM (Λ-response `D` + orbital-relaxation blocks); `Γ` = 2-PDM; `W = I'(D_rel)` =
energy-weighted density (the generalized-Fock Lagrangian `I'` evaluated at the *relaxed* density).

**All orbital relaxation lives in specific blocks.** The Z-vector `z` (`−z_ai`) enters only
`D_rel,ai`/`D_rel,ia` (density) and `W_ai`/`W_ia`/`W_ij` (energy-weighted density), and **not**
`D_rel,ij`/`D_rel,ab`/`W_ab`/`Γ`. (From `I'_pq = −½[ε_p(D_pq+D_qp) + δ_{q∈occ}Σ_rs D_rs(⟨rp|sq⟩_L+…) +
4Σ⟨pr|st⟩Γ_qrst]`: the ε-term routes `z` into the ov/vo output blocks, the `δ_{q∈occ}` two-electron
term into the vo/oo blocks, and the Γ-term carries none.)

**For an electric field** the AO basis is fixed: `f^{F_a} = −μ_a`, `V^{F_a} = 0`, `S^{F_a} = 0`. Hence
`∂_{F_a} E = −D_rel·μ_a` (the relaxed dipole is `D_rel·μ_a`), and the second derivative is a plain
product rule — no `W·S` term (`S^F=0`), no second skeleton derivatives (`μ` is field-independent):

    α[a,b] = −∂²E/∂F_a∂F_b = (∂_{F_b}D_rel)·μ_a  +  D_rel·(∂_{F_b}μ_a),   ∂_{F_b}μ_a = U^bᵀμ_a + μ_a U^b

with `D_rel` the unperturbed relaxed density (`CCderiv._relaxed_density`), `∂_{F_b}D_rel` its field
response, and `U^b` the first-order CPHF orbital response (`CPHF.full_U`). Only *first-order* responses
appear — no second-order CPHF `U^{xy}` (that layer, `perturbed_fock2`/`_full_U2`/`_xi`, existed only
for the explicit route and was removed with it — §9/#194).

Note the CC unrelaxed density is non-Hermitian (`D_ai ≠ D_ia`, since Λ≠T†), so
`D_rel,ai = D_ai − z_ai` and `D_rel,ia = D_ia − z_ai` differ (MP2 has `D_ai=D_ia=0`, so both are just
`−z_ai`). This asymmetry is real but **washes out of α** — both terms contract against symmetric
quantities (`μ`, and `rot = U^bᵀμ+μU^b`), so only the symmetric part of `D_rel`/`∂D_rel` survives
(verified: symmetrizing changes α by 5.6e-17). It *would* matter for a nuclear perturbation (`S^x≠0`).

### 8.2 The diagonal-ε gotcha (the Phase-1 bug — READ THIS BEFORE PORTING)

`MPwfn._mp2_lagrangian` builds its Fock term as `termA = eps[:,None]*(D+D.T)` — **diagonal orbital
energies only** (`eps = diag(H.F)`), the canonical simplification valid at `F=0`. This is correct for
the unperturbed Lagrangian and for `W`. **But its field derivative is *not* obtained by finite-stencil
of `_mp2_lagrangian`**: a stencil only captures `∂ε = diag(df)`, whereas the true perturbed Lagrangian
needs the **full Fock matrix product** `df @ (D+D.T)` (MP2's analytic `_perturbed_lagrangian` has
exactly this). The omitted piece is `df_offdiag @ (D+D.T)`:

- for **MP2** it vanishes — the unrelaxed `D` fed to the Z-vector RHS has **no ov block**, so the
  off-diagonal `df` has nothing to couple to (this is why MP2 gets away with `_perturbed_lagrangian`'s
  comment "diagonal `d_x eps` suffices for the unrelaxed `D`");
- for **CC** it is nonzero — the unrelaxed `D` **has** `D_ov`/`D_vo`, and the orbital-relaxation
  off-diagonal `df` couples to them. Dropping it put a **~9 %** error into the perturbed Z-vector RHS
  `dX`, hence into `∂D_rel,ov`, hence into α.

Insidious because it survived every self-consistent check: a fixed-basis FD of `dX`, and the frozen-MO
oracle, both route through the same diagonal-ε `_mp2_lagrangian`, so they agree with the (wrong)
stencil — circular. Only the `perturb_h` energy/dipole oracle exposes it, because at a *field-relaxed
canonical* reference the Fock **is** diagonal, so `_mp2_lagrangian` is correct there.

**Rule for the port:** build the perturbed Lagrangian via the analytic full-`df` formula — reuse
`MPwfn._perturbed_lagrangian` (`dA = df @ (D+D.T) + ε[:,None](dD+dD.T)`), density-generic, with the CC
`D`/`dD`/`Γ`/`dΓ` swapped in — **never** a stencil of `_mp2_lagrangian`. This is the natural
`CorrelatedDerivs` shared primitive and is correct for both MP2 (no ov) and CC (ov present) with no
special-casing.

### 8.3 Machinery & mechanics (validated)

**`dD_rel(F_b)` is the unperturbed relaxed-density build (§7 / `_relaxed_density`) differentiated
term by term** — the MP2 `_perturbed_relaxed_opdm` structure ported to CC, **but** with the full-`df`
perturbed Lagrangian of §8.2 and the CC-specific ov/vo unrelaxed blocks retained:
- oo/vv correlation blocks ← perturbed correlation 1-/2-PDM `dD, dΓ` (product rule of `ccdensity`'s
  density builders in the perturbed amplitudes `dt` **and** perturbed multipliers `dΛ`);
- ov/vo ← the **unrelaxed** `dD_ov`/`dD_vo` (CC-only; zero for MP2 — do **not** overwrite them, cf. the
  MP2 template which assigns ov = `−zx`) **plus** the perturbed Z-vector `dz` (solve the SAME orbital
  Hessian `G` with RHS `dX − (dG)·z`; `dX = ∂(I'_ov − I'_voᵀ)` from the full-`df` perturbed Lagrangian);
- frozen core co/oc ← perturbed Sylvester `dP_co = (dI'_co − dI'_ocᵀ − df[co,co]P_co + P_co df[o,o])/Δε`
  (verbatim from MP2; the field's active–active `df[o,o]` makes this non-trivial);
- (T) oo/vv ← perturbed dependent-pair `dκ_oo`/`dκ_vv` (Sylvester-style, from the field-perturbed
  (T)-inclusive Lagrangian).

**New CC machinery (the parts MP2 got for free — its amplitudes are closed-form and Λ=t), all
prototyped and FD-validated:**
1. **Perturbed-T solve** `dt/dF` — iterative (the CCSD Jacobian / linearized residual applied to `dt`,
   RHS from the CPHF-folded perturbed integrals `df`/`deri`, so orbital relaxation is carried; reuse
   `helper_diis` + `r/Dia` denominators). Distinct from `ccresponse.solve_right`, whose X vectors are
   this WITHOUT the orbital-response terms.
2. **Perturbed-Λ solve** `dΛ/dF` — iterative, *linear*, staying in `cclambda` (no `Y1/Y2`): the
   Λ-Jacobian action is `r_L(dΛ) − r_L(0)` (since `r_L` is affine in Λ), and the inhomogeneity is
   `r_L` evaluated with the **perturbed HBAR** + `dL` (unperturbed `G`) plus the explicit `dG·H`/`dG·L`
   product-rule halves for the terms bilinear in `G`. Iterate `dΛ += (B_Λ + Jacobian)/D` like
   `solve_lambda`. **Required by the asymmetric route**; MP2 avoided it only because Λ=t.
3. **Perturbed HBAR** `dHBAR` — needed only to build the perturbed-Λ inhomogeneity. Obtained for **free
   and exact** by a 5-point central stencil of `cchbar` at `(F±hδf, ERI±hδe, L±hδL, t±hδt)`: every CCSD
   HBAR block is a polynomial of degree ≤4 in the step, so the stencil is algebraically exact (confirmed
   to roundoff, `h` vs `h/2`) — no hand-differentiation. (An analytic `dHBAR` could replace it later for
   efficiency, validated against this stencil; not needed for correctness.)
4. **Perturbed correlation densities** `dD, dΓ` — product rule of `ccdensity`'s density builders in
   `dt` and `dΛ`; also exact via the same degree-≤4 stencil of `gradient_densities`.
5. **(T):** field-perturbed `cctriples.t3_density` outputs (`S1/S2`, `Doo/Dvv/Dov`, 2-PDM) from
   `dt1, dt2, df, deri`, and the perturbed (T) dependent-pair.

The perturbed Z-vector `dz/dF` and (for CC) the perturbed Λ are **intrinsic to the asymmetric route,
not removable overhead** — they are all *first-order* responses (no `U^{xy}`). A direct test confirmed
this: zeroing `zx` in `MPwfn._perturbed_relaxed_opdm` shifts the MP2 polarizability by ~0.66 (it is
load-bearing). An earlier draft of this section pursued the *symmetric* "no perturbed Λ/Z" economy;
that is valid for pure CCSD but not for the (T)-capable path, and the Stanton–Gauss argument settled it
in favor of asymmetric. **No detour into / rewrite of the MP2 code is needed** — CC extends the existing
(asymmetric) MP2 machinery by a density swap plus the perturbed-Λ solve.

Reused: the perturbed Lagrangian (density-generic — the orbital-response part), the perturbed
Z-vector and `dP_co` Sylvester logic, and the first-order `CPHF.perturbed_fock`/`perturbed_eri`/
`full_U`. All of this now lives on `CorrelatedDerivs` (§9): the shared
`_perturbed_lagrangian`/`_perturbed_relaxed_density`, driven by each leaf's
`_perturbed_unrelaxed_densities` hook.

**Implementation mechanics (worked out + partly validated 2026-07-09).**
- **Perturbed-amplitude RHS via the residual, no hand-derivation.** `⟨μ|e^{-T}He^{T}|0⟩` is *linear in
  H*, so the field-derivative of the CC residual at fixed `t` is just the residual evaluated with the
  perturbed integrals: `B = CCwfn.residuals(df, t1, t2)` with `H.ERI→deri`, `H.L→dL` swapped in
  (`df=CPHF.perturbed_fock`, `deri=CPHF.perturbed_eri`, `dL=2·deri−deri.swap(2,3)`). **Validated:** with
  the *bare* dipole (`df=μ`, `deri=0`) this reproduces `ccresponse`'s independently-built `pertbar`
  (`Avo`, `Avvoo`) to 1.7e-16 — so the orbital-relaxed RHS is `df/deri` from CPHF instead of bare `μ`.
- **Perturbed-T LHS = the CCSD Jacobian = HBAR·(dt), built from `cchbar`** (the `ccresponse.r_X1/r_X2`
  contraction pattern — method-agnostic, *not* ccresponse-specific; copied into the derivative code so
  it stays self-contained). Solve `dt += (B + HBAR·dt)/D` with `helper_diis`, exactly like
  `solve_right` but with the orbital-relaxed `B`. Same structure for `dΛ` (the linear `r_L1/r_L2`
  operator + a field-perturbed inhomogeneity).
### 8.4 Validation (CCSD + CCSD(T) complete — spatial + spin-orbital, all-electron + frozen core)

Prototype checkpoint ladder, all cleared for CCSD/H2O/STO-3G (spatial, all-electron):

| piece | check | residual |
|---|---|---|
| perturbed-T RHS | == `ccresponse` `pertbar` (bare dipole) | 1.7e-16 |
| perturbed-T LHS | == `solve_right` X (bare RHS) | 1.1e-13 |
| `dt/dF` | fixed-basis FD (integrals along `df`/`deri`) | 2e-9 |
| `dHBAR` | 5-pt stencil exact (`h` vs `h/2`) | ~roundoff |
| `B_Λ` inhomogeneity | FD of `r_L` | 2e-12 |
| `dΛ/dF` | FD (re-solve CC+Λ at perturbed integrals) | 3e-9 |
| **α (all 9 elements)** | **5-pt finite field of the relaxed dipole (Λ→1e-14, F=5e-4)** | **1.8e-12** |

The `1.8e-12` is the FD floor (it scales as `O(F⁴)` between F=5e-4 → 1e-3; an earlier `1.3e-9` was purely
the loose `1e-10` Λ convergence inside `CCderiv.relaxed_dipole`, not a residual error). Two independent
oracles — a 5-point finite field of the relaxed dipole and a 5-point second derivative of `E_corr`
(both via `psi4 perturb_h`) — agree to machine precision, so the oracle is unimpeachable. **The
fixed-basis / frozen-MO checks are necessary but not sufficient** for the orbital-response half: they
route through the diagonal-ε `_mp2_lagrangian` and so are blind to the §8.2 gotcha; the field-relaxed
`perturb_h` oracle is the one that catches it.

**Production validation** (`CCderiv.polarizability()`, `test_084`), all clear:

| path | check | residual |
|---|---|---|
| spatial, all-electron | tight finite field of the relaxed dipole | 1.8e-12 |
| spatial, frozen core | tight finite field | 1.0e-11 |
| off-diagonal (planar HOF/cc-pVDZ) | finite field; `α_xy` large, `α_xz=α_yz=0`, total positive-definite | 2.6e-10 |
| spin-orbital == spatial (AE / FC) | RHF-forced-to-SO keystone | 8.8e-14 / 3.1e-14 |
| open-shell UHF (2-B1 NH2) | energy 2nd-derivative FD (`α_zz`); symmetric, positive | 2.7e-10 |
| CCSD(T) spatial == SO (AE / FC) | SO==spatial keystone (water diagonal, HOF off-diagonal) | ~1e-12 |
| CCSD(T) vs **CFOUR** (water/HOF, AE/FC, spatial + SO) | `POLAR − POLARSCF`, matched GENBAS 6-31G (`test_ccsdt_polarizability_cfour`) | ~5e-11 |

**Phasing:** (1) CCSD spatial all-electron **[done]**; (2) + frozen core **[done]**; (3) + spin-orbital
**[done]**; (4) + (T) **[done]** — spatial + SO, all-electron + frozen core, CFOUR-anchored.

**Validation (production).** For **CCSD**, primary oracle = **finite difference of
`CCderiv.relaxed_dipole`** in a field (`÷h`, ~1e-12; Λ tight) plus the **SO==spatial keystone**. For
**CCSD(T)** the reliable oracles are the **energy second-derivative FD** and **CFOUR**
(`POLAR − POLARSCF`, exactly matched GENBAS basis, ~5e-11); the relaxed-dipole FD is **not** reliable for
(T) — its dependent-pair *numerator* gate (unperturbed side) disagrees with the analytic *gap* gate, so a
symmetry-forbidden near-degenerate pair (`num=0` at zero field, `dnum≠0`) sits below the `1e-8` numerator
gate at the stencil and the FD drops its `dnum/gap` contribution (~1e-4 floor; switching the FD path to
gap-gating recovers ~2e-9). Both (T) oracles cover frozen core.
Debugging oracles (CCSD only, phase 1–3): `ccresponse.solve_right(ω=0)` X-vectors cross-check the
*unrelaxed* `dt/dF`, and `ccresponse.linresp/polarizability(0.0)` the *unrelaxed* CCSD polarizability —
they isolate the amplitude response from the orbital-relaxation delta. **`ccresponse` is never a code
dependency** (it omits orbital response and cannot do (T)); oracle only.

## 9. CorrelatedDerivs refactor — design & status (COMPLETE)

**Motivation.** MP2, CC, and CI each carried a *parallel* copy of the same orbital-response machinery
(Lagrangian, dependent-pair rotations, Z-vector, relaxed-density assembly, gradient and 2n+1
second-derivative orchestration), differing only in the correlated densities. This refactor factors
all of it into one shared base, leaving each method to supply only its densities.

**Status: DONE** (merged PRs #192–#203, 2026-07; CISD hooks landed in #216, 2026-07). MP2, CC, and
CISD all run entirely through the shared base. Two method-specific overlap properties (AAT, VG-APT)
were deliberately left on the leaves (see below).

**Hierarchy.**

    CorrelatedDerivs        # base: orbital response + assembly + public properties (method-agnostic)
    |-- MPderiv             # extracted from MPwfn (closed-form density responses)
    |-- CCderiv             # inherits; iterative T/Lambda density responses
    |-- CIderiv             # CISD densities via CP-CI response; hooks implemented + registered (#216)

**Base owns** (depends only on the densities + reference, not on how they were obtained): the
Lagrangian `I'(D, Gamma)` (`_lagrangian`/`_so_`); the dependent-pair rotations `P`/`dP`
(`_dependent_pairs`/`_perturbed_dependent_pairs` — one canonical copy, gated by the orbital gauge);
the unperturbed orbital response (`_orbital_response`/`_so_`, returning an **`OrbitalResponse`**
namedtuple whose byproducts `z`/`mo_hessian`/`Pco`/`Poo`/`Pvv` the perturbed machinery reuses);
relaxed-density assembly (`Drel = D + Pco + Poo + Pvv − z`) and `_relaxed_density`; the full-occupied
CPHF accessor (`_full_occ_cphf`); the perturbed Lagrangian (`_perturbed_lagrangian`/`_so_`); the
perturbed relaxed density (`_perturbed_relaxed_density`/`_so_`, returning a **`PerturbedResponse`**
`(dDrel, dGam, dW)` from one solve); and the **public correlation-property API** —
`relaxed_dipole`, `gradient`, `polarizability`, `dipole_derivatives`, `hessian` (the `pycc.properties`
facade reaches these by name on the driver). Spatial and spin-orbital throughout.

**Leaves (method-specific), supplied by each subclass:** just two hooks — the unrelaxed densities
`_unrelaxed_densities() -> (D, Gamma)` and their first-order response
`_perturbed_unrelaxed_densities(pert, df, deri, dL) -> (dD, dGamma)`. Each subclass fully owns its
amplitude/multiplier solve (MP2 closed-form; CC iterative T + Lambda(+t3); CISD CP-CI) and hands back
only densities, so the base never sees a Jacobian. A leaf **overrides a public property only to add
method-specific behavior** — the sole case is `CCderiv.polarizability`, which adds the CCSD/CCSD(T)
model and (T)-intermediate guards then defers to `super()`. AAT (`atomic_axial_tensors`) and the
velocity-gauge APT (`velocity_dipole_derivatives`) are **not** in the base — they are overlap /
half-derivative formulations, not the `(Drel, Gam)`-contraction pattern — so they stay on the leaves
(MP2 on `MPderiv`; CISD on `CIwfn`); a future hoist is possible (see Roadmap).

**Orbital gauge.** The occ-occ / virt-virt perturbed-MO gauge is a single base property
`perturbed_mo_gauge` (not per-method capability flags): `'canonical'` for CCSD(T) (the oo/vv
dependent-pair route, §7), `'non-canonical'` otherwise (MP2, CCSD, CISD — invariant, pairs vanish).

**Phasing as executed** (one PR per phase; full MP2 + CC suite green at each):

- **1a/1b/1c** (#192/#193/#194): `CorrelatedDerivs` base; extract `MPderiv` from `MPwfn`; **remove the
  explicit-derivative route entirely** (scaffolding, never meant to persist) + the now-dead
  second-order CPHF layer (`perturbed_fock2`/`_full_U2`/`_xi`/`_d2fock`/…). Default route flipped to
  2n+1.
- **2a/2b/2c** (#195/#196/#197): hoist the Lagrangian, the relaxed-density/Z-vector, and the
  gradient/`relaxed_dipole`.
- **3-conv → 3d** (#198–#202): inherit convergence from the wavefunction (no hardwired cutoffs
  except algorithmic gates); hoist the perturbed Lagrangian (3a), rename Z-vector→`_orbital_response`
  + `OrbitalResponse` record (3b), hoist the perturbed relaxed density + `PerturbedResponse` +
  `_perturbed_unrelaxed_densities` hook (3c), and hoist the 2n+1 orchestration
  (polarizability/APT/Hessian) as **public base methods**, leaves overriding only for guards (3d,
  the "Design-2" naming decision). #202 also carried a `cphf.py` cleanup (orbital Hessian
  `hessian`→`_mo_hessian`; `_full_U`→`full_U`, `_d2int_blocks`→`nuclear_hessian_skeletons`;
  descriptive `_build_rhs_nuclear`/`_skeleton_derivatives`/`_dipole_ov`…; dead `rhs_nuclear` removed).
- **4** (#203): `CIderiv` scaffold — inherits `CorrelatedDerivs`, the two density hooks stubbed
  (`NotImplementedError` + interface/roadmap docstrings), exported but **not** registered
  (`register_deriv(CIwfn, CIderiv)` commented) so CISD stayed on the transitional `CIwfn` path until
  the hooks were implemented and registered in **#216**. #203 also removed the dead `mp2_relaxed_opdm`
  accessor and merged MP2's `_perturbed_densities` into the `_perturbed_unrelaxed_densities` hook.

**Deferred follow-ups (each its own PR):**
- **Done since:** CISD hook implementation + validation + retiring the transitional `CIwfn` derivative
  code (#216); the naming/notation sweep vs `docs/cc_gradients_orbital_response.tex` — the `.tex` and
  the second-derivative orbital-response code were reconciled in #220 (the reference-doc form, `\alloc`
  all-occ limits, `c→d` virtual index). The magnetic-Hessian orbital-Hessian unification is merged
  (#209): one Hessian build + one ov solve shared by the magnetic and momentum responses
  (`_antisym_field_ints` → `solve(kind='magnetic')`).
- **Done since:** the `make_t3_density`/fold-the-solve-in + solver-knobs (convergence/DIIS) UX shipped
  with the eager-build deriv-object API (#210/#211) — `CCderiv.__init__` runs `solve_cc` itself,
  auto-sets `make_t3_density` for CCSD(T), and exposes `e_conv`/`r_conv`/`maxiter`/`max_diis`/`start_diis`.
- **Still open:** hoisting AAT/VG-APT into the base (parked — the real gate is a CC-AAT carryover that
  does not exist yet); and an open-shell **UHF-CC APT/Hessian** test (the SO CC second-derivative tests
  are RHF-reference).

## 10. AO-density skeleton (gradient + Hessian) — IMPLEMENTED

**Status: DONE.** Spatial Hessian (#241), spin-orbital Hessian (#242), and the gradient, both spin
paths (#243). The design below is as-built; the SO fold (s.10.6) and the gradient reuse turned out
simpler than first sketched (the gradient's `ao_tei_deriv1` is fully permutationally symmetric, so
the deriv2 completion + ket-swap are exact no-ops and the same `Gam_eff^AO` builder serves both).
The follow-on that shares `ao_tei_deriv2` between the reference and correlated Hessian is s.11.2 (#245).

### 10.1 Motivation

After the AO-route work (#239) the correlated Hessian Pass-1 (the fixed-density skeleton) holds,
per atom pair, the 9 AO second-derivative blocks (`ao_tei_deriv2`, 9·nao⁴), transforms **one**
Cartesian component at a time to the MO `⟨pq|rs⟩^(XY)` (`eri2_mo_component`), and contracts it with
`Γ`, `D_rel·f^(XY)`, and `I·S^(XY)`. The floor is ≈ 9 AO + 1 MO + `Γ` ≈ 12·nmo⁴ (spatial), and it
pays natom² per-pair MO transforms (CPU).

The `ao_tei_deriv2` block itself (9·nao⁴) is Psi4-forced and cannot be beaten without a Psi4
density-contracted routine. The reducible part is the MO side: transform the *density* to AO once,
not the *integrals* to MO per pair. Goal: floor ≈ 10·nmo⁴ (9 AO + 1 AO-basis effective density),
with one O(N⁵) back-transform in place of the natom² per-pair MO transforms.

### 10.2 The reformulation

Current skeleton scalar (spatial, `_skel_scalar_from`):

    s = D_rel·f^(XY) + Γ·⟨pq|rs⟩^(XY) + I·S^(XY)
    f^(XY) = h^(XY) + Σ_m L^(XY)[p,m,q,m]   (m over full occupied; L = 2⟨⟩ − ⟨⟩_swap)

Split `D_rel·f^(XY)` into one- and two-electron parts:

    D_rel·f^(XY) = D_rel·h^(XY)  +  Σ_pqm D_rel_pq (2⟨pm|qm⟩ − ⟨pm|mq⟩)^(XY)

The two-electron part is a contraction of the second-derivative ERI with a *separable* effective
density built from `D_rel` and the occupied projector `P` (P_ij = δ_ij for i occupied). Fold it into
the cumulant to define an effective 2-PDM (physicist `⟨ab|cd⟩` convention):

    Γ_D[a,b,c,d] = 2·D_rel[a,c]·P[b,d] − D_rel[a,d]·P[b,c]
    Γ_eff        = Γ + Γ_D

Then the whole two-electron skeleton is a single density contraction, and `f^(XY)` is never formed:

    s_2e = Γ_eff·⟨pq|rs⟩^(XY)

The one-electron remainder (`D_rel·h^(XY) + I·S^(XY)`, both OEI, nao², cheap) stays as it is.

### 10.3 Why the raw AO integral works here (completion + ket-swap resolved)

`Γ_D` is *not* bra↔ket symmetric (Coulomb part is, exchange part is not). But the physical
contraction uses the *complete* (fully symmetric) integral, so only the bra↔ket-symmetric part of
`Γ_eff` contributes. Symmetrize once:

    Γ_eff ← ½(Γ_eff + Γ_eff.transpose(2,3,0,1))

`Γ_eff` is now a bra↔ket-symmetric two-particle density, so contracting it with Psi4's **raw**
(bra↔ket-doubled) `ao_tei_deriv2` gives the complete result exactly (the "raw is correct under a
symmetric-density contraction" property, `derivative_integral_permutational_symmetry.tex`). No
`_complete_deriv2`, and no `mo_eri_helper` ket-swap, because we contract the raw AO integral
directly rather than reproducing `mo_tei_deriv2`. This is the clean resolution of the two gotchas
that bit the per-component MO route (§ the ket-swap fix): `_complete_deriv2` was required there only
because `f^(XY)` is a Fock build, not a symmetric-density contraction; folding it into `Γ_eff` and
symmetrizing makes it one.

### 10.4 The assembly

Once, before the atom-pair loop:
1. build `Γ_eff = Γ + Γ_D`, symmetrize over bra↔ket;
2. back-transform to the AO chemist convention of `ao_tei_deriv2` (`Γ_eff^AO[μ,ν,λ,σ]`): one O(N⁵)
   four-index back-transform; the physicist↔chemist and index bookkeeping mirror `eri2`, inverted.

Per atom pair (A ≤ B, unique pairs with transpose fill, as in the SCF Hessian):
- `ao = ao_tei_deriv2(A,B)` (9 raw AO blocks);
- per Cartesian component, `s_2e = Σ Γ_eff^AO · ao[comp]` (an nao⁴ contraction, no transform);
- add the OEI one-electron terms.

Floor = 9 AO + 1 `Γ_eff^AO` ≈ 10·nmo⁴; the per-pair MO transform is gone.

### 10.5 Memory / CPU

- Memory: ~12 → ~10·nmo⁴ (drop the transient MO block and its transform buffer). The 9·nao⁴
  `ao_tei_deriv2` stays the binding floor.
- CPU: one O(N⁵) `Γ_eff` back-transform (once) replaces natom²-worth of per-pair MO transforms. For
  CISD `Γ` is dense (the vvvv block), so `Γ_eff^AO` is a dense nao⁴ and its back-transform is a real
  O(N⁵) step (done once, resident 1·nao⁴).

### 10.6 Subtleties to settle before/while coding

- Occupied projector `P`: full occupied space (core + active), frozen-core aware, matching the
  `ofull` slice in `f^(XY)`.
- Canonical gauge (CCSD(T)): `D_rel` already folds `P_oo`/`P_vv`/`P_co` (it is `D̃`), so `Γ_D` uses
  that `D_rel` directly; confirm no double-count with the Pass-2 orbital-response terms (they are
  unaffected).
- Spin-orbital **[done, spatial-then-SO shipped]**: the SO cumulant is (2nmo)⁴ and `ao_tei_deriv2` is
  spatial, so the SO `Γ_eff` back-transform folds the spin structure onto the *one* spatial AO tensor
  (`_effective_2pdm_ao_so`). The SO fold is simpler than the spatial one: `Γ_D[a,b,c,d] = D_rel[a,c]
  P[b,d]` with **no** factor 2 and **no** explicit exchange, because the SO integral `⟨pq‖rs⟩` is
  antisymmetrized — the antisymmetrization is folded into the *density* (`Γ_a = Γ_eff −
  Γ_eff.transpose(0,1,3,2)`, so it contracts the plain `⟨pq|rs⟩`), and the four same-spin
  combinations back-transform (adjoint of `so_eri2_mo_component`, with the spin-blocked `Ca`/`Cb`) and
  **sum** onto the single spatial `nao⁴` tensor. That summation is the memory win: the SO per-component
  transient falls from `(2nmo)⁴ = 16·nmo⁴` to one `nao⁴` `Γ_eff^AO` built once (measured 16→1 on
  OH/cc-pVDZ). Validated bit-identical to the SO 'ao' route (~1e-17) for CCSD/CCSD(T)/MP2, open-shell
  UHF and closed-shell-in-SO, AE+FC, C1+C2v, psi4 1.9+1.10.
- Back-transform bookkeeping: get the physicist→chemist→AO transposes right; validate by bit-identity
  against the current AO route.

### 10.7 Subsumes HF item (1): shared `ao_tei_deriv2`

Both the SCF *reference* Hessian (#240) and this correlated Pass-1 contract `ao_tei_deriv2(A,B)`
against a density (`D⊗D` for the reference, `Γ_eff^AO` for the correlation). A follow-up can compute
`ao_tei_deriv2` **once** per pair and contract both densities, removing the double `ao_tei_deriv2`
compute a correlated Hessian pays today (separate reference and correlation passes). That is HF item
(1) from the HF-Hessian discussion, folded in naturally.

### 10.8 Validation plan (per the #239 lessons)

- Bit-identity of the assembled Hessian vs the current AO route (`_skel_eri_route`='ao') **and** the
  MO route ('mo'), for **every** method (MP2, CISD, CCSD, CCSD(T)); a one-method green masked the
  CCSD ket-swap bug (CISD/MP2 symmetrize their density).
- Both **C1 and C2v** inputs (C2v exposed the SCF density-basis bug).
- psi4 **1.9 and 1.10** (CI uses conda-forge latest).
- Run the CFOUR-anchored spatial cases explicitly; they run by default, and one green method is not
  enough.

## 11. Facade simplification + reference Hessian in the correlated pass — IMPLEMENTED

**Status: DONE.** Piece B (facade simplification, #244) then Piece A (reference-Hessian sharing,
#245).  As-built notes vs the design below: Piece B went **driver-first** (every property is a public
method on `HFwfn` and the drivers returning `PropertyComponents`; `pycc.X(x)` is a thin wrapper ==
`x.X()`), and the registry/`_dispatch`/`_wfn_of`/`_method_name`/bare-wfn-rejection were deleted (a
bare wfn to the facade now raises `AttributeError`, not the old `TypeError`).  Piece A's reference
skeleton is duplicated inline in the correlated Pass-1 loop and the CPHF response is delegated to
`HFwfn._hessian_response` (the split below); reference block verified bit-identical to the standalone
`HFwfn` electronic Hessian (`test_090` cross-check).

Two changes, done in the order **B then A** (B is a pure structural refactor that establishes the
method A optimizes inside).  Motivation: (i) a correlated Hessian computes `ao_tei_deriv2` (the
single most expensive step) **twice** -- once in the reference `HFwfn`, once in the correlation pass;
(ii) the property facade's dispatch layer is over-general for ~6 properties (a registry,
`getattr`-by-string across two class hierarchies, four type-helpers) yet cannot express the one real
cross-cutting concern (the shared integral), and carries stale transitional branches.

### 11.1 Piece B -- facade simplification (structure; bit-identical, no numbers move)

Each object returns its own `PropertyComponents`; the facade stops orchestrating by string.

- `CorrelatedDerivs` (base -> CC/MP/CI): `hessian()`, `gradient()`, `dipole()`, `polarizability()`,
  `dipole_derivatives()`/apt, `aat` become the public entry points, each returning
  `PropertyComponents(nuclear, reference, correlation)`.  Their current bodies (which return the
  correlation ndarray) are renamed `_correlation_hessian()` etc. -- the correlation math is untouched,
  only relabeled and wrapped (nuclear from geometry, reference from the reference `HFwfn`).
- `HFwfn` grows the matching methods, returning `PropertyComponents` with `correlation = zeros`.
- `properties.py` **deletes** `_dispatch`, `_DERIV_REGISTRY`/`register_deriv`, the bare-wfn `TypeError`
  rejection, `_wfn_of`, `_method_name`, `_correlated`, and the stale "CISD accepted directly / until
  MPderiv is split out" branches (both drivers are registered now).  It **keeps** `PropertyComponents`,
  the `_nuclear_*` helpers, the unit constants, `_specific_rotation`, `report()`, and `_record()` (the
  checkpoint stash, now called by the object methods).
- **UI (chosen: option a):** keep thin `pycc.hessian(x)` ... module-level wrappers for discoverability
  (`return x.hessian()`) *alongside* `x.hessian()`.  The fuller wfn-first sugar (`cc.hessian()` with
  the driver built/cached internally) is out of scope; if ever wanted it is a small per-wfn
  `deriv_class` hook, not a revived global registry.

Result: to read how a CCSD Hessian is assembled you read `CorrelatedDerivs.hessian()` top to bottom --
no string indirection, no registry, no `_wfn_of`.

### 11.2 Piece A -- reference contribution folded into the correlated Hessian (perf)

The reference Hessian is AO-*direct* (no 2-PDM tensor): its 2-electron skeleton is
`2 D D (mu nu|la si) - D D (mu nu|la si)`, einsum-to-scalar (`hfwfn.py`), so the "duplication" is
literally those two `contract()` lines.

- **`hfwfn`**: factor the ao-*independent* CPHF response out of `_hessian_electronic` into
  `_hessian_response()` (and its SO twin).  `hfwfn.hessian()` behavior is unchanged (skeleton loop +
  `_hessian_response()`); this only makes the response callable on its own, for the correlated pass to
  delegate to.  The skeleton stays inline in `hfwfn` (self-contained for the SCF-only user).
- **`correlatedderivs`**, in the existing Pass-1 pair loop: for each pair's already-computed `ao`
  block, add the reference **skeleton** inline -- the two `D (x) D` einsum lines plus the two
  occupied-block OEI traces (`2 tr(h2_oo) - 2 eps_o . S2_oo`), whose inputs are *slices of the
  `core2s`/`ov2s` the loop already holds* (no new integral calls).  Accumulate a reference Hessian
  alongside the correlation one.  After the loop, add `reference_hf._hessian_response()`
  (ao-independent; the same CPHF work the facade already pays today, so no regression).

Net: `ao_tei_deriv2` computed **once** per pair, not twice.  The only duplicated source is the
~5-line skeleton, cross-referenced to `hfwfn` with a comment.  This is the "split" choice (duplicate
the ao-dependent skeleton, delegate the ao-independent response) over full independence, which would
copy ~40 lines of subtle response physics across both spin paths.

### 11.3 Validation

- **B:** every property bit-identical before/after (pure re-wrapping); test churn is the ~20 call
  sites moving `pycc.hessian(deriv)` -> `deriv.hessian()`.
- **A:** correlated Hessian bit-identical, **plus a cross-check test** asserting the reference block
  the correlated pass now produces equals `hfwfn`'s standalone reference Hessian to ~1e-16 (the
  anti-divergence guard for the duplicated skeleton), and the `ao_tei_deriv2` call count halved.
- Both: spatial + spin-orbital, AE + FC, C1 + C2v, psi4 1.9 + 1.10.

## 12. Reference CPHF response from the correlated full-occupied CPHF -- IMPLEMENTED

**Status: IMPLEMENTED** (PR #249, 2026-08-28).  Corrects an assumption in s.11.2.  That section
delegated the ao-independent reference response to `HFwfn._hessian_response()` on the grounds that it
is "the same CPHF work the facade already pays today, so no regression".  True against the pre-#245
baseline, but it classified `_hessian_response` only by what it does *not* need (no `ao_tei_deriv2`)
and never asked what it *does* need: the **first**-derivative MO two-electron integrals, per atom, on
a second wavefunction with a second `DerivStore`.

### 12.1 What is duplicated

`CorrelatedDerivs._reference_hf()` (`correlatedderivs.py:68`) builds `HFwfn(self.wfn.ref, ...)`, a
second `Wavefunction`.  `Wavefunction.derivatives` (`wavefunction.py:404`) is a lazy per-instance
property and `Derivatives.__init__` unconditionally constructs its own `DerivStore`
(`derivatives.py:290`), so nothing links the two.  On the `'aod'` route `correlatedderivs.py:1384`
calls `hf._hessian_response()`, which reaches `CPHF.solve_nuclear` -> `_build_rhs_nuclear` ->
`_skeleton_derivatives` (`cphf.py:329`/`:334`) -> `d.eri(atom)` / `d.so_eri(atom)`, the full `nmo^4`.
The correlated side asks for the same tensors (`correlatedderivs.py:700`, `:911`, `:1369`).

Everything the reference side needs from those integrals funnels through one line
(`cphf.py:339`), the skeleton Fock derivative

    fx = hx + contract('pmqm->pq', w[:, o, :, o])

with `w = 2 gx - gx.swapaxes(2,3)` (spatial) or `w = gx` (spin-orbital).  The full `gx` is then
**discarded** by `_build_rhs_nuclear` (`Fx, Sx, _ = ...`).  Its only consumers, `perturbed_fock` and
`perturbed_eri`, are called exclusively from correlated code (`mpderiv.py:190-191`,
`cideriv.py:94-95`, `correlatedderivs.py:525-526`, `:581-582`); `HFwfn` never calls either.

Note there are **three** CPHF objects, not two: `wfn.cphf` (lazy per-wfn, untouched by the Hessian),
`CorrelatedDerivs._full_occ_cphf()` (`correlatedderivs.py:140`, `CPHF(wfn, full_occ=True)`, the one
the correlated perturbed-integral path actually uses), and `hf.cphf`.

### 12.2 Measurements (2026-08-28)

Cost, from the #248 timing instrumentation: two "two-electron first derivatives (MO)" rows at
**568.6 s** and **599.3 s** self out of a 5912 s cc-pVDZ Hessian (about 10%), the largest serial
block after the two assembly passes.  At STO-3G, 11.4 and 11.6 s of 66.7 s.

Two rejected fixes and the measurements that rejected them:

- **Share the `DerivStore`.**  Unsafe as written: the `'eri1'` key records block *labels*, not the MO
  columns they resolve to (`ctx=('eri'|'so_eri', b1..b4)`, `derivatives.py:955`).  Under frozen core
  the correlated wfn orders spin orbitals `[a-core, b-core, a-occ, b-occ, a-vir, b-vir]`
  (`wavefunction.py:365`) while the all-electron reference HFwfn (`_all_electron`, `hfwfn.py:40`)
  orders `[a-occ, b-occ, a-vir, b-vir]`.  Measured, water/6-31G: the spatial `'all'` tensors are
  bit-identical (maxdiff 0.0) but the spin-orbital ones differ (**maxdiff 0.304**, same shape).  So
  store-sharing would fix only the spatial route and would silently alias the spin-orbital one.
- **Build the reference `fx` through the AO route** (contract `ao_eri1` against the occupied AO
  density, as `_hessian_skeleton` already does for the second derivatives).  This still regenerates
  the AO integrals and recovers only the transform.  Measured, water, atom 0:

  | basis | nao | `ao_tei_deriv1` | `mo_tei_deriv1` | transform share |
  |---|---|---|---|---|
  | cc-pVDZ | 24 | 0.17 s | 0.19 s | 9.1% |
  | cc-pVTZ | 58 | 2.90 s | 3.69 s | 21.4% |
  | cc-pVQZ | 115 | 49.35 s | 77.20 s | 36.1% |

  The share grows roughly linearly in `nao` (about 50% extrapolated at nao = 204), so the AO
  generation, not the transform, is the majority of the duplicated cost.

### 12.3 The fix

`CPHF(wfn, full_occ=True)` sets `o = slice(0, wfn.o.stop)` (full occupied, frozen core included) and
`v = wfn.v`, takes `eps` from the SCF Fock diagonal, and builds its orbital Hessian from the
undifferentiated integrals.  It **is** the all-electron SCF CPHF, not an approximation to it.  The
correlated Hessian already populates its `_U_nuc` / `_B_nuc` / `_F_nuc` / `_S_nuc` for every atom (via
`full_U` -> `_ov_response` -> `solve_nuclear`), and those four caches are exactly and only what the
response expression consumes.

So the reference response is evaluated on the object the correlated driver already built and filled:

- **`cphf`**: add `nuclear_hessian_response()`, holding the single implementation of

      -k [ 2 U^x_ia B^y_ia + S^x_ij F^y_ij + S^y_ij F^x_ij
           - 2 eps_i S^x_ij S^y_ij - S^x_ij S^y_nm W_imjn ]

  with `k = 2`, `W = H.L` (spatial) or `k = 1`, `W = H.ERI` (spin-orbital).  Everything comes from
  this object's own caches plus its wavefunction's Fock diagonal and `oooo` block, so bra and ket are
  guaranteed to be in one consistent orbital ordering.
- **`hfwfn`**: `_hessian_response()` and `_so_hessian_response()` collapse to a call on `self.cphf`.
  SCF-only behaviour is unchanged.
- **`correlatedderivs`**: on the `'aod'` route, replace `hf._hessian_response()` (`:1384`) with
  `self._full_occ_cphf().nuclear_hessian_response()`.  The `'mo'` / `'ao'` opt-out routes keep
  calling `hf._hessian_electronic()` and are unaffected.

Do **not** pass a CPHF object into an `HFwfn` method.  That method reads `eps_o` and the `oooo` block
from `self.H.F` / `self.H.L`, in the HFwfn's ordering, which differs from the correlated ordering in
the spin-orbital frozen-core case.  Owning the expression on `CPHF` is what removes the hazard.

Removed per correlated Hessian: one `mo_tei_deriv1` per atom (AO generation *and* transform), `3N`
reference CPHF solves, and the reference `CPHF._skel` retention entirely.  Nothing is shared between stores,
so the key-aliasing trap above becomes moot for this issue (see s.12.4 for the residual guard).

### 12.4 Adjacent items found, deliberately out of scope

- **`CPHF._skel` retention -- FIXED in this work, after two measurement corrections.**
  `_skeleton_derivatives` cached `(fx, Sx, gx)` per perturbation and nothing ever cleared it.  Two
  numbers I first reported were wrong, both because they were modelled rather than instrumented:

  1. *The retention was 3x larger than a `.nbytes` sum suggests.*  `Derivatives.eri(atom)` returns
     three **views** into one 3-Cartesian buffer, and `np.asarray` does not copy, so each retained
     `gx` pins a whole `3 * nmo^4` buffer -- and each of an atom's three coordinates calls `d.eri`
     separately, getting its own buffer.  Summing `gx.nbytes` counts the view.  **Measured**
     (water/6-31G, 3 atoms): views 9.00 x `nmo^4`, distinct base buffers 9, live **27.00 x `nmo^4`**.
     So the true cost was `3N * 3 * nmo^4 = 9N * nmo^4` per CPHF object.
  2. *The retention bought no reads.*  **Measured** on the same run: the store did 1 compute+write
     and **6 reads per atom** regardless.  The block is generated once per atom by the store; caching
     `gx` in RAM only pinned it.

  **Fix (two parts).**  (a) `_skel` caches only `(fx, Sx)` (`nmo^2` each); the `nmo^4` two-electron
  derivative moves to a new, deliberately uncached `_skeleton_eri(pert)` that reads the store on
  every call, and `perturbed_eri` calls it directly.  (b) `_skeleton_eri` reads a **single
  Cartesian**: `DerivStore.get_or_compute_component` indexes one h5py slab, and
  `Derivatives.eri_component` / `so_eri_component` expose it.  `eri(atom)[cart]` is a *view* into
  the 3-Cartesian stack and pins all of it; the component read returns a standalone `nmo^4`.

  **Measured.**  `_skel` live 27.00 -> **0.11 x `nmo^4`** (`6N * nmo^2`).  Store traffic for the
  first-derivative ERIs, water/6-31G, per atom: **21 x `nmo^4`** originally (with the retention),
  **30** after (a) alone, **18** after (b).  So the pair ends up *below* the original I/O as well as
  removing the retention.  Residency at that call site is `nmo^4`, not `3 * nmo^4`.

  **What it does NOT do: move the peak.**  Phase-resolved peak RSS (sampling RSS against
  `pycc.timing._stack`), water/cc-pVTZ MP2 Hessian: `second-derivative integral terms / skeleton
  contractions` 2.361 GiB (the peak), `density-response terms / response contractions` 2.295 GiB,
  `first-derivative integrals` 1.657 GiB, `perturbed wave functions / perturbed density` 1.570 GiB.
  Pass 1 sets the peak and Pass 2 sits less than one `nmo^4` below it, so nothing on the
  first-derivative side moves the ceiling -- and the Pass 2 loop inversion (3 Cartesians -> 1, at the
  cost of 3x the `dGam` reads) was rejected for the same reason.

  **The real floor: `ao_tei_deriv2`.**  Psi4's `ao_tei_deriv2(atom1, atom2)` returns all nine
  Cartesian-pair components in one call, with no per-component entry point, so `9 * nao^4` is forced
  from outside.  On the spatial route `nao ~ nmo`, so for closed-shell RHF (the manuscript case) that
  is `9 * nmo^4` and a `1 * nmo^4` ceiling is not reachable for the nuclear Hessian.  Two
  qualifications: it is `nao^4`, so on the spin-orbital route (`nmo = 2 nao`) the block is only
  ~0.56 of one `nmo^4` and the correlated tensors are the pole instead; and it is Hessian-specific,
  so gradients, polarizabilities, APTs and AATs are unaffected.  Lowering it needs an upstream
  per-component Psi4 API or an assembly that never forms the pair block; **PI has set that aside.**

- **Four-index tensors held in RAM (audit, PI request) -- three of four REMOVED here.**  PI's rule
  (2026-08-28): four-index derivative quantities belong in the `DerivStore`, not in memory, because
  a run generates far too many of them for a RAM cache to pay, so any code relying on a memory-cache
  hit is suspect.

  | where | what | disposition |
  |---|---|---|
  | `CPHF._skel` | pinned `9N * nmo^4` (see above) | **removed**: caches `(fx, Sx)` only |
  | `Derivatives._d2int` | 9 second-derivative `nmo^4` blocks per atom pair, accumulating | **removed**: the dict *and* the `cache` parameter are gone, so it cannot be selected at all |
  | `DerivStore._ram` | every tensor the store would have written, unbounded | **removed**: the store is mandatory and disk-only; missing h5py raises `PyCCError` |
  | `Derivatives._d1_atom` / `_d1_cache` | one atom's first-derivative blocks | **removed**: it was the store-disabled branch of `_eri_cached`, unreachable once the store is mandatory |
  | `CPHF._mag_int`, `CPHF._mom_int` | `(U, dF, dERI)` per `(axis, ncore, gauge)`; `dERI` is a full `nmo^4` | **removed in s.13**: `(U, dF)` stay in RAM, `dERI` moves to the store |
  | `CIderiv._cpci_ints_cache` | `(dF, dERI, U)` per perturbation; for `'nuclear'` the `dERI` is already store-backed | **removed in s.13**: caches `(dF, U)`; `dERI` via the uncached `_cpci_eri` |

  What `dERI` is, since the naming misleads: it is the derivative of the **two-electron integrals**
  with respect to a magnetic field or vector potential, arising entirely through the orbital
  relaxation.  The perturbing operator is one-electron and does not move the basis functions, so the
  *skeleton* 2e derivative is exactly zero and only the `U`-dressing survives
  (`_antisym_field_ints`).  It is therefore `perturbed_eri` with its skeleton term zero -- same
  shape, same role.  Its nuclear/field analogue already lives in the store under `'deri'`; the
  magnetic and momentum members of the family were never moved.  Consumers: `mpderiv.py:376`,
  `cideriv.py:99,102`, i.e. the MP2/CISD AAT and VG-APT paths.

  Removing the store's in-memory mode also removed `DERIV_STORE_ENABLED` and the `PYCC_DERIV_STORE`
  env var (`PYCC_DERIV_STORE_DIR` remains).  Rationale: silently memoizing in RAM turns a bounded
  disk cache into an unbounded memory one, i.e. an OOM kill instead of a readable error, and h5py is
  a declared runtime dependency.  Test fallout: `test_097` dropped two now-impossible `skipif`
  guards, and `test_094` was rewritten -- two of its tests existed only to cover the RAM path and a
  third compared a disk Hessian against a RAM one, which no longer has an oracle; it now asserts the
  h5py requirement and that a correlated Hessian drives its tensors through the store with
  basis-distinct `eri1` keys.  That last check is weaker than the bit-identity it replaces.

- **Block-label keying.**  Even with nothing shared, `ctx=('eri', b1..b4)` describes the request
  rather than the result.  A cheap fingerprint of the coefficient blocks handed to `mo_tei_deriv1`
  (plus the spin-orbital scatter positions) would make the key describe the tensor.  Worth doing as a
  guard, not as a performance change.
- **`Derivatives._mo` resolves `'o'` as `C[:, :wfn.no]`, not `C[:, wfn.o]`** (`derivatives.py:913`),
  so it includes the frozen core and drops the top active occupied for a frozen-core wavefunction.
  Harmless today because every spatial block-label caller is in `hfwfn.py` (all-electron), and the
  spin-orbital sibling (`derivatives.py:934`) correctly uses `wfn.o`.  Fix or assert before any
  correlated code asks for a block-label spatial derivative.

### 12.5 Validation

- Correlated Hessian **bit-identical** before and after, spatial + spin-orbital, AE + FC.  The
  reference block is the quantity that moves route, so assert it against `HFwfn._hessian_response()`
  directly.  Already verified out of tree on water/6-31G: max abs difference **0.0** (spatial FC,
  spatial AE, SO AE) and **2.5e-16** (SO frozen core).
- The SO frozen-core case is the one that matters: the `o` / `v` slices coincide but the occupied
  ordering differs, and the response term is a full trace over the occupied space, hence invariant.
  That case is the regression test for the whole design.
- Keep the existing `test_090` reference cross-check (s.11.3) green, and add a call-count assertion
  that `mo_tei_deriv1` runs once per atom, not twice.

## 13. The AAT / VG-APT four-index RAM caches -- DESIGN + IMPLEMENTED

**Status: DONE** (branch `perf/aat-vgapt-ram-caches`).  Closes the two entries left open by the
s.12.4 audit, under the same rule: four-index derivative quantities belong in the `DerivStore`, not
in memory.  Unlike the Hessian, where s.12 could not move the peak because `ao_tei_deriv2` sat above
it, the AAT / VG-APT path never calls `ao_tei_deriv2`, so these caches sit near the top.

### 13.1 What they held (measured, direct `.nbytes`, not RSS)

Per **single** property call on a fresh driver (water/6-31G, 3 atoms):

| | entries | 4-index | 2-index |
|---|---|---|---|
| CISD `aat()` `_cpci_ints_cache` | 12 = `3N + 3` (9 nuclear, 3 magnetic) | `12.00 * nmo^4` | 24 `nmo^2` |
| CISD `apt(gauge='velocity')` `_cpci_ints_cache` | 12 = `3N + 3` (9 nuclear, 3 vecpot) | `12.00 * nmo^4` | 24 `nmo^2` |
| `CPHF._mag_int` (AAT) | 3 | `3.00 * nmo^4` | 6 `nmo^2` |
| `CPHF._mom_int` (VG-APT) | 3 | `3.00 * nmo^4` | 6 `nmo^2` |

Running both properties on one driver accumulates to 15 and 3+3; that sharing is the cache working
as designed, not a leak.  Every entry holds exactly one `nmo^4` plus two `nmo^2`.

**Peak context** (phase-resolved peak RSS, sampling RSS against `pycc.timing._stack`; script
`scratchpad/phase_aat.py`).  MP2 `aat()` + `apt(velocity)`, water: **cc-pVTZ** peak = baseline +
`15.47 * nmo^4`; **cc-pVQZ** (nmo = 115) peak = baseline + `11.09 * nmo^4`, with phase plateaus at
6.08 / 7.08 / 8.08 / 9.08 / 11.05 / 11.09 -- integer steps, i.e. the growth really is `nmo^4` arrays
being added one at a time.  The coefficient FALLS with basis size (fixed overhead divided by a
growing `nmo^4`), so use the larger-basis figure and treat ~11 as an upper bound.  The `6.08`
plateau is `_mag_int` + `_mom_int` themselves.

### 13.2 The two fixes

- **`CIderiv._cpci_ints_cache`**: `_cpci_ints` now returns `(dF, U)`, both `nmo^2`.  The `nmo^4`
  `dERI` moves to a new uncached `_cpci_eri(pert, gauge)`.  Motivation: of the nine `_cpci_ints`
  call sites, **eight want `U` alone**; only the CPCI solve wants `dERI`.  Nothing is recomputed --
  the `'nuclear'` branch reads `CPHF.perturbed_eri`, already `DerivStore`-backed under `'deri'`
  (so those entries were a RAM copy of a tensor on disk), and the field branches read the magnetic /
  momentum engines.
- **`CPHF._mag_int` / `_mom_int`**: split by cost and size.  `(U, dF)` (`nmo^2`, costing the CPHF
  solve) stay in RAM so a repeat property call still skips the solve; `dERI` (`nmo^4`, costing four
  `nmo^5` contractions) is persisted to the store under `'deri_field'`, keyed `(kind, axis)` with
  ctx `(ncore, gauge)`.  New shared helpers `_field_ints` / `_field_eri`; new public
  `magnetic_eri` / `momentum_eri`.  `magnetic_ints` / `momentum_ints` now return a **2-tuple**
  (arity change; all six in-tree consumers updated -- 4 in `mpderiv`, 2 in `cideriv`).
  `DerivStore.read` was added: a read for an entry the caller has already guaranteed, raising
  `KeyError` rather than accepting a builder that could never run.

### 13.3 Result (measured)

Four-index tensors held in RAM per single property call: **`(3N + 3) * nmo^4` -> none** (CISD
`aat()`), **`3 * nmo^4` -> none** (MP2 `aat()`).  For a ten-atom molecule at `nbf = 224`
(`nmo^4` = 18.75 GiB) that is ~620 GiB and ~56 GiB removed respectively.  The repeat-call benefit
survives: a second `aat()` on the same driver still runs **zero** engine builds.

Cost: the magnetic / momentum `dERI` are now written to disk, which the store did not previously
hold -- `3 * nmo^4` per kind of new store traffic on the first call, plus a read per use.  Against
four `nmo^5` contractions to rebuild, that is clearly the right trade, but it is new disk usage
rather than a pure removal (unlike the CPCI nuclear entries, which duplicated something already
stored).

**The s.12.4 audit is now closed: no four-index derivative tensor is held in memory anywhere in the
derivative machinery.**

## 14. Perturbed amplitudes in the DerivStore -- CISD first -- DESIGN + IMPLEMENTED

**Status: IMPLEMENTED for CISD** (branch `fix/cpci-nuclear-gauge`); the `CCderiv` half stays
deferred (s.14.7).  Source: issue #252 and its addendum comment.  This section
records what was independently verified against the source, where the proposal in the issue should
change, and what is deferred.

The rule from s.12/s.13 was "four-index derivative quantities belong in the `DerivStore`, not in
memory."  Both sweeps were carried out against the `nmo^4` tensors.  The **active-space** perturbed
amplitudes (`o^2 v^2`) are also four-index and were not swept up with them.

### 14.1 The gap: three drivers, three strategies

| driver | perturbed amplitudes | mechanism |
|---|---|---|
| `MPderiv` | `pt2` -> **DerivStore** | `get_or_compute('pt2', ...)`, `mpderiv.py:219` |
| `CIderiv` | `dc1,dc2,dc0v` **and** `dt1,dt2` -> **two RAM dicts** | `_cpci_cache` / `_cpci_raw_cache`, `cideriv.py:293-322`; never evicted |
| `CCderiv` | `dt1,dt2` + `dl1,dl2` -> **neither** | computed inline, `ccderiv.py:121-146` |

Verified: `ccderiv.py` contains **zero** `store.` calls and no cache dict.

No rationale for the omission was found in the commit history, in this document, in
`docs/TIMING_PLAN_2026-08.md`, or in inline comments.  For contrast, where a non-caching decision
*was* taken it is documented: `cideriv.py:71-79` records `_cpci_eri` as "Deliberately uncached"
with its reasoning.  Treat this as an omission, not a decision.

### 14.2 Why the CISD AAT re-solves what the Hessian already solved

This is a routing fact, not a cache-eviction accident, and it follows from the source:

- The **Hessian** reaches the CPCI solve through the base: `_perturbed_relaxed_density`
  (`correlatedderivs.py:487`) calls `_perturbed_unrelaxed_densities`, whose CISD implementation
  calls `_solve_cpci_ints` **directly** (`cideriv.py:63`), bypassing `_solve_cpci` and therefore
  its cache.  Only the *contraction* of the amplitudes survives, persisted as the `'resp'` group
  `('dDrel','dGam','dI')` (`correlatedderivs.py:630`).
- The **length-gauge APT** (`route='2n+1-nuclear'`) wants exactly those `'resp'` records, so it
  hits the store and runs no CPCI at all.
- The **AAT** needs the raw `dc1`/`dc2` for the state-vector overlap `<dPsi_R|dPsi_H>`.
  `compute_Icc_AATs` (`cideriv.py:392-407`) loops over all `3*natom` nuclear perturbations through
  `_aat_dc_normalized` -> `_solve_cpci`.  `dDrel`/`dGam` cannot be un-contracted back into
  amplitudes, so every nuclear perturbation is solved a second time.
- The **velocity-gauge APT** then hits `_cpci_cache`, which the *AAT* populated, so only its three
  vecpot solves run.  The cache works; it is simply never populated by the Hessian.

The two solves are reached with the same inputs (verified, not assumed):

| | Hessian (`_perturbed_relaxed_density`) | AAT (`_cpci_ints` / `_cpci_eri`) |
|---|---|---|
| CPHF source | `_full_occ_cphf()` | `_full_occ_cphf()` |
| `ncore` | `o.stop - wfn.no` | `ci.o.stop - ci.no` (same) |
| `canonical` | `perturbed_mo_gauge == 'canonical'` -> `False` | parameter default -> `False` |
| `df` | `perturbed_fock(pert, ncore, canonical=False)` | `perturbed_fock(pert, ncore)` |
| `deri` | `perturbed_eri(pert, ncore, canonical=False)` | `perturbed_eri(pert, ncore)` |
| `imaginary` | `False` | `False` for `pert.kind == 'nuclear'` |

That equality holds **for the default gauge only**.  The `canonical` row is `False` on both sides
because `perturbed_mo_gauge` is `'non-canonical'` for CISD; on a driver with `_gauge_override =
'canonical'` the two sides diverge, which is why s.14.6 makes `_cpci_ints` follow its driver before
any record is shared.

### 14.3 Measurements

**Not instrumented here.**  The figures below are from the runs reported in issue #252 (ARC, owl;
pycc `main` @ `960aee9`; 3-chloro-1-butyne, 224 bf, 10 atoms), quoted with their job ids so they
can be re-checked.

CISD(FC)/cc-pVTZ VCD, job 909338, 28.1 h total.  CPCI solve counts by stage:

| stage | CPCI solves |
|---|---|
| Hessian | 30 nuclear |
| length-gauge APT | none |
| AAT | 3 magnetic + **30 nuclear (repeat)** |
| velocity-gauge APT | 3 vecpot only |

Stage wall times from the same run:

| block | wall |
|---|---|
| CISD Hessian (total) | 56814 s |
| -- of which perturbed wave functions | 40164 s |
| length-gauge APT | 5049 s |
| **atomic axial tensors** | **35186 s** |
| velocity-gauge APT | 3619 s |

The AAT is the largest block after the Hessian, and most of it is the repeat.

Sizes, MP2(FC)/cc-pVTZ VCD, job 906856.  Per perturbation the store holds `deri` (18.76 GB) and
`resp`/`dGam` (18.76 GB); an amplitude record would add 0.059 GB, i.e. **0.16%**.  Store high-water
on that run was 2362 GB over 39 perturbations.  So the disk cost of the fix is noise.

Independent size check (this session, arithmetic only, not a run): frozen-core cc-pVTZ for
C4H5Cl gives `o = 14`, `v = 201`, so `o^2 v^2 * 8 B` = **63 MB**, consistent with the quoted 59 MB.
Two live copies (`dc2` and `dt2`) over 39 perturbations is 4.9 GB, consistent with the quoted
4.6 GB of unevictable `CIderiv` RAM.

### 14.4 Two source facts, and what the gauge arguments actually select

**(a) `dc` is an exact linear function of `dt`, under a single formula for both branches.**
`cideriv.py:276-289`:

```python
dc0  = ci._cisd_dn0(dt1, dt2)
# imaginary (magnetic / vecpot):     dc0v = 0.0 ; dc1 = n0*dt1          ; dc2 = n0*dt2
# real      (nuclear / field):       dc0v = dc0 ; dc1 = dc0*c1 + n0*dt1 ; dc2 = dc0*c2 + n0*dt2
```

Because `dc0v` is **zero** in the imaginary branch, `dc = dc0v*c + n0*dt` reproduces *both*.  The
rebuild therefore needs no `imaginary` flag and no branch: given `(dt1, dt2, dc0v)` plus the
wavefunction-level `c1`, `c2`, `n0` (already resident, not per-perturbation), `dc1`/`dc2` are two
array expressions.  Storing `dc2` alongside `dt2` would store the same information twice.

`dc0v` is itself strictly redundant -- it is `_cisd_dn0(dt1, dt2)` for a real perturbation and
exactly `0.0` for an imaginary one, and `pert.kind` (part of the key) says which.  It is stored
anyway because it is 8 bytes and recomputing it costs two contractions over `o^2 v^2`.  That is the
only sense in which the record is not minimal.

**(b) `canonical` and `orbital_gauge` are the same physical choice, applied to different
perturbation kinds.**  This matters for the keying (s.14.6), and the two names are a standing source
of confusion.  There are four `Perturbation` kinds, and the two arguments partition them by
**reality**, not by nuclear-vs-field:

| kind | argument | type | reached through |
|---|---|---|---|
| `'nuclear'` | `canonical` | `bool` | `perturbed_fock` / `perturbed_eri` / `full_U` |
| `'field'` (static electric) | `canonical` | `bool` | same three (`correlatedderivs.py:901`, the `'2n+1-field'` APT route) |
| `'magnetic'` | `orbital_gauge` | `str` | `magnetic_ints` / `magnetic_eri` |
| `'vecpot'` (linear momentum) | `orbital_gauge` | `str` | `momentum_ints` / `momentum_eri` |

So `canonical` covers the **real (Hermitian)** perturbations and `orbital_gauge` the **imaginary
(anti-Hermitian)** ones.  It is NOT "nuclear vs field": the static electric field goes through
`canonical`.

Underneath they are one rule.  Both decide how to fill the **redundant oo/vv blocks of the
perturbed-orbital matrix `U^x`**, which the CPHF equations leave undetermined whenever the
correlation energy is invariant to oo/vv rotations.  Only the value of the non-canonical rule
differs:

| perturbation | non-canonical | canonical |
|---|---|---|
| nuclear | `U_ij = -1/2 S^(x)_ij`, **nonzero** (the basis functions move) | `d f_ij/dx = 0` |
| electric field | `U_ij = -1/2 S^(x)_ij = 0` (`S^(x) = 0`) | `d f_ij/dF = 0` |
| magnetic / vecpot | within-space rotations set to **0** (`S^B = 0`) | `d f_ij/dB = 0` |

One rule, three cases; it collapses to zero in the last two because the basis functions do not
depend on the field.  `full_U`'s own docstring records this ("For an electric field `S^(x) = 0`, so
the oo/vv blocks vanish").

For the imaginary perturbations specifically, `magnetic_ints` (`cphf.py:658-682`) solves the CPHF
for the **ov** block only; the oo/vv blocks are genuinely free.  `'non-canonical'` (the default)
zeroes the redundant within-space rotations and fills only the non-redundant core<->active-occupied
block from the canonical condition, avoiding the near-degenerate divides of the fully canonical
choice; `'canonical'` fills every oo/vv block from `d_B f_pq = 0`.  **The assembled AAT is invariant
to the choice** (the `aat` facade marks `orbital_gauge` expert-only, "for verification/debugging"),
but the individual `dt1`/`dt2`/`dc1`/`dc2` are **not**.

**GIAO caveat.**  The magnetic row is degenerate only because PyCC uses a common gauge origin, so
the basis functions do not depend on `B` and `S^B = 0`.  With GIAOs, `S^B` would not vanish, the
oo/vv blocks would stop being free, and `orbital_gauge` would acquire physical content rather than
being a numerical-stability knob.  That is a reason to carry it in the key explicitly rather than
lean on today's invariance.

**Two naming warts, recorded rather than fixed here.**  (i) Same vocabulary, two parameter names,
two types: `canonical` is a `bool`, `orbital_gauge` a `str` taking `'canonical'`/`'non-canonical'`,
and `CorrelatedDerivs.perturbed_mo_gauge` is a third spelling (a `str` that
`_perturbed_relaxed_density` converts to the `bool`).  (ii) The defaults differ by path:
`canonical` defaults to `False` but is driven by `perturbed_mo_gauge` (so `True` for CCSD(T)), while
`orbital_gauge` defaults to `'non-canonical'` everywhere and is never driven by the driver.
Unifying them is a wider change than this section and is deliberately out of scope.

### 14.5 Proposed change: a separate `'cpci'` group, for **every** perturbation

The addendum proposes extending the `'resp'` group from `('dDrel','dGam','dI')` to
`('dDrel','dGam','dI','dt2','dt1','dc0v')`.  **Prefer a separate store group**, for three reasons:

1. `'resp'` is owned by the **base** (`CorrelatedDerivs._relaxed_response`,
   `correlatedderivs.py:617-632`) and is shared by all three drivers.  Its member list would have
   to become method-dependent, and the amplitudes would have to be threaded up from
   `_perturbed_unrelaxed_densities` through `_perturbed_relaxed_density` to `_relaxed_response`.
   That is base surgery for a leaf-specific quantity.
2. There is already a precedent for the separate-key shape: `MPderiv`'s `pt2` is its own key,
   written inside `_perturbed_t2_stored` (`mpderiv.py:200-221`), not folded into `'resp'`.
3. It keeps the change inside `cideriv.py`, which keeps the blast radius on a leaf and leaves the
   MP2 and CC paths bit-identical.

**Store every perturbation, not only the nuclear ones (PI, 2026-10-03).**  An earlier draft of this
section persisted only the `3N` nuclear records, on the grounds that the Hessian never solves the
magnetic or vecpot ones so there is nothing to *share* with them.  That reasoning was wrong, because
it only considered property-to-property sharing.  The field records are shared **call to call**:
a second `aat()` on one driver currently hits `_cpci_cache` for its 3 magnetic records, and a second
`apt(gauge='velocity')` for its 3 vecpot records.  Dropping the RAM caches while persisting only the
nuclear records would therefore be a **regression against today's behavior**, not merely a missed
future opportunity.  Persisting all of them preserves what the caches already buy, and costs
6 extra records of `o^2 v^2` = ~378 MB at cc-pVTZ against a 2362 GB store (0.016%).

Record shape, following the self-contained-record principle that `'resp'` already embodies (`dGam`
is the four-index member, `dDrel`/`dI` the `nmo^2` companions that make the record usable):

| member | shape | cc-pVTZ |
|---|---|---|
| `dt2` | `o^2 v^2` | 63 MB |
| `dt1` | `o x v` | 22 KB |
| `dc0v` | scalar | 8 B |

`dt1` and `dc0v` would not qualify on their own, but without them the record is not reconstructible
(see s.14.4(a)).  They cost 0.04% over the four-index member.

Mechanics:

- **Write** in `CIderiv._perturbed_unrelaxed_densities` (`cideriv.py:57-67`), which is where the
  Hessian's solve already happens, via `store.get_or_compute_group('cpci', pert, ...)`.
- **Read** in `CIderiv._solve_cpci` (`cideriv.py:293-322`), replacing the RAM lookup; rebuild
  `dc1`/`dc2` from `(dt1, dt2, dc0v)` with the single formula in s.14.4(a).
- **Delete** `_cpci_cache` and `_cpci_raw_cache`; `_cpci_raw` (`cideriv.py:319-322`) then reads the
  store too.

### 14.6 Keying

**One member, uniformly.**  A `'cpci'` record's identity is the wavefunction, the perturbation, and
**the perturbed-MO gauge that produced its own `dF`/`dERI`**:

    ctx = (self._uid, perturbed_mo_gauge)

There is no asymmetry between perturbation kinds.  An earlier draft of this section keyed
magnetic/vecpot records on *both* gauges; that was wrong (PI, 2026-10-03).

**Why one member is sufficient and two is wrong.**  `_solve_cpci_ints` (`cideriv.py:131`) takes no
gauge argument.  Its inputs are `(dF, dERI)` plus wavefunction-level state only (`ci.c1`, `ci.c2`,
`ci.H.F`, `ci.H.ERI`, `ci.Dia`, `ci.Dijab`, `ci.eci`, `_normalized_amplitudes`, `_cisd_densities`).
*All* gauge dependence enters through `dF`/`dERI`, and each perturbation kind draws those from
exactly one source:

| kind | `dF` / `dERI` from | carries |
|---|---|---|
| `'nuclear'`, `'field'` | `perturbed_fock` / `perturbed_eri` / `full_U` | the **real**-perturbation gauge |
| `'magnetic'`, `'vecpot'` | `magnetic_ints` / `momentum_ints` (+ `_eri`) | the **imaginary**-perturbation gauge |

So a magnetic record is bit-identical regardless of the real-perturbation gauge, and a nuclear
record is bit-identical regardless of the imaginary one.  Putting both in either key would not merely
waste space: it would cause a **spurious miss**, re-solving a record whose value had not changed.
Concretely, carrying the imaginary gauge in the nuclear key would make an
`aat(perturbed_mo_gauge='canonical')` cross-check miss on all `3N` nuclear records and re-solve every
one of them, removing exactly the saving this section exists to deliver; carrying the real gauge in
the magnetic key would discard the 3 magnetic records whenever the driver's nuclear gauge changed.

**Naming (PI, 2026-10-03).**  The single vocabulary is **`perturbed_mo_gauge`**, a `str` taking
`'canonical'`/`'non-canonical'`, replacing the `canonical` bool at the CPHF level and
`orbital_gauge` on the `pycc.aat` / `pycc.apt` facade.  The parameter appears in **two** places
because there are two independent *choices* to make, not two concepts: see s.14.4(b).  That rename
is its own change (it is a public API change with 21 explicit test call sites) and is not part of
this one.

**The two values must stay independently settable.**  They serve unrelated purposes: the real-
perturbation gauge is method-driven and cost-motivated (canonical for CCSD(T), which lets the (T)
contributions to Doo/Dvv come from diagonal oo/vv blocks and saves an O(N^7) step), while the
imaginary one is stability-motivated.  Measured (2026-10-03, CISD AAT, 6-31G, all-electron, two
*antiparallel* HF related by a C2 axis so the F 1s cores are symmetry-equivalent and split only by
exponentially decaying overlap):

| system | core-core gap | max abs AAT(canonical) - AAT(non-canonical) | max abs AAT |
|---|---|---|---|
| bonded C2H2 (control) | 2.9e-3 | 4.4e-13 | 6.1e-2 |
| R = 10 bohr | 1.1e-8 | 3.4e-9 | 8.1e-2 |
| R = 20 bohr | 3.6e-15 | 2.1e-7 | 1.6e-1 |
| R = 30 bohr | 1.2e-13 | 3.3e-7 | 2.4e-1 |

The AAT is gauge-invariant, so the entire discrepancy is numerical error: once the cores are
degenerate, the canonical choice loses five to six significant figures (1.3e-6 relative at
R = 20) and does so **silently**, returning a finite plausible number rather than raising.  Tying the
two values together would force a future CCSD(T) AAT onto that choice, since CCSD(T) wants canonical
perturbed MOs for the cost reason above.  Note the degeneracy needs the equivalent heavy centers to
be both symmetry-related *and* weakly coupled: bonded equivalent atoms (acetylene) are fine.

**`_uid` is NOT needed, and should be dropped (audited 2026-10-03).**  Unlike `CCwfn` (CCSD vs
CCSD(T) on one wavefunction), a `CIwfn` fixes its model at construction and
`CIderiv.__init__(ciwfn)` takes no other argument, so the only per-driver variability is
`_gauge_override` -- which `perturbed_mo_gauge` in the ctx already captures.  Measured on
water/STO-3G by comparing `(dt1, dt2, dc0v)` from two independently built drivers:

| perturbation | varying | max abs diff |
|---|---|---|
| nuclear | two fresh drivers, same settings | **0.0 (bit-identical)** |
| nuclear | `perturbed_mo_gauge` | 4.0e-2 |
| nuclear | the imaginary-perturbation gauge | 0.0 |
| magnetic | two fresh drivers, same settings | **0.0 (bit-identical)** |
| magnetic | `perturbed_mo_gauge` | 0.0 |
| magnetic | the imaginary-perturbation gauge | 4.5e-1 |

Rows 1 and 4 say `_uid` separates nothing; rows 2 and 6 say the gauge member separates exactly what
needs separating; rows 3 and 5 confirm the single-member key above.  So the ctx reduces to

    ctx = (perturbed_mo_gauge,)

following the `'pt2'` precedent (`mpderiv.py:200-216`) of keying by what actually varies.  The
payoff is real and the usage pattern is the natural one: `pycc.hessian(pycc.CIderiv(ci))` followed
by `pycc.aat(pycc.CIderiv(ci))` builds two drivers, which with `_uid` in the key would share
nothing and re-solve every perturbation.

Note the measurement above is **post-fix**: before the `_cpci_ints` prerequisite below, row 2 read
0.0 as well, i.e. the driver's gauge had no effect on the AAT's nuclear solve at all.  `'resp'`
keeps `_uid` regardless, since it is base-owned and `CCderiv` genuinely needs it.

**A one-line prerequisite: make the AAT's nuclear solve follow its driver.**  Today
`_cpci_ints`'s nuclear branch calls `perturbed_fock(pert, ncore)` and `full_U(pert, ncore)` and lets
the gauge fall to its `'non-canonical'` default, while the Hessian path passes the driver's own value
(`correlatedderivs.py:525-526`).  On a driver with `_gauge_override = 'canonical'` the two paths
therefore solve CPCI from **different** integrals.  Both are individually valid (the assembled
properties are gauge-invariant, which is what `test_079`/`test_082` check), so today this is merely
redundant work.  Share one record between them and it becomes wrong.

Fix (IMPLEMENTED 2026-10-03, branch `fix/cpci-nuclear-gauge`): pass the driver's
`perturbed_mo_gauge` in the nuclear branch of **both** `_cpci_ints` *and* `_cpci_eri` -- they must
move together, since `dF` and `dERI` have to come from one gauge -- and add it to the per-driver
`_cpci_ints_cache` key, because `_gauge_override` can change it between calls on one driver.

This made a new invariance testable for the first time: with the gauge previously ignored on that
path, "the AAT is invariant to the perturbed-MO gauge" held trivially and guarded nothing.  Measured
after the fix (water/STO-3G, correlation blocks, all-electron and frozen-core): AAT 3.4e-12 /
1.8e-12 and VG-APT 1.7e-11 / 5.3e-12 against max values of ~2.7e-2 and ~8.4e-2.  Added as
`test_cisd_aat_perturbed_mo_gauge_invariance` (test_081) and
`test_cisd_vg_apt_perturbed_mo_gauge_invariance` (test_080), siblings of the existing
*magnetic*-gauge invariance tests in those modules and named to match
`test_cisd_{lg_apt,hessian}_perturbed_mo_gauge_invariance` in test_079/test_082.

**Status of the `_gauge_override` hazard (checked 2026-10-03).**  The hook is live but the dangerous
combination is not exercised.  Its only callers are two CISD gauge-invariance tests,
`test_079_cisd_lg_apt.py:187` and `test_082_cisd_hessian.py:190` (documented at
`correlatedderivs.py:1157`); nothing in the library sets it.  Both set it on a **fresh driver**, so
`_uid` already keeps those records apart.  The unexercised combination is one driver with
`_gauge_override = 'canonical'` on which both `hessian()` and `aat()` are called.

### 14.7 Why `CCderiv` is deferred

Proposal 2 of the issue, persisting `CCderiv`'s `(dt1, dt2, dl1, dl2)`, has **no measurable payoff
today**:

- CC has no AAT and no velocity-gauge APT, so the "a later consumer re-solves what the Hessian
  already solved" argument, which is the whole case for CISD, does not apply to it.
- `CCderiv._perturbed_unrelaxed_densities` is reached **only** from the `'resp'` builders
  (`correlatedderivs.py:528` and `:583`), which are already store-backed.  CC amplitudes are
  therefore already computed once per (perturbation, driver).
- The only other CC amplitude call site is `_response_density` (`ccderiv.py:1116/1120`), which
  solves *field* perturbations at frequency `omega` against a zero ERI derivative.  Those are
  different records that this one could not serve.

So persisting them would add `2 * o^2 v^2` per perturbation of store traffic and save nothing until
CC AATs exist.  **Gate the CC half on the CC-AAT work**, which is the same gate s.6 already records
for the AAT/VG-APT hoist.

### 14.8 What this does not address

- **`_cpci_ints_cache`** (`cideriv.py:110-118`) holds `(dF, U)` per `(pert, gauge)`.  These are
  `nmo^2`, so they do not violate the four-index rule; about 29 MB over 39 perturbations at
  `nmo ~ 215`.  **Leave it alone**; it is the cache that makes a repeat property call skip the CPHF
  solve, exactly as s.13.2 decided for `_mag_int`/`_mom_int`.
- **The dominant store cost is untouched.**  `deri` and `dGam` are 18.76 GB each per perturbation;
  the amplitude record is 0.16% of that.  This change is about wall time and RAM, not store size.
- **AAT progress instrumentation.**  At cc-pVTZ the AAT is a single ~10 h block that prints a
  banner and then a result, which on job 907345 was indistinguishable from a hang for >12 h.
  `docs/TIMING_PLAN_2026-08.md` notes that instrumentation "stops at the Hessian path".  Adding
  per-perturbation progress lines there is a separate, small, and worthwhile item.

### 14.9 Validation plan

- **Numerical invariance is the primary test.**  The CISD AAT and VG-APT must be bit-identical
  before and after, since the change only avoids recomputing a quantity, and the existing AAT and
  VG-APT tests are the oracle.  Run the CISD derivative suite plus `test_091`.
- **A cross-property sharing test**, in the spirit of
  `test_mp2_hessian_transforms_once_per_atom_631g`: on one `CIderiv`, compute the Hessian and then
  the AAT, and assert that the AAT runs **zero** nuclear CPCI solves.  Count by instrumenting
  `_solve_cpci_ints` entries rather than by parsing output.
- **A repeat-call test** (the behavior the earlier draft of s.14.5 would have broken): a second
  `aat()` on the same driver must run **zero** CPCI solves of any kind, and a second
  `apt(gauge='velocity')` likewise.  This is what `_cpci_cache` buys today, so it is a regression
  guard rather than a new guarantee, and it is the test that fails if the magnetic/vecpot records
  are left out of the store.
- **An isolation test**: a second `CIderiv` on the same wavefunction must still solve, confirming
  `_uid` does its job.
- **A gauge-independence test** for the key (s.14.6): each record must be keyed on the gauge that
  produced it and on no other.  (i) An `aat` run at a non-default *imaginary*-perturbation gauge,
  after a Hessian, must still **hit** all `3N` nuclear records (they did not change) while its own
  3 magnetic records **miss** against a prior default-gauge `aat()` (they did).  (ii) The mirror:
  changing the *real*-perturbation gauge must miss the nuclear records and hit the magnetic ones.
  Together these prove the key carries exactly one gauge member and the right one.
- **A driver-consistency test**: with `_gauge_override = 'canonical'`, the AAT's nuclear solve must
  see the driver's gauge rather than the parameter default, which the `_cpci_ints` prerequisite in
  s.14.6 makes true by construction.
- **RAM**: assert that `CIderiv` has no `_cpci_cache`/`_cpci_raw_cache` attributes after the
  change, so the caches cannot quietly return.

### 14.10 Result (measured)

Implemented as `_cpci_record` / `_cpci_dc` / `_cpci_ctx` in `cideriv.py`.  Both consumers go through
the one store-backed record: the base's hook (`_perturbed_unrelaxed_densities`, which hands in the
`df`/`deri` it already built) and the AAT / VG-APT overlap code (`_solve_cpci`).  `_cpci_cache` and
`_cpci_raw_cache` are gone; `_cpci_ints_cache` stays (`nmo^2`, s.14.8).

CPCI solves counted by instrumenting `_solve_cpci_ints`, water/STO-3G (3 atoms, so 9 nuclear):

| | before | after |
|---|---|---|
| Hessian | 9 nuclear | 9 nuclear |
| AAT after a Hessian | 9 nuclear + 3 magnetic | **3 magnetic** |
| AAT repeated, same driver | 0 (RAM cache) | 0 (store) |
| AAT on a second driver, same wavefunction | 12 | **0** |

So Hessian-then-AAT falls from 21 solves to 12; the repeat-call benefit the RAM caches gave is
preserved; and the second-driver case is new (the `_uid` drop, s.14.6).

**The VG-APT was covered without separate work, and gains more than the AAT.**  It reaches the
amplitudes through `_aat_dc_normalized` -> `_solve_cpci`, so it reads the same record.  Previously
the "3 vecpot solves only" figure in s.14.3 held *only because an AAT had run first* and populated
`_cpci_cache`; a standalone `apt(gauge='velocity')` re-solved all `3N` nuclear.  It now reads the
Hessian's records whether or not an AAT ran.

**New cost to watch.**  The AAT calls `_aat_dc_normalized` once per nuclear perturbation in each of
its four sectors (`compute_Icc`/`Iphic`/`Iphiphi`/`Icphi`).  Those were free RAM lookups after the
first sector and are now four disk reads of `o^2 v^2` each: 4 * 3N * 63 MB at cc-pVTZ, ~7.5 GB for
a ten-atom molecule.  Expected to be noise against a multi-hour block, but it is new traffic and
should be measured rather than assumed -- see the instrumentation item in s.14.8.

## 15. Coupled-cluster atomic axial tensors -- IMPLEMENTED

**Status: IMPLEMENTED** (CCSD, spatial path), 2026-10-22.  Source: Eq. (39) of the CC-VCD draft,
`~/iCloud/manuscripts/cc_vcd/theory.tex` (`\label{eq:result}`), which is Eq. (35) of
`cc_aat_derivation.tex`.  Validation plan and results: `docs/archive/cc_aat_validation_plan.md`.
Tests: `test_104`.

### 15.0 One correction to the design below, and the validation outcome

**The orbital-orbital block is a commutator.**  Not an amendment to Eq. (39), which is written in
terms of the overlaps themselves and needs none: the commutator falls out of expanding it.  The
error was in this document's own translation to matrix algebra (the s.15.1 spellings, now
corrected), which dropped the `i` and so assumed the two overlaps transform alike.  Orthonormality gives
`<d_x phi_p|phi_q> = -<phi_p|d_x phi_q>`, so the nuclear overlap `M_R = U^R + half_S^T` is
antisymmetric (measured 5.9e-15).  The magnetic one is not: with `C^H = i C U` and real orbitals
the same condition reads `U_pq = U_qp`, so `M_H` is symmetric once the `i` is stripped (measured
6.7e-16).  Hence

    <d_R phi_p|d_H phi_q> - <d_H phi_p|d_R phi_q> = -i ( M_R M_H - M_H M_R )

Contracting `M_R^T M_H - M_H^T M_R`, which is what copying the nuclear side's spelling from
`cideriv.py` produces, gives the anticommutator instead.  That was the only implementation error;
it broke both gauge invariances (3.5e-2 and 5.9e-2) and nothing else caught it.

All five tests of the validation plan pass: two-electron against CISD (3.2e-14), size intensivity
(R^-2 to 1.4e-9 relative at 1e5 bohr), the translational sum rule (4e-12), invariance in both gauge
conventions (5.4e-13), and the amplitude block against the response code (3e-7 extrapolated).  The sum rule is
independently confirmed on the externally validated CISD code (1.1e-12), so it is verified rather
than merely self-consistent; that needed the correct imaginary-perturbation density, the
**antisymmetrized** one-sided object `T - T^T`, where the symmetrized `T + T^T` that
`_perturbed_cisd_corr_opdm` builds is the right object for real perturbations only.  Open items
recorded there: the R^-2 residual's attribution, and MP2's sum rule, which still fails and is most
likely a reconstruction problem in that test's RHS rather than in `mpderiv.py`.

### 15.1 What Eq. (39) asks for

With `x = R_{lambda,alpha}` (nuclear) and `y = H_beta` (magnetic field), the electronic CC AAT is

    2 I^lambda_{alpha,beta}
      =  SUM_mu ( lambda^R_mu t^H_mu  -  lambda^H_mu t^R_mu )                      [term 1]
       + SUM_pq D^R_pq <phi_p|d_H phi_q>  -  SUM_pq D^H_pq <phi_p|d_R phi_q>       [term 2]
       + SUM_pq D^(0,0)_pq ( <d_R phi_p|d_H phi_q> - <d_H phi_p|d_R phi_q> )       [term 3]

Three structural facts make this cheaper than it looks:

- **No two-particle density.**  The `Gamma` block cancels identically in the antisymmetric
  combination `S_xy - S_yx`.  This matches what the CISD code already does: `compute_Iphiphi_AATs`
  contracts the 1-PDM only.
- **The ingredients are the same five objects the existing AAT code uses**: perturbed amplitudes,
  perturbed 1-PDMs, the unperturbed 1-PDM, and the two half-derivative overlaps.
- **The term structure is exactly the existing four-sector decomposition.**  Mapping onto
  `cideriv.py`:

  | Eq. (39) | CISD sector | contracts |
  |---|---|---|
  | term 1 | `compute_Icc_AATs` | perturbed amplitudes, both perturbations |
  | term 2 | `compute_Icphi_AATs` + `compute_Iphic_AATs` | `D^x` against the other side's `U^y` |
  | term 3 | `compute_Iphiphi_AATs` | `D^(0,0)` against `U_H^T @ U_R_eff` |

The half-derivative overlaps already have established spellings in the tree:

    <phi_p|d_R phi_q>  ->  M_R = U^R + half_S^T   (half_S = derivatives.overlap_half(A)[cart])
    <phi_p|d_H phi_q>  ->  i U^H                  (no half_S: S^(B) = 0 without GIAOs)

**These two do not transform alike, and the spellings above hide it** because the stored `U^H` has
its `i` stripped at the operator.  `M_R` is real antisymmetric; `U^H` is real **symmetric**
(orthonormality reads `<d_x phi_p|phi_q> = -<phi_p|d_x phi_q>`, which for `C^H = i C U` with real
orbitals gives `U_pq = U_qp`).  Any term quadratic in the overlaps must therefore expand the bra
conjugation explicitly rather than reuse the nuclear side's index pattern -- see s.15.0.

### 15.2 What CCderiv already has

More than the PI's framing suggests.  The perturbed-T and perturbed-Lambda solvers exist **and are
already exercised with a magnetic perturbation**:

- `_perturbation_ints('m')` returns the magnetic-dipole integrals with the `i` factored out,
  `np.real(-1.0j * H.m[x])` -- **the same convention `CPHF._field_ints` uses**
  (`hop = np.asarray(-1.0j * op[axis]).real`).  So the pure-imaginary nature of `m_beta` is already
  handled, identically, on both sides of the tree.
- `_response_density(op_ints, omega, label)` already drives `_perturbed_amplitudes` **and**
  `_perturbed_lambda` with that operator, at `omega = 0` as a special case, on both the spatial and
  spin-orbital paths.  `optical_rotation` is a live consumer.

**The one real difference** is which perturbed integrals go in.  `_response_density` deliberately
uses the **bare** operator ("no perturbed two-electron integrals, no CPHF folding -- the
orbital-unrelaxed field derivative"), which is correct for dynamic response.  Eq. (39) needs the
**orbital-relaxed** magnetic perturbation, i.e. `dF^H` and `dERI^H` from `CPHF.magnetic_ints` /
`CPHF.magnetic_eri` -- exactly what `CIderiv._cpci_ints` / `_cpci_eri` already pass to the CPCI
solve.  Both halves exist; they have never been connected.

### 15.3 The piece that is missing, and it is on the nuclear side

Term 1 needs `t^R` and `lambda^R` as well as `t^H` and `lambda^H`.  `CCderiv` computes the nuclear
ones inside `_perturbed_unrelaxed_densities` and **throws them away**, keeping only the contracted
densities:

    dt1, dt2 = self._perturbed_amplitudes(df, deri, dL, hbar, label=label)
    dl1, dl2 = self._perturbed_lambda(df, deri, dL, dt1, dt2, hbar, lam, ...)
    return self._perturbed_correlation_densities(dt1, dt2, dl1, dl2, lam, dt3=dt3)

This is precisely the CISD situation before #255, and the fix is the same: persist them.  **It is
also proposal 2 of issue #252**, which s.14.7 deferred on the explicit grounds that "CC has no AAT
or VG-APT, so persisting its amplitudes would add storage and save nothing until CC AATs exist."
**Building CC AATs is the event that opens that gate.**  The CC record is
`(dt1, dt2, dl1, dl2)` rather than CISD's `(dt1, dt2, dc0v)`, keyed the same way
(s.14.6: one gauge member, the gauge that produced the record).

Note `_uid` **is** required in the CC key, unlike CISD: CCSD and CCSD(T) drivers on one `CCwfn`
genuinely differ, which is the original reason `'resp'` carries it.

### 15.4 Proposed layout in ccderiv.py

Mirroring `cideriv.py` so the two read alike and a later hoist (s.15.6) is mechanical:

1. **`_cc_amplitude_record(pert, gauge)`** -- the store-backed `(dt1, dt2, dl1, dl2)` for one
   perturbation, built from the orbital-relaxed perturbed integrals.  Dispatches on `pert.kind`:
   nuclear via `CPHF.perturbed_fock`/`perturbed_eri`, magnetic via `magnetic_ints`/`magnetic_eri`,
   vecpot via `momentum_ints`/`momentum_eri` (s.15.5).  This is the single new primitive.
2. **`_perturbed_unrelaxed_densities`** rewired to read that record rather than solve inline, so the
   Hessian/APT path and the AAT path share one solve, exactly as `_cpci_dc` does for CISD.
3. **Four sector methods** named to match CISD: `compute_Icc_AATs`, `compute_Icphi_AATs`,
   `compute_Iphic_AATs`, `compute_Iphiphi_AATs`, each looping `3N` nuclear perturbations with the
   three magnetic ones hoisted out of the loop.
4. **`_correlation_aat(gauge)`** summing the four, with the per-sector timers and
   `_nuclear_step` progress lines the other drivers now have (#256).
5. **`aat(origin, orbital_gauge)`** -- the thin facade delegator, matching `MPderiv.aat`.

Nothing in `properties.py` changes: `pycc.aat` already dispatches on `_correlation_aat`, so CC
appears in the facade the moment the method exists.

**Keep the CC record `float64` throughout.**  The `i` of the magnetic / vecpot operators is
stripped at the operator (`CPHF._field_ints`), so every quantity on every perturbation kind is
real.  `cideriv.py` used to carry this data in `complex128` containers with identically zero
imaginary parts; **PR #259 removed that**, so it is now a correct template to copy from, and
`ccderiv.py`, `mpderiv.py` and `correlatedderivs.py` were already clean.  Nothing to avoid here
any more, but do not reintroduce it.

### 15.5 VG-APT: a parameter swap, as the PI says

Confirmed.  `CPHF` already exposes `momentum_ints`/`momentum_eri` in exact parallel to
`magnetic_ints`/`magnetic_eri`, and `CIderiv`'s VG-APT sectors are structurally identical to its
AAT sectors with `Perturbation('vecpot', g)` in place of `Perturbation('magnetic', b)`.  If
`_cc_amplitude_record` dispatches on `pert.kind` from the start, the VG-APT costs four more sector
methods and no new physics.

### 15.6 Hoisting into correlatedderivs (the PI's item 4)

Sound, and the draft supports it: "For a real CI-type wave function Eq. (39) reduces to twice
Eq. (27) of Ref. Krishnan2026:density."

The base currently has **two** leaf hooks (`_unrelaxed_densities`, `_perturbed_unrelaxed_densities`).
Eq. (39) needs **one more**: the per-perturbation amplitudes and multipliers for term 1.  Terms 2
and 3 are already served by the existing two.  So the hoist is a natural extension of the
established "leaf supplies densities, base supplies assembly" split, not a new pattern.

Two cautions before committing to it:

- **MP2's current AAT is a different formulation** (the gauge-invariant folded density of PR #170),
  not a specialization of Eq. (39) in its present form.  Moving MP2 onto Eq. (39) is a
  *reformulation*, and must reproduce the existing MP2 AAT numbers to their current validated
  tolerance, not merely run.
- **Do the hoist last.**  Get CC AATs working and validated against something external first.  A
  simultaneous new-method-plus-refactor would leave a disagreement ambiguous between the two.

### 15.6a Unify all three leaves onto the antisymmetric form -- PLANNED (PI 2026-10-23)

**Decided, not now.**  Generalize the MP2, CISD and CCSD AATs *and* velocity-gauge APTs to the
antisymmetric formulation CC uses -- **full density derivatives rather than half-derivatives** --
and put the result in **one location** in `CorrelatedDerivs` rather than separately on each leaf.

Why it is cheap.  The PI's reading is that the generalization costs essentially nothing extra for
MP2 and CISD, and the CC side is already in the shape the base wants: `CCderiv` now has the four
blocks parameterized by perturbation kind (`_mixed_overlap_tensor`), so the AAT and the VG-APT are
two two-line entry points over one implementation, where `cideriv.py` carries eight near-identical
sector methods and `mpderiv.py` another two sets.  Hoisting the parameterized version removes
roughly three duplicated implementations, not one.

What the hoist has to respect:

- **One more hook, and the leaves already implement it.**  Terms 2 and 3 are served by the
  existing `_unrelaxed_densities` / `_perturbed_unrelaxed_densities`; term 1 needs the
  per-perturbation amplitude response, as a **bra-side / ket-side pair**.  The multipliers are
  *not* a separate leaf concept (PI 2026-10-23): for MP2 and CI the bra side is the amplitude
  itself, and only CC has a distinct `Lambda`.  All three leaves already have the method under
  different names -- `MPderiv._perturbed_t2_stored`, `CIderiv._cpci_record`,
  `CCderiv._cc_amplitude_record` -- so the hook is an agreement on one name and shape, not a new
  obligation.
- **One conversion rule, applied in two places.**  For a real perturbation the bra side equals the
  ket side; for an imaginary one it is minus the ket side once the `i` is stripped.  In term 1
  that collapses the antisymmetric difference to twice the plain overlap, which is why CISD's
  `Icc` is a plain overlap; measured at two electrons, CC's term 1 is exactly `2 x` CISD's `Icc`
  (ratio 2.000000000, difference 1.4e-14), while CC's own multipliers stay distinct there
  (`|dl1 - dt1|` = 5.2e-3 on a 6.5e-3 amplitude scale).  In term 2 the same rule is the
  symmetrized `T + T^T` against the antisymmetrized `T - T^T` below.
- **The imaginary-perturbation density is the ANTISYMMETRIZED one-sided object**, `T - T^T`, where
  a real perturbation gives the symmetrized `T + T^T` that `_perturbed_cisd_corr_opdm` builds.
  This is exactly the conversion the half-derivative leaves need, and it is already derived and
  verified (`docs/archive/cc_aat_validation_plan.md`, test 3: at two electrons `T - T^T` reproduces CC's `D^H`
  to 1.3e-13).  `_build_Dtilde` is CISD's `T`.
- **MP2's AAT is a different formulation** (the gauge-invariant folded density of #170), so moving
  it is a *reformulation* that must reproduce its validated apyib numbers, not a move.
- **Do it after, not with, a new capability**, so a disagreement is never ambiguous between the
  two.

Validation for the hoist is already written: every leaf must reproduce its current numbers, and
the sum rules and both gauge invariances must still hold leaf by leaf.

### 15.7 Open questions and risks

1. **The two-particle cancellation: SETTLED, no representation caveat (2026-10-10).**  An earlier
   draft of this section worried that the draft proves the cancellation only "in the spin-orbital
   representation".  That concern was unfounded, on two independent grounds.

   *Analytically*, the required relation `Gamma_rpsq = Gamma_prqs` is **particle exchange**, which
   follows from anticommutation alone: with `Gamma_prqs = <a_p+ a_r+ a_s a_q>`,

       a_r+ a_p+ a_q a_s = (-a_p+ a_r+)(-a_s a_q) = a_p+ a_r+ a_s a_q

   Two sign flips that cancel.  The identity never touches the `(1 + Lambda) e^{-T}` sandwich, so it
   is independent of the state, of Hermiticity, and of `Lambda != T^dagger`; relabelling the two
   electrons is basis-independent.  (Note the CISD precedent is **not** evidence here, as the PI
   pointed out: CI's bra is the adjoint of its ket, so its cancellation could follow from bra-ket
   symmetry, which CC does not have.)

   *Empirically*, an exhaustive sweep of all 24 index permutations of `Gam` from
   `CCderiv._unrelaxed_densities()` (water/STO-3G, CCSD) finds **exactly three** satisfied, and the
   **same three on both paths**:

   | permutation | spatial | spin-orbital |
   |---|---|---|
   | `Gam[p,q,r,s] == Gam[q,p,s,r]` (particle exchange) | 5.3e-17 | 1.4e-15 |
   | `Gam[p,q,r,s] == Gam[r,s,p,q]` (bra-ket) | 6.6e-18 | 0.0 |
   | `Gam[p,q,r,s] == Gam[s,r,q,p]` (both) | 5.3e-17 | 1.4e-15 |

   PyCC stores `Gam` in physicist ordering (contracted as `c('pqrs,pqrs->', dGam, eriX)` against
   `<pq|rs>^(X)`), so electron 1 holds slots 0 and 2 and particle exchange is `(1,0,3,2)` -- the
   first row.  The term drops, in both representations.

   **Caution worth carrying into the implementation:** the *second* row, bra-ket exchange, is NOT
   guaranteed by CC theory (`Lambda != T^dagger`).  It holds only because
   `ccdensity.gradient_densities()` returns an explicitly **symmetrized** cumulant, as its own
   docstring states.  The stored object therefore carries more symmetry than the theory provides.
   Eq. (39)'s cancellation does not need it; do not write code that leans on it, or the result will
   be correct today and silently wrong if that symmetrization is ever dropped.
2. **CCSD only, at first.**  `_response_density` already guards `model != 'CCSD'` with
   `NotImplementedError`.  CCSD(T) brings perturbed (T) sources into `_perturbed_lambda` via
   `dS1`/`dS2`, and Eq. (39) is derived for the `(1 + Lambda) e^{-T}` bra without (T).  Scope CCSD
   first and raise for CCSD(T), matching the existing response guard.
3. **Frozen core.**  The AAT's nuclear and magnetic sides must span the same occupied space.  The
   existing path achieves this with `_full_occ_cphf`; the CC path must use the same, not
   `wfn.cphf`.
4. **The factor of i, and where `.real` is taken.**  Term 1 multiplies a real (nuclear) amplitude
   response by an imaginary (magnetic) one.  The existing drivers resolve this by factoring `i` out
   of the operator and taking `.real` at the end of each sector.  The CC bookkeeping must be
   written down explicitly rather than inherited by analogy, since CC has no normalization factor
   where CISD has `dc0v`.
5. **Gauge origin.**  AATs are origin-dependent; the existing code uses psi4's input-frame origin
   and the facade shifts only the nuclear term.  CC must match, or the comparison to MP2/CISD is
   meaningless.
6. **Cost.**  Term 1 needs perturbed Lambda for all `3N + 3` perturbations.  For CC that is an
   iterative solve each, on top of the perturbed T.  This roughly doubles the per-perturbation cost
   relative to the Hessian path, which only needs the contracted densities.  The s.15.3 store
   record is what keeps a Hessian-then-AAT run from paying twice.

### 15.8 Validation

The PI has offered to supply validation data.  In the meantime the checks that need no external
reference:

- **CISD reduction.**  Eq. (39) should reproduce twice Eq. (27) of the CI paper for a real CI-type
  wave function.  Implementing Eq. (39) in `CIderiv` alongside the existing sectors and comparing
  to the validated CISD AAT is a self-contained check of the *formulation* before CC is trusted.
- **Gauge invariance**, both knobs: the perturbed-MO gauge and the imaginary-perturbation
  `orbital_gauge`, each varied independently (the s.14.6 distinction).  The AAT is invariant to
  both; after the #255 gauge fix these are real tests rather than vacuous ones.
- **Store sharing**, in the spirit of s.14.9: a Hessian followed by an AAT on one driver must run
  zero redundant perturbed-amplitude solves.

## 16. Skeleton Fock derivative from the AO integrals -- IMPLEMENTED

**Status: IMPLEMENTED** (PR #260, 2026-10-21), spatial route only, gated to Hartree-Fock-owned
`CPHF` objects by the follow-up fix (branch `fix/skeleton-fock-ao-correlated-regression`,
2026-10-22).

The two-electron part of the skeleton Fock derivative is a **two-index** object, the Coulomb and
exchange terms of a Fock build, differentiated::

    fx_pq += sum_m ( 2 <pm|qm> - <pm|mq> )  =  sum_m ( 2 (pq|mm) - (pm|mq) )

`CPHF._skeleton_derivatives` was producing it by materializing the full `nmo^4` MO derivative
integrals (`mo_tei_deriv1`), slicing two occupied-restricted blocks out, and discarding the rest,
with the `nmo^4` block persisted to the store under `'eri1'` on the way past.  It now folds the
occupied sum into the density and contracts the AO derivative integrals directly::

    J^x_mu,nu = (mu nu|la si)^x D_la,si      D = C_occ C_occ^T
    K^x_mu,si = (mu nu|la si)^x D_nu,la
    fx        = C^T (2 J^x - K^x) C

**No four-index MO object is formed or stored.**  Measured, Hartree-Fock length-gauge APT on H2O2:
cc-pVTZ goes 74.1 -> 57.1 s, peak RSS 4.83 -> 1.95 GB, and the store contribution 5.757 GB -> **0**
(cc-pVDZ 4.23 -> 3.71 s, 0.18 -> 0.07 GB, 0.200 GB -> 0).  Helps every Hartree-Fock property needing
the nuclear orbital response (both polar tensors, the axial tensors, the DBOC, the Hessian response
term); does not touch the gradient (already blocked), the dipole, or the static polarizability (a
field perturbation reaches no derivative integrals).

### 16.1 The AO route is for Hartree-Fock-owned objects only

The four-index route's persisted `'eri1'` block is not a by-product to be discarded: it is what
`perturbed_eri` consumes in the correlated amplitude response.  Taking the AO route on a correlated
`CPHF` leaves that entry unpopulated, so `perturbed_eri` runs the full transform itself and the pair
costs **more** than the four-index route did.  Measured, MP2/H2O2, one nuclear perturbation:

| | `perturbed_fock` | `perturbed_eri` | total |
|---|---|---|---|
| cc-pVDZ, four-index | 1.61 s | 0.07 s | 1.68 s |
| cc-pVDZ, AO | 1.29 s | 1.58 s | 2.87 s |
| cc-pVTZ, four-index | 22.92 s | 3.46 s | 26.37 s |
| cc-pVTZ, AO | 15.35 s | 24.33 s | **39.67 s (+50%)** |

The AO route makes the Fock build itself cheaper even here (cc-pVTZ 15.35 s against 22.92 s), and
still loses, because it costs `perturbed_eri` 20.9 s.  `_uses_ao_skeleton_fock` therefore gates on
`isinstance(self.wfn, HFwfn)`.

A `DerivStore.has('eri1', ...)` check will not substitute: `_perturbed_relaxed_density` calls
`perturbed_fock` **before** `perturbed_eri`, so the entry does not exist at the moment the decision
is made, and the gate would always choose the AO route on the first perturbation.  Ownership is the
exact test because every caller of `perturbed_eri` (`cideriv`, `mpderiv`, `correlatedderivs`)
reaches it through `CorrelatedDerivs._full_occ_cphf`, built on the correlated wavefunction; nothing
calls it on an `HFwfn`-owned object.

**The general lesson is about the store, not this method.**  A quantity that is expensive to form
and is persisted on the way past has two consumers: the caller and whoever later reads the store.
Replacing the expensive form with a cheaper one that computes only what the caller wants silently
charges the second consumer full price.  #260 was measured only on Hartree-Fock runs, which is the
one case with no second consumer, so the regression did not appear until the correlated path was
measured.

### 16.2 Rejected first, and worth not rediscovering

Keeping `mo_tei_deriv1` and asking only for the blocks consumed.  That is ~86x less output and was
measured **1.6-1.9x slower**, because generating the AO derivative integrals is **77-92%** of
`mo_tei_deriv1`, so a blocked call costs nearly as much as a full one, and two are structurally
required (Coulomb wants chemist index 2 free and 4 occupied; exchange wants the reverse; no
rectangular block holds both).  **Array size does not predict the cost of these integral routines**;
the cost is in AO generation, not the transform.

### 16.3 Incidental gain, and limits

No frozen-core guard is needed on the AO route: `C[:, self.o]` spans whatever occupied space the
object was built for, unlike `Derivatives._mo('o')`, which is the *first* `no` columns (the blocked
route needed an explicit gate here, a silent wrong-answer path).

Spin-orbital runs keep the four-index route (spatial AO integrals against spin-blocked
coefficients).  The transient peak is unchanged at `3 nao^4`: `ao_tei_deriv1` returns all three
Cartesians with no per-Cartesian or shell-blocked entry point, the same Psi4-side floor as
`ao_tei_deriv2` in s.12.  The gain is in not holding an `nmo^4` MO copy beside it.

Two code paths now compute the same physics differently (AO contraction for Hartree-Fock, four-index
for correlated and for spin-orbital).  That is a real cost of this change and worth revisiting if
the correlated path ever stops needing the full block.

## 17. CC velocity-gauge APT -- IMPLEMENTED, and the four-index store audit

**Status: IMPLEMENTED** (2026-10-23, CCSD, both orbital bases), from
`docs/cc_vgapt_derivation.pdf`, whose equation numbers are used below.  Tests: `test_105`.
The four blocks are now shared with the AAT (`CCderiv._mixed_overlap_tensor`, parameterized by
perturbation kind) rather than duplicated as `cideriv.py` duplicates them.

### 17.0 The working equation is s.15's with `H_beta -> A_gamma`

Eq. (11) is Eq. (39) with the magnetic field replaced by a uniform vector potential, block for
block::

    2 V^lambda_{alpha,gamma} = sum_mu ( lam^R_mu t^A_mu - lam^A_mu t^R_mu )
                             + sum_pq [ D^R_pq <phi_p|d_A phi_q> - D^A_pq <phi_p|d_R phi_q> ]
                             + sum_pq D_pq [ <d_R phi_p|d_A phi_q> - <d_A phi_p|d_R phi_q> ]

and the tensor is `[P^lambda_{alpha,gamma}]^VG = E^(VG) + Z_lambda e delta_{alpha,gamma}` with
`E^(VG) = -(2 i e hbar / m) V`.  No two-particle density, for the same reason as the AAT.

**The orbital-orbital block is again a commutator.**  In atomic units the two perturbing operators
are `d_A H = pi^e_gamma = -i grad_gamma` and `d_H H = -m_beta = -(1/2)(r x grad)_beta`, both `-i`
times a real antisymmetric one-electron matrix.  So the momentum perturbation is anti-Hermitian
exactly as the magnetic dipole is, its `i`-stripped orbital response is symmetric, and s.15.0
applies verbatim.  Swapping the `(1/2)(r x grad)` integrals for the `grad` integrals turns the AAT
routine into `V`.

**Only three new responses.**  The `3N` displacement responses are the AAT's; the new ones are
`t^A`, `lambda^A` and the orbital response for the three `A_gamma`.  All of that already exists in
the tree: `_cc_perturbed_ints` has the `vecpot` branch (`momentum_ints` / `momentum_eri`, carrying
the `+Del -> -Del` sign), `_cc_amplitude_record` is perturbation-kind agnostic, and `CPHF` routes
momentum through the same `kind='magnetic'` orbital Hessian.  The work is four sector methods and
`_correlation_velocity_dipole_derivatives`, mirroring `cideriv.py`.

`pi^e` involves no gauge origin and no field-dependent basis functions, so `E^(VG)` is
origin-independent.

### 17.1 Validation (the note's s.6), in the order to run it

**Outcome.**  Items 1-4 pass; item 5 is deferred as agreed.

| check | result |
|---|---|
| two electrons vs validated CISD VG-APT | 3.4e-13 |
| momentum-form sum rule, Eq. (13) | ratios exactly 1 on every non-vanishing element |
| vecpot `orbital_gauge` knob | 4.1e-14 |
| perturbed-MO gauge knob | 4.7e-14 |
| spin-orbital == spatial keystone | 3.3e-14 |

The net factor the first item fixed is **-2**, and it is the note's own prefactor
`E^(VG) = -(2 i e hbar/m) V` in atomic units with the `i` carried by the strip convention:
`_mixed_overlap_tensor` returns `V`, and without the `-2` the ratio against CISD is exactly
`-1/2` on every element.  So the sign was a convention count, not a question about the theory.

1. **Two electrons against CISD.**  CCSD VG-APT against the validated CISD VG-APT (`test_080`),
   element by element.  Needs no new reference and **fixes the net sign**, which is a count of
   pycc's conventions (the `vecpot` branch's deliberate `-dF`/`-U`/`-momentum_eri`, the operator
   `i`-strip, the sector prefactor) rather than a question about the theory, where
   `E^(VG) = -(2 i e hbar/m) V` is unambiguous.  Use 6-31G, not a minimal basis (the DIIS
   singularity that broke #262's CI).
2. **SCF / Hermitian limit.**  With `T = Lambda = 0` only the orbital-orbital block survives and
   must reproduce the HF VG-APT (`HFwfn.velocity_dipole_derivatives`, `test_071`).
3. **The momentum-form sum rule, Eq. (13)**, which has the same shape as the AAT's and so reuses
   the machinery validated in `docs/archive/cc_aat_validation_plan.md`::

       sum_lambda E^(VG) = -(i e hbar/m) { sum_pq D^A_pq (grad_alpha)_pq
                                           + sum_pq D_pq [grad_alpha, kappa^A]_pq }

   Carry over the lesson from the AAT's test 3: against CISD the imaginary-perturbation density is
   the **antisymmetrized** one-sided object.
4. **SO == spatial keystone** and both gauge invariances, as for the AAT.
5. **Origin-shift relation, Eq. (12), LAST** (PI 2026-10-23).  It needs electronic AATs at two
   gauge origins, and psi4 1.9's `ao_angular_momentum()` takes no origin argument with no setter in
   `psi4.core`, so the gauge origin is the molecular frame's.  The likely route needs no psi4
   change: translating the molecule by `B` shifts the gauge origin by `-B`, with `no_com` /
   `no_reorient` to stop psi4 moving the frame.

**Diagnostics, not pass/fail** (the note's s.6 item 4): `sum_lambda [P]^VG` against `Q delta` and
`E^(VG)` against the length gauge.  Both measure basis incompleteness and shrink with the basis.
**This bears directly on `hf_reference_deriv_duplication.md`**, where the 3-chloro-1-butyne VG-APT
missed charge neutrality by 13.3 while the LG-APT held to 1e-12, which is what motivated the
cc-pCVTZ reference swap behind #260/#261.  Per the note, exact satisfaction is expected only for
exact states, while the length gauge satisfies it in any basis that moves with the nuclei -- so
that violation is a basis diagnostic, not a defect.  13.3 still looks large for cc-pVTZ, so that
case is worth re-reading with the note in hand.

### 17.2 What is already on the store (audited 2026-10-22)

Every four-index **integral** is persisted and released; nothing of `nmo^4` size is held in RAM by
the integral layer:

| quantity | holds | written by |
|---|---|---|
| `'eri1'` | nuclear perturbed MO ERI | `CPHF.perturbed_eri` |
| `'deri'` | nuclear derivative integrals | `Derivatives._eri_cached` |
| `'deri_field'` | magnetic / momentum perturbed ERI | `CPHF._field_ints`, read back by `_field_eri` |
| `'resp'` | `(dDrel, dGam, dI)`; `dGam` is `nmo^4` | `CorrelatedDerivs._relaxed_response` |
| `'pt2'` | MP2 perturbed T2 | `MPderiv._perturbed_t2_stored` |
| `'cpci'` | CISD perturbed CI amplitudes | `CIderiv._cpci_record` |
| `'ccamp'` | CC perturbed `(dt1, dt2, dl1, dl2)` | `CCderiv._cc_amplitude_record` |

`_field_ints` keeps only the `nmo^2` `(U, dF)` resident, which is the right split: those are cheap
to hold and expensive to rebuild.

### 17.3 Audit result (measured 2026-10-24)

Measured by wrapping `DerivStore.get_or_compute` / `get_or_compute_group` / `read` to count calls,
bytes and time per quantity; no change to pycc.  Water, cc-pVDZ, `nmo` 24, `nmo^4` = 2.7 MB.

**The exposure was neither of the two guessed above.**  It was that `_cc_perturbed_ints` returned
`(df, deri, U)` and fetched the `nmo^4` block on every call, while three of the four blocks want
`U` alone: three fetches per nuclear perturbation, four per imaginary one.

| per AAT | before | after |
|---|---|---|
| `deri` reads | 18 / 47.8 MB | **0** |
| `deri_field` reads | 9 / 23.9 MB | 3 / 8.0 MB |
| `ccamp` reads | 48 / 1.8 MB | unchanged |
| four-index reads | **71.7 MB** | **9.8 MB** |

Fixed by the `cideriv.py` pattern: `_cc_perturbed_ints` returns `(df, U)` at `nmo^2`, RAM-cached,
and `_cc_perturbed_eri` fetches the four-index block on demand for the single caller that needs it.
The saving scales as `nmo^4` (20 GB per avoided read at CBY/cc-pVTZ).

**Guess 1 (resident records) is a non-issue.**  Three records at `2 o^2 v^2` is 0.02 GB at
H2O2/cc-pVTZ and 0.59 GB at CBY/cc-pVTZ; peak RSS over an AAT moved 0.40 -> 0.42 GB.

**Guess 2 (12N vs 3N reads) was wrong.**  The blocks make 2 record fetches per perturbation, not 4:
only the amplitude-amplitude block and one density block touch `ccamp`.

**A full VCD run shares as designed.**  Hessian, then AAT, then VG-APT on one driver:

| stage | wall | four-index reads | writes |
|---|---|---|---|
| Hessian | 12.0 s | 167.5 MB | 49.2 MB |
| AAT | 1.3 s | 11.0 MB | 8.4 MB |
| VG-APT | 0.9 s | 11.0 MB | 8.4 MB |

The AAT writes 3 of its 12 records because the Hessian already wrote the 9 nuclear ones (s.15.3).

### 17.4 The Pass-2 store-traffic item: measured, and not worth doing on this evidence

The deferred item (each `dGam` re-read once per atom) asked for the contraction-versus-I/O split
first.  Measured: the Hessian spends **0.07 s of 13.11 s, 0.6%, inside store reads**, at
1.5-3.3 GB/s; the time is in the solves (`resp|build` 2.80 s, `ccamp|build` 1.68 s).  The AAT and
VG-APT are 2.0% and 2.7%.  The `resp` counts do confirm the item's shape exactly -- 27 datasets
read 81 times, once per atom for a 3-atom molecule -- it simply costs nothing here.  `eri1` is
already minimal at one read per perturbation.

**Recommendation: do not implement the residency fix on this evidence.**  Re-measure on the HPC
filesystem before reconsidering: a laptop SSD with a 57 MB store in page cache is the best case,
while a shared parallel filesystem with `nmo^4` in the tens of GB is the worst, and a `tmpfs`
`$TMPDIR` would make the store RAM-backed (the #238 warning) and charge the apparent speed to the
memory budget instead.

## 18. Sign and convention audit of the field-type integrals -- PLANNED

**Status: PLANNED, and a standing requirement (PI 2026-10-24).**  Several signs and factors on the
imaginary (magnetic / momentum) perturbations were fixed by **matching a validated code until the
numbers agreed**, not by derivation.  That is not acceptable as a method: the conventions are to be
worked through from the theory and from the definitions of the integrals, so the implementation is
known correct rather than observed consistent.

### 18.1 Honest inventory: what is derived, what was fitted

Fitted (agreement-driven, to be re-derived):

| convention | where | how it was fixed |
|---|---|---|
| the `-2` of the CC VG-APT | `_correlation_velocity_dipole_derivatives` | ratio against validated CISD came out exactly `-1/2` |
| the overall sign of the CC AAT | `_correlation_aat` + the `1/2` | two-electron agreement with validated CISD (s.15.8 test 1) |
| `+Del -> -Del` | `ccderiv._cc_perturbed_ints` / `_cc_perturbed_eri`, `cideriv._cpci_ints` / `_cpci_eri` | inherited from CIderiv, never re-derived |
| the biorthogonal doubles weight (1/4 SO, 1/2 spatial) | `_biorthogonal_overlap` | matched SO against spatial numerically |

Derived (but worth re-checking against the integral definitions):

- the orbital-orbital **commutator**, from `<d_x phi_p|phi_q> = -<phi_p|d_x phi_q>` plus
  `C^y = i C U` giving a symmetric `U` (s.15.0) -- *found* by a gauge-invariance sweep, then
  derived;
- the imaginary-perturbation density as the **antisymmetrized** one-sided object `T - T^T`
  (`docs/archive/cc_aat_validation_plan.md`, test 3).

### 18.2 The chain to work through

Each step carries a sign or factor, and the audit must establish each from its definition:

1. **psi4's integrals.**  What `mints.ao_angular_momentum()` and `mints.ao_nabla()` actually
   return, including sign: is it `L = r x p` or `-L`, `Del` or `-Del`, and with which origin.
2. **The operators in `hamiltonian.py`.**  `self.m = (C^T (-0.5 L_ao) C) * i` (the `-(e/2 m_e) L`
   comment) and `self.p = (C^T Del_ao C) * i` (the `(-e)(-i hbar) Del` comment).  Both the `-0.5`
   and the two `* 1.0j` need to follow from the stated operator definitions.
3. **The `i`-strip.**  `np.real(-1.0j * op)` in `CPHF._field_ints` and
   `CCderiv._perturbation_ints`, and the claim that every downstream quantity is then real.
4. **The `+Del -> -Del` flips** at the four `vecpot` call sites.
5. **The property prefactors.**  Eq. (39)'s `1/2`, Eq. (11)'s `1/2` and its `-(2 i e hbar/m)`, and
   the nuclear terms `(Z_A/4) eps R` (AAT) and `Z_A delta` (APT).

### 18.3 How the result should be recorded

A short derivation note in `docs/`, and a one-line pointer in each docstring that applies a sign or
factor, so the next reader sees *why* rather than *that*.  Where a test currently pins a convention
(the two-electron identity), it should remain as a regression test but stop being the justification.

## 19. Non-canonical CCSD(T) derivative route -- PLANNED

**Status: PLANNED** (PI assessment 2026-11-15).  Valuable for testing and benchmarking, not
required for correctness.

**Where things stand.**  The perturbed-MO choice is how the **dependent pairs** (the redundant
within-space `oo`/`vv` rotations) are filled: `-1/2 S^(x)` (non-canonical) or the dependent-pair
CPHF solution (canonical).  The off-diagonal blocks always take the independent-pair CPHF
coefficients, and under a frozen core the core<->active block is *determined*, not chosen, so it
sits outside the flag entirely.  Both fillings are valid for every method here: (T) is
oo/vv-invariant exactly like MP2 and CCSD.  (A comment in `cphf.py` claimed canonical was
"required by the non-invariant (T) kernels"; that was wrong and is corrected.)

**Why CCSD(T) nonetheless takes canonical.**  Cost, and the implementation now depends on it:
`cctriples` builds the (T) one-particle increments as **diagonals only** (`dvv = np.zeros(nv)`,
"Doo/Dvv diagonal in the canonical basis"), which is what avoids the O(N^7) off-diagonal (T)
density.  Consequence: forcing `_gauge_override = 'non-canonical'` on a CCSD(T) driver today gives
a **wrong number rather than a slower one**, and nothing raises.  An interim guard that raises
there would turn a silent wrong answer into a loud one at the cost of a few lines.

**What to build.**  The non-canonical (T) route, carrying the full off-diagonal (T) density, so
both fillings are available for CCSD(T) and can be cross-checked against each other.  More
expensive, numerically more stable on (near-)degenerate systems.

**CCSD(T) only.**  MP2 is out of scope (PI 2026-11-16): its gradients and Hessians work cleanly
with non-canonical perturbed MOs and canonical buys it nothing, so the choice matters only where
the (T) density's diagonal-only construction makes it matter.

**The degeneracy gate stays, and is principled.**  The 1e-8 cutoff in `CPHF.full_U` identifies
pairs the canonical condition does *not* determine (a redundant rotation whose gap vanishes), and
falls back to `-1/2 S^(x)`, which is the correct limit.  Exact symmetry degeneracy is therefore
**safe** -- HF's pi pair splits by 6.9e-15, and the CC AAT reproduces gauge invariance there to
1.2e-14 frozen-core.  The hazardous regime is the band roughly 1e-8 to 1e-4, where the condition
formally determines a rotation but the divide amplifies noise.  Loosening the cutoff into that
band discards rotations that *are* determined, and clamping on `|U|` discards large-but-valid
ones; neither is the right remedy.

**Rule for test cases.**  Non-canonical is the default.  Canonical is for cases checked to be free
of (near-)degeneracies.  A comparison that rests on invariance rather than on efficiency should
pick degeneracy-free molecules rather than widen the gate.

## Appendix A: condensed changelog (by PR)

Reference layer, then the MP2 derivative effort:

| PR | Milestone |
|---|---|
| #121–#129, #153 | `HFwfn` derivative refactor: gradient, CPHF separation, APT, Hessian, `Derivatives` promotion |
| #154 | spin-orbital HF properties (gradient, polarizability, APT, Hessian, AAT) for RHF/UHF |
| #152 | MP2 analytic gradient — spin-orbital (relaxed density + Z-vector; GSB Lagrangian) |
| #155 | spin-adapted (closed-shell RHF) MP2 gradient |
| #156 | `Derivatives` block-aware API |
| #158 | frozen-core spin-adapted MP2 gradient (core↔active divide, full-occ Z-vector) |
| #159 | full-MO spin-orbital Hamiltonian + frozen-core SO gradient + `occ-starts-at-0` triples audit |
| #160 | `np.einsum` → `self.contract` (device backend) |
| #162 | explicit-derivative engine (`CPHF.perturbed_fock`/`perturbed_eri`; correlation dipole/gradient) |
| #163 | MP2 dipole **polarizability** — explicit (second-order CPHF block: `_xi`, `_d2fock`, `_d2eri`, `_full_U2`) |
| #164 | MP2 **APT** — explicit (skeleton generalization; `−μ^X` mixed skeleton) |
| #165 | MP2 **Hessian** — explicit (full Eq. 18 `ξ`; `_d2int_blocks` per-atom-pair cache) |
| #166 | **2n+1** polarizability (perturbed Z-vector; frozen-core Sylvester `∂P_co`) |
| #167 | **2n+1** APT (nuclear- and field-side routes; perturbed energy-weighted density) |
| #168 | **2n+1** Hessian (the `O(N)`-solve payoff; rotations hoisted onto densities) |
| #169 | **HF velocity-gauge APT** (`HFwfn.velocity_dipole_derivatives`; momentum response) |
| #170 | **MP2 AAT** (VCD) — density/overlap form, gauge-invariant, frozen-core, both spins |
| #171 | **MP2 velocity-gauge APT** — AAT machinery with the linear-momentum operator |
| #172 | **property facade** — `pycc.PropertyComponents` + `pycc.dipole/gradient/polarizability/hessian/apt/aat`; nuclear un-bundled from the HF methods; `MPwfn.total_*` removed |
| #176 | **CCSD gradient** — spatial closed-shell RHF via `CCderiv` (CCSD relaxed density + Z-vector, reusing the MP2 assembly) |
| #177 | **CCSD gradient** — spin-orbital UHF (SO 2-PDM + gradient; all-electron + frozen core) |
| #178/#179/#180 | open-shell derivative-property test coverage — UHF-MP2 (NH2), UHF-CCSD gradient for OH in C2v (degenerate reference); test-suite cleanup (timing table, cc-pVDZ coverage, frozen finite-difference oracles) |
| #181 | **per-atom integral cache** — first-derivative MO two-electron integrals cached one atom at a time (`derivatives.py` `_d1_cache`/`_eri_cached`), the AAT/VG-APT perturbation loops' main saving |
| #182 | **CISD VCD** — analytic CISD APT, AAT and Hessian with tests (the transitional `CIwfn` derivative code later retired by #216) |
| #183 | **CCSD(T) gradient** — spatial RHF, all-electron; + frozen core sourced from psi4 only (`frozen_core` pycc override removed) |
| #184 | **frozen-core CCSD(T) gradient** — oo/vv dependent-pair κ̄ generalized from the frozen-core `Pco`; diagonal-only (T) `Doo`/`Dvv` |
| #185 | **spin-orbital CCSD(T) gradient** — SO (T) density + oo/vv κ̄ in `_so_gradient` (all-electron + frozen core); (T) density builders moved to `cctriples` (no `ccwfn`→`ccdensity` dependency) |
| #186 | **CCSD/CCSD(T) relaxed dipole** — `CCderiv.relaxed_dipole` = `Tr(D_rel·μ)`; shared `_relaxed_density`/`_so_relaxed_density` factored out of the gradients; wires `pycc.dipole(CCwfn)` (both spins, all-electron + frozen core) |
| #187 | **CCSD dipole polarizability** — spatial RHF + spin-orbital UHF, all-electron + frozen core, via `CCderiv` (2n+1); the first CC second-derivative property; analytic perturbed HBAR (finite-difference stencil dropped) |
| #188 | **(T) density speedup** — `diag(Doo)` built in the ijk loop alongside `diag(Dvv)` in `t3_density`/`so_t3_density`; the separate abc loop (Lee–Rendell's avoidable extra N^7 set) removed. Bit-identical E(T)/density/gradient; ~3.3x (spatial) / ~2.6x (SO) |
| #189 | **(T) ov 1-PDM fix** — restored the missing `1/4` in `so_t3_density`'s occ-virt (T) density `Dov` (T2† normalization); regression `test_086` (unrelaxed field-FD dipole — the gradient is blind to the ov density, Handy–Schaefer) |
| #190 | **spin-orbital CCSD(T) polarizability** — SO (T), 2n+1, all-electron + frozen core; canonical perturbed orbitals, perturbed (T) intermediates + oo/vv dependent-pairs; energy-second-derivative-FD anchored (`test_084`/`test_085`) |
| #191 | **spatial CCSD(T) polarizability** — closed-shell RHF, all-electron + frozen core; the perturbed (T) Λ source threaded through `r_L1`/`r_L2` (`s1`/`s2`) with matched P_ij^ab symmetrization; CFOUR-anchored tests (`POLAR − POLARSCF`, matched GENBAS 6-31G); all `_DBG_*` scaffolding stripped |
| #192–#194 | **CorrelatedDerivs refactor 1a/1b/1c** (§9): base class; `MPderiv` extracted from `MPwfn`; **explicit-derivative route + second-order-CPHF layer removed** (default flipped to 2n+1) |
| #195–#197 | **refactor 2a/2b/2c**: hoist the Lagrangian, relaxed-density/Z-vector, and gradient/`relaxed_dipole` into the base |
| #198–#200 | **refactor 3-conv/3a/3b**: inherit convergence from the wavefunction; hoist the perturbed Lagrangian; `_zvector`→`_orbital_response` returning the `OrbitalResponse` record (exposes `Poo`/`Pvv`) |
| #201 | **refactor 3c**: perturbed relaxed density → base (`PerturbedResponse` `(dDrel,dGam,dW)` from one solve) + the `_perturbed_unrelaxed_densities` leaf hook; `_full_occ_cphf` hoisted |
| #202 | **refactor 3d**: 2n+1 orchestration (polarizability/APT/Hessian) → public base methods, leaves override only for guards (Design-2); + `cphf.py` cleanup (`hessian`→`_mo_hessian`, `full_U`, `nuclear_hessian_skeletons`, descriptive `_build_rhs_nuclear`/…, dead `rhs_nuclear` removed) |
| #203 | **refactor 4**: `CIderiv` scaffold/stub (density hooks `NotImplementedError`, exported, unregistered); + dead `mp2_relaxed_opdm` removed and MP2 `_perturbed_densities` merged into `_perturbed_unrelaxed_densities` |
| #204 | **CCSD/CCSD(T) APT** — nuclear dipole derivatives on the shared 2n+1 base, spatial + spin-orbital(-on-RHF), all-electron + frozen core; CFOUR DIPDER-anchored (HOF, water) |
| #205 | **CCSD/CCSD(T) Hessian** — molecular Hessians on the shared 2n+1 base, spatial + spin-orbital(-on-RHF), all-electron + frozen core; CFOUR FCMFINAL-anchored |
| #206 | both-format (ASCII + LaTeX) math docstrings across the core + derivative codes |
| #207 | both-format math docstrings extended to the derivative, real-time, and utility modules (completes #206) |
| #208/#215 | notation — ERI skeleton derivatives returned in physicist `<pq\|rs>` notation (7 consumer transposes dropped); derivative-code notation aligned with the theory notes |
| #209 | `cphf` — the magnetic orbital Hessian unified onto one build and one `ov` solve (`_antisym_field_ints` reuses `solve(kind='magnetic')`; the inline `Gm` dropped) |
| #210/#211 | deriv-object facade API — eager-build `MPderiv`/`CCderiv` driver objects behind the `pycc.*` property facade |
| #212 | properties — the obsolete `route='explicit'` expunged, and the vestigial route argument dropped from polarizability/Hessian |
| #213 | **CISD polarizability** (2n+1 + explicit routes), with Hessian/dipole fixes |
| #214 | `ccresponse` reformulation onto `CCderiv` — CCSD polarizability (static + dynamic) + optical rotation as the perturbed-amplitude machinery; validated vs `ccresponse` |
| #216 | **CISD `CIderiv` implemented + registered** (`register_deriv(CIwfn, CIderiv)`); CISD Hessian/APT run through the shared base, transitional `CIwfn` derivative code retired |
| #217/#218 | 2nd-derivative ERI — both accessors return the complete symmetric tensor (`eri2`/`so_eri2` hazard resolved); the nuclear-Hessian cache keyed on the canonical `(min,max)` atom pair |
| #219 | **DerivStore** — persistent per-wavefunction HDF5 store memoizing the large `nmo⁴` derivative tensors (`deri`/`eri1`/`resp`), so the Hessian/APT assembly streams one atom pair at a time |
| #220 | **reference-doc orbital response** — `hessian()`/`dipole_derivatives()` recast onto eq:d2E-canon-final (`2 U^Y X̃^(X) + S^(Y) Ĩ''^(X) + P^(X) f^(Y)`), shared per-perturbation builders `_skeleton_lagrangian`/`_augment_with_canonical_pair_rotations`; the `rot4`/`Gamrot` path removed; frozen-core independent core↔active `P_ci` in the doc form; `.tex` notation tightened (`\alloc`, `c→d`) |
| #221 | plan status refreshed through #220 |
| #222/#230 | open-shell test anchors — UHF-CC Hessian on H2O+ (X²B₁); UHF-CCSD(T) Hessian gate coverage (twisted C2H4+) |
| #223 | the perturbed MP2 T2 memoized in the `DerivStore` |
| #224 | MO orbital energies moved onto the Hamiltonian; `CCwfn`/`CIwfn` no longer depend on `MPwfn` |
| #225 | coherent run output, and `pycc.optical_rotation` reporting specific rotation |
| #226 | **vibrational analysis** — IR and VCD spectra, plus the property checkpoint (`pycc.ir`/`pycc.vcd`, `save_checkpoint`) |
| #227 | CISD frozen-core and non-canonical derivative properties fixed |
| #228 | ci — `libxc-c` pinned to 7.0.0 (7.1.2 dropped `XC_GGA_XC_TH_FL`) |
| #229 | **(T) dependent-pair gap gate** — `_dependent_pairs` was gated on the numerator while the derivative was gap-gated, giving wrong CCSD(T) gradients/Hessians/APTs at near-symmetric geometries; regression test is 0.2°-twisted ethylene against CFOUR |
| #231 | the core `MPwfn` property shortcuts removed (facade-only, as for CC/CI) |
| #232 | MP2 AAT / VG-APT moved onto `MPderiv`, and `pycc.aat` routed through the driver facade |
| #233 | response frequency accepted in nm; the `ccresponse` route documented |
| #234 | **velocity-gauge and origin-independent IR/VCD** (LGOI) |
| #235/#236/#237 | **Hessian memory arc** — the correlated assembly split into skeleton and response passes, then the baseline MO ERIs spilled, then the raw CISD 2-PDM spilled; peak 322 → 129 GiB (cc-pVTZ) and 4.66 → 1.86 TiB (cc-pVQZ) for methyloxirane, bit-identical throughout |
| #238 | warn when the `DerivStore` scratch directory is RAM-backed (tmpfs) |
| #239 | **AO route** — per-component AO→MO transform of the 2nd-deriv ERI (`ao_eri2` + `eri2_mo_component`/`so_eri2_mo_component`), holding 1 MO block instead of 9; the `mo_eri_helper` ket-swap (`transpose(0,1,3,2)`) is mandatory on any raw `ao_tei_deriv2` consumer |
| #240 | HF molecular Hessian built AO-direct over unique atom pairs |
| #241/#242/#243 | **AO-density skeleton** (§10) — fold `D_rel·f` into an effective 2-PDM `Γ_eff`, back-transform to AO once, contract the raw `ao_tei_deriv{1,2}`; Hessian spatial (#241) + spin-orbital (#242, spin blocks folded onto the one spatial tensor), gradient both spin paths (#243, reuses the Hessian builders since `ao_tei_deriv1` is fully symmetric). No `f^(XY)` build; bit-identical to the MO route |
| #244 | **facade simplification** (§11.1) — every property a public method returning `PropertyComponents` (`pycc.X(x) == x.X()`); registry/`_dispatch`/`_wfn_of`/`_method_name`/bare-wfn rejection deleted |
| #245 | **reference Hessian shared** (§11.2) — SCF reference Hessian folded into the correlated Pass-1 loop so `ao_tei_deriv2` is generated once, not twice; `_correlation_hessian`→`_hessian_blocks` returns `(reference, correlation)`; `HFwfn._hessian_electronic` split into `_hessian_skeleton`+`_hessian_response`; cross-check test guards the duplicated skeleton |
| #246 | **facade guard** — a bare wavefunction passed to a property that needs a derivative driver now raises a clear error instead of failing downstream |
| #247 | **`ir`/`vcd` route** — the one-call spectrum drivers take the `'2n+1-nuclear'` APT route, so the APT reuses the Hessian's perturbed responses instead of solving a second field-side set |
| #248 | **timing instrumentation** — wall/user/system per block across the derivative-property path; the measured baseline (and the `OMP_WAIT_POLICY=PASSIVE` caveat: it must precede `import numpy`) |
| #249 | **reference CPHF response shared** (§12) — the reference response comes from the correlated full-occupied CPHF, so the second `Wavefunction` from `_reference_hf()` no longer re-runs the per-atom `mo_tei_deriv1` set on its own `DerivStore` (~15% of an MP2/STO-3G Hessian); #245 had shared only `ao_tei_deriv2` |
| #250 | **AAT/VG-APT RAM caches** (§13) — the last four-index in-memory caches move to the `DerivStore` |
| #251/#253 | **DBOC** — analytic diagonal Born-Oppenheimer correction (HF/MP2/CISD); then DBOC(MP1) of Tajti, Szalay and Gauss (JCP **127**, 014102) |
| #254 | cleanup — CISD densities onto `CIderiv`, dead `MPwfn` code dropped ((T) citation + method tidy) |
| #255 | **CISD perturbed CI amplitudes in the DerivStore** (§14) — the CPCI solves are memoized and reused across properties: Hessian-then-AAT 21 → 12 solves, AAT on a second driver 12 → 0, DBOC after a Hessian 9 → 0, and 4.6 GB of unevictable RAM removed |
| #256 | **progress + per-stage timing** for the derivative-property blocks (AAT, VG-APT, DBOC, LG-APT, polarizability), so a long run reports which perturbation it is on |
| #257 | **Hessian peak RSS** — unused large tensors dropped from the assembly, 22.5 → 14.6 `nmo^4` |
| #258 | **output flush** — solver iteration and progress lines flush, so a redirected run streams instead of buffering |
| #259 | **real `float64` in `cideriv`** — the `complex128` up-casts of purely real and purely imaginary quantities removed (the `i`-strip convention made explicit) |
| #260 | **AO skeleton Fock derivative** (§16) — the two-electron skeleton Fock derivative from an AO density contraction rather than a four-index MO transform (Hartree-Fock cc-pVTZ LG-APT 74.1 → 57.1 s, peak RSS 4.83 → 1.95 GB, store 5.757 GB → 0); gated to Hartree-Fock-owned `CPHF` objects by the follow-up fix, since the four-index route's stored block is what `perturbed_eri` consumes |

Tests, by layer:

- **Reference (Hartree-Fock)**: `test_046`-`test_050` (gradient, CPHF polarizability, dipole
  derivatives, Hessian, AAT), `test_062`-`test_066` (the spin-orbital counterparts), `test_071`
  (velocity-gauge APT), `test_102` (DBOC against CFOUR at the HEAT geometries).
- **MP2**: `test_061` (gradient / relaxed density), `test_067` (polarizability), `test_068` (APT),
  `test_069` (Hessian), `test_072` (AAT), `test_073` (velocity-gauge APT), `test_103` (DBOC(MP1)
  against Tajti, Szalay and Gauss).  The 2n+1 APT/Hessian cross-checks live in
  `test_068`/`test_069`.
- **CISD**: `test_079`-`test_082` (LG-APT, VG-APT, AAT, Hessian), `test_091` (polarizability),
  `test_099` (gradient), `test_101` (DBOC against Gauss, Tajti, Kallay, Stanton and Szalay).
- **CC first derivatives**: `test_076` (CCSD gradient, spatial), `test_078` (spin-orbital),
  `test_077` (SO 2-PDM), `test_083` (CCSD(T) gradient, spatial + SO, AE + FC), `test_034` (CCSD(T)
  density/dipole), `test_086` (SO (T) unrelaxed dipole).
- **CC second derivatives**: `test_084` (CCSD + CCSD(T) polarizability, spatial + SO, AE + FC,
  including the CFOUR-anchored (T) cases), `test_085` (invariant [F,T3] (T) energy), `test_088`
  (CCSD **APT**) and `test_087` (CCSD(T) **APT**), both CFOUR DIPDER-anchored, `test_090` (CCSD
  **Hessian**) and `test_089` (CCSD(T) **Hessian**), both CFOUR FCMFINAL-anchored.
- **CC response**: `test_092` (dynamic polarizability at omega = 0 against
  `ccresponse.polarizability`), `test_093` (optical rotation against `ccresponse.optrot`),
  `test_098` (the two routes to G'(omega) for H2O2, which must agree).  The independent code those
  first two check against has its own suite, `test_055`-`test_058` (spin-orbital and spatial
  `ccresponse` polarizability and optical rotation), outside this effort but load-bearing for them.
- **CC atomic axial tensors**: `test_104` (CCSD AAT, spatial, Eq. (39); anchored on exact
  identities rather than tabulated numbers, since there is no external CC AAT reference: two
  electrons against validated CISD, the translational sum rule and its per-ingredient zero sums,
  both gauge invariances, store sharing with the Hessian, and the CCSD(T)/spin-orbital guards).
- **Infrastructure**: `test_074` (property facade), `test_094` (the `DerivStore` contract:
  mandatory and always disk-backed), `test_097` (the RAM-backed-scratch warning), `test_100`
  (timing and progress bookkeeping), `test_095` (end-to-end VCD for hydrogen peroxide against
  independent references), `test_096` (the property checkpoint and the `pycc.ir`/`pycc.vcd`
  drivers).

(`test_070`, the old explicit-vs-2n+1 polarizability cross-check, was removed with the explicit
route in #194.)

## Appendix B: superseded early decisions

The original 2026-06-21 plan made several calls later reversed as the effort matured — recorded so
the record stays coherent (rationale is in git history):

- **"Spatial RHF only"** → **spin-orbital first**. The GSB orbital-response Lagrangian applies
  verbatim in the spin-orbital basis; the spatial spin-adapted path followed and is validated
  against it (the SO == spatial keystone).
- **"All-electron only first"** → **frozen core throughout** (both spin paths, every property).
- **"Explicit route; 2n+1 deferred"** → **both routes implemented**, the 2n+1 route as the
  efficient alternative *and* an independent cross-check of the explicit suite.
- **"MP2-specific, no abstraction"** → **fully abstracted** (§9, PRs #192–#203, #216): a shared
  `CorrelatedDerivs` base owns the orbital response, assembly, and public property API; `MPderiv`,
  `CCderiv`, and `CIderiv` supply only their densities via two hooks (`CIderiv` completing CISD in
  #216). (The interim state — `CCderiv` reusing MP2's Lagrangian/CPHF by delegation — is what this
  refactor removed.)
- **"(T) all-electron reuses −½Sˣ, dependent-pair terms deferred to frozen core"** → **(T) uses
  canonical perturbed orbitals for the oo/vv blocks even all-electron** — the dependent-pair κ̄
  generalized from the frozen-core `Pco`. (Canonical is Lee–Rendell's cost choice, not a hard
  requirement: Scuseria's non-canonical route is equally correct at one extra N^7 set — see §5/§7.)
  The early reading mistook Lee–Rendell's `|ΔX_mn|<1e-8` *degeneracy* guard for an all-electron
  cancellation (that cancellation is Scuseria's separate formulation). See §5 and §7.
