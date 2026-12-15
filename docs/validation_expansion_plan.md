# Validation-table expansion plan (round-2 referee response)

Written 2026-12-13. Responds to referee comment 1 of the second report ("Table S1 covers only
CCSD and CCSD(T) properties. How were the HF, MP2, and CISD codes validated?") and to the PI's
own audit of gaps in the existing CC blocks.

Deadline for the revision: **5 January 2027**. The referee's recommendation was *optional
revision*, so the scale of this work is a choice, not a requirement.

---

## 0. Where the table stands

77 rows, 5 property blocks, all CCSD or CCSD(T):

| block | rows |
|---|---|
| Gradient | 5 |
| Hessian | 19 |
| APT (length gauge) | 22 |
| Static polarizability | 17 |
| AAT | 14 |

Molecules and bases currently in play: H2O (6-31G, cc-pVDZ), HOF (6-31G), CH2 (6-31G, cc-pVDZ,
open-shell UHF), H2O2 (6-31G), H4(2+) (6-31G, cc-pVDZ), H2O+ (STO-3G).

---

## 1. Two corrections to the request

### 1a. HF has no frozen-core variant

`pycc/hfwfn.py:39` forces `nfzc=0`: "HF properties are all-electron". Table I of the manuscript
already states this ("except in the Hartree--Fock row, which is all-electron by construction").
So the "all-electron and frozen core" requirement applies to MP2 and CISD but **not** to HF,
which halves the HF row count.

### 1b. Psi4 is not a usable oracle for frozen-core MP2

`docs/DERIVATIVES_PLAN_2026-06.md:171-173` records that **Psi4's frozen-core MP2 gradient is
inconsistent with its own energy by ~7e-6**, which is six orders looser than the agreements this
table reports. Using it would put a row in Table S1 whose "disagreement" is the oracle's error,
which is the same class of mistake as the H2O+ rows we removed in round 1.

Recommendation: **use CFOUR for all MP2 oracles**, all-electron and frozen-core alike. Psi4
remains fine for HF, where its analytic SCF derivatives are already used in tests 046-049 and
agree to 1e-9.

CFOUR is installed locally at `~/cfour/bin/xcfour`, so these oracles can be generated here.

---

## 2. One question before implementation

The request says "we should have NP and NCP for CCSD(T)". Table S1 currently labels only `NCP`
(non-canonical perturbed MOs); rows without the label use the canonical gauge, which is PyCC's
default. Assuming **NP = the canonical perturbed-MO route**, so that each CCSD(T) case gets a
canonical and a non-canonical row. If something else was meant, the matrices below change.

---

## 3. Proposed matrix

### Core validation set

| | molecules and bases | routes | cases |
|---|---|---|---|
| closed-shell | H2O/6-31G, H2O/cc-pVDZ, HOF/6-31G | spatial, spin-orbital | AE, FC |
| open-shell (UHF) | CH2/6-31G, CH2/cc-pVDZ | spin-orbital | AE, FC |

### Part (a): HF and MP2

Four properties each (gradient, Hessian, LG-APT, static polarizability).

| | full coverage | reduced (drop HOF) |
|---|---|---|
| HF (AE only) | 32 rows | 20 rows |
| MP2 (AE + FC) | 64 rows | 40 rows |
| **subtotal** | **96** | **60** |

### Part (b): gaps in the existing CC blocks

All four gaps the PI identified were verified against the generated table; all are real.

**(b1) Gradients** — currently 5 rows, the thinnest block. The only CCSD gradient row is
open-shell CH2/cc-pVDZ, and the only RHF-CCSD(T) gradient rows are finite-difference.

- closed-shell CCSD, H2O x {6-31G, cc-pVDZ} x {spatial, SO} x {AE, FC} vs CFOUR: 8
- the same at 6-31G spatial vs finite difference, as a second oracle: 2
- CCSD(T) RHF, H2O x {6-31G, cc-pVDZ} x spatial x {AE, FC} vs CFOUR: 4
- CCSD(T) spatial NCP companions, same cases: 4
- CCSD(T) CH2/cc-pVDZ NCP (6-31G already has one): 1

→ +19, block becomes ~24

**(b2) Hessians** — currently 19.

- replace the two CCSD/H2O+/STO-3G rows with CCSD/CH2/cc-pVDZ, SO, {AE, FC}: net 0, 2 new runs
- CCSD(T) spatial NCP, H2O x {6-31G, cc-pVDZ} x {AE, FC}: +4
- fill asymmetries: CCSD(T) H2O/6-31G SO frozen-core (+1); CCSD(T) H2O/cc-pVDZ SO {AE, FC} (+2)
- CCSD open-shell CH2 x {6-31G, cc-pVDZ}, for symmetry with CCSD(T): +2

→ +9, block becomes ~28

**(b3) LG-APT** — currently 22. No open-shell CCSD rows; no spatial NCP.

- open-shell CCSD, CH2 x {6-31G, cc-pVDZ}, SO: +2
- CCSD(T) spatial NCP, H2O x {6-31G, cc-pVDZ} x {AE, FC}: +4

→ +6, block becomes ~28

**(b4) Static polarizability** — currently 17. No spatial NCP; and CCSD has no 6-31G rows at all,
which is asymmetric with CCSD(T).

- CCSD(T) spatial NCP, H2O x {6-31G, cc-pVDZ} x {AE, FC}: +4
- CCSD H2O/6-31G x {spatial, SO} x {AE, FC}: +4

→ +8, block becomes ~25

**Part (b) subtotal: +42 rows.**

### Totals

| scenario | rows |
|---|---|
| now | 77 |
| + part (b) only | ~119 |
| + part (b) + reduced (a) | ~179 |
| + part (b) + full (a) | ~215 |

At the current `longtable` density (~45 rows/page) the reduced option is about 4 pages of
supplementary material, the full option about 5.

---

## 4. Work required per row

Each new externally-anchored row needs:

1. a CFOUR (or Psi4) run to produce the oracle, with `SCF_CONV=13`, `CC_CONV=12`, and
   `LINEQ_CONV=12` for any second-order property (the default shifts the oracle by 5.3e-8);
2. the oracle transcribed into the test as a literal array, generated programmatically rather
   than copied from a truncated display (a round-1 error worth not repeating);
3. for 6-31G, CFOUR's exact GENBAS basis transcribed so the AO bases agree to all printed digits.
   The `CFOUR_631G` block already exists in `test_089` and is reusable. cc-pVDZ needs none;
   PyCC's and CFOUR's agree to 4e-13 in the SCF energy;
4. a `record(...)` call with the right metadata so the row reaches the generator;
5. the regeneration list in `MANUSCRIPT_STATUS.md` updated with any new test file.

HF and MP2 runs are cheap. The expensive additions are all in part (b): CCSD(T) Hessians at
cc-pVDZ, and every spatial NCP case. Those should carry `@pytest.mark.slow` so routine CI stays
near its current ~45 minutes.

---

## 5. Suggested phasing

Given three weeks and an *optional* revision, the ordering that protects against running out of
time is:

1. **Part (a), HF first** — cheapest, answers the referee's question directly, and Psi4 is
   already an established oracle for it in tests 046-049.
2. **Part (a), MP2** — same molecules and bases, CFOUR oracles throughout.
3. **Part (b1), gradients** — the thinnest block and the most visible asymmetry.
4. **Parts (b2)-(b4)** — symmetry fills and spatial NCP, the most expensive to run.
5. **CISD** — deferred by the PI pending a separate discussion. Note the known constraint: the
   only external CISD property oracle is the determinant-based `apyib`, which is STO-3G only,
   because analytic CISD AATs and VG-APTs are new enough that no production code computes them.

Stopping after any numbered step leaves the table self-consistent, so the schedule can be cut
without leaving a half-finished block.

---

## 6. What was built (status as of 2026-12-14)

Parts (a) and (b) are implemented and passing. Three new test modules, 161 tests, 161 new
table rows. All agreement figures below are measured, not assertion tolerances.

### Part (a)

| module | tests | coverage | agreement |
|---|---|---|---|
| `test_115_hf_mp2_validation.py` | 96 | HF and MP2, gradient / Hessian / LG-APT / polarizability, H2O and HOF x {6-31G, cc-pVDZ}, both routes, AE and FC | 2.6e-11 to 3.1e-10 vs CFOUR |
| `test_116_cisd_validation.py` | 32 | CISD, same four properties, same molecules and bases, spatial only, AE and FC | 3.2e-13 to 2.0e-11 vs stored FD |

HF carries no frozen-core variant (`hfwfn.py` forces `nfzc=0`), as section 1a anticipated.
CISD is spatial-only because `CIderiv` has no spin-orbital branch. CFOUR cannot anchor CISD
derivatives at all (`DERIV_LEVEL=FIRST` dies in `@GETLST-F`) and Psi4 has no analytic CISD
gradient, so the CISD rows rest on PyCC's own finite differences, which the PI accepted as
strong enough after Gaussian 09 was ruled out at 1.2e-8.

### Part (b)

`test_117_cc_balance_validation.py`, 33 tests. Oracles are correlation blocks,
CFOUR(CC) minus CFOUR(SCF) with the SCF run all-electron, as the existing CC oracles are.

| gap from section 3 | filled by | rows | agreement |
|---|---|---|---|
| (b1) closed-shell CCSD gradient, both routes | water, 6-31G and cc-pVDZ, AE and FC, vs CFOUR | 8 | 6.1e-11 to 9.2e-11 |
| (b1) CCSD gradient vs a second oracle | same cases vs stored 7-point O(h^6) FD of E_corr | 4 | 4.0e-13 to 6.6e-13 |
| (b1) RHF-CCSD(T) gradient vs CFOUR, both gauges | water, 6-31G and cc-pVDZ, AE and FC, CP and NCP | 8 | 2.0e-11 to 6.6e-11 |
| (b1) CCSD(T) CH2/cc-pVDZ NCP gradient | the missing companion to test_083's canonical row | 1 | 4.6e-11 |
| (b2) replace CCSD H2O+/STO-3G Hessian | triplet CH2, 6-31G and cc-pVDZ, AE and FC | 4 | 1.1e-10 to 2.5e-10 |
| (b3) open-shell CCSD LG-APT | same molecule, bases and cases | 4 | 6.1e-11 to 2.0e-10 |
| (b4) CCSD polarizability at 6-31G | water, both routes, AE and FC | 4 | 2.6e-11 to 5.4e-11 |

Spatial NCP for the Hessian, LG-APT and polarizability needed no new tests: `test_108`
already covered all three and only needed `record(...)` instrumentation, plus two new
spatial-NCP polarizability tests reusing oracles already in that file.

### Three corrections to section 3's accounting

**The CCSD(T) gradient is gauge-independent in value but not in code path.** Section 3 listed
the NCP gradient companions as separate validations, which they are: the gauge branches in
`correlatedderivs._orbital_response`, and the two branches agree with each other to 1.8e-16
while both match CFOUR. So the paired rows carry identical numbers and are not one
calculation reported twice. The same already holds for the CH2 rows in the published table.

**Some section 3 "gaps" were slow-test artifacts, not missing coverage.** The round-1 table
was generated under the default selection, which `setup.cfg` sets to `-m "not slow"`. The
CCSD(T) spin-orbital Hessians at H2O/6-31G frozen core and H2O/cc-pVDZ (AE and FC) exist in
`test_089` and were simply deselected when the table was built. Regenerating with `-m ""`
restores them, so the three rows section 3 budgeted under (b2) need no new tests.

**Grep is not a reliable census of table rows.** Several modules call `record()` through a
shared helper with the property name passed in (`_check_ch2` in `test_108`, `_check` in
`test_088`/`test_089`/`test_090`), so searching for `record('Gradient'` misses them. The
authoritative census is a `-m ""` run with `PYCC_VALIDATION_LOG` set.

### Open question for the PI

`test_090`'s `test_so_ccsd_hessian_cfour_h2op` still records the two CCSD/H2O+/STO-3G Hessian
rows the CH2 rows were meant to replace. Dropping its `record(...)` call removes them from the
table while keeping the test as a regression check; deleting the test would also remove a
validated open-shell anchor. Left untouched pending a decision.
