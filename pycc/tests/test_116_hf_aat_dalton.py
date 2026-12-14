"""HF atomic axial tensors against DALTON, at the bases the rest of the table uses.

The suite's original HF AAT anchor (test_050) is H2O2 in DALTON's STO-3G, which became the
table's only STO-3G entry once the H2O+ Hessian rows were retired.  These two cases replace
it for reporting purposes: hydrogen peroxide at 6-31G* and oxirane at 4-31G, both from
DALTON VCD runs performed in-house with tight thresholds (SCF 1e-12, LINRES 1e-10, RESPON
1e-8).  test_050 stays as an uninstrumented regression test.

**`.NOLOND` matters.**  DALTON's `.VCD` uses London orbitals (gauge-including atomic
orbitals) by default, which is a gauge-origin-independent quantity and NOT the common-gauge
AAT PyCC computes: for H2O2/6-31G* the two differ by 1.2 a.u., with no sign or scaling
relation between them.  The references here come from the `.NOLOND` runs.  DALTON does not
reorient (verified against its printed Cartesian coordinates) and its gauge origin is the
input-frame origin, matching PyCC's default.

The `*AAT` section with `.PRINT 1` prints the nuclear contribution separately from the
total, so these are the only rows in the table where an outside code validates PyCC's
`nuclear` and `reference` blocks independently rather than just their sum.

4-31G is transcribed from DALTON's own basis library below, converted from its
general-contraction layout; the SCF energy then reproduces DALTON's to all ten printed
digits (-152.6249529168), which is the guard that the transcription is exact.  6-31G*
needs no transcription, but it must be run with Cartesian d functions (`puream False`)
to match DALTON's `Cartesian` keyword.

Agreement is ~5e-9 in every block, set by DALTON's eight-decimal print of quantities of
order 0.1 to 2.6, not by PyCC.
"""

import numpy as np
import psi4
import pytest

import pycc
from .conftest import record

# Hydrogen peroxide, the geometry of the 6-31G* DALTON run (bohr), atom order H,H,O,O.
H2O2 = """
H         -1.7730350517            1.3934036193            0.8590004124
H          1.7730350514           -1.3934036194            0.8590004124
O         -1.3175168601           -0.0716104197           -0.0703700872
O          1.3175168604            0.0716104198           -0.0703700874
symmetry c1
units bohr
no_com
no_reorient
"""

# Oxirane (C2H4O), the geometry of the 4-31G DALTON run (bohr), atom order O,C,C,H,H,H,H.
OXIRANE = """
O       0.0000000000        0.0000000000        1.6119363900
C       0.0000000000       -1.3813890400       -0.7062143040
C       0.0000000000        1.3813905700       -0.7062514120
H      -1.7489765900       -2.3794725300       -1.1019539000
H       1.7489765900       -2.3794725300       -1.1019539000
H       1.7489765900        2.3794634300       -1.1020178200
H      -1.7489765900        2.3794634300       -1.1020178200
symmetry c1
units bohr
no_com
no_reorient
"""

# DALTON's own 4-31G, converted from its general-contraction library entry.  Psi4 ships no
# 4-31G for oxygen at all, so without this the oxirane case cannot be run.
DALTON_431G = """cartesian
****
H     0
S   3   1.00
       18.73113700         0.03349460
        2.82539440         0.23472690
        0.64012170         0.81375730
S   1   1.00
        0.16127780         1.00000000
****
C     0
S   4   1.00
      486.96693000         0.01772580
       73.37109400         0.12347870
       16.41345800         0.43387540
        4.34498360         0.56150420
S   3   1.00
        8.67352530        -0.12138370
        2.09661930        -0.22733850
        0.60465130         1.18517390
S   1   1.00
        0.18355780         1.00000000
P   3   1.00
        8.67352530         0.06354540
        2.09661930         0.29826780
        0.60465130         0.76210320
P   1   1.00
        0.18355780         1.00000000
****
O     0
S   4   1.00
      883.27286000         0.01755060
      133.12928000         0.12282920
       29.90640800         0.43488360
        7.97867720         0.56001080
S   3   1.00
       16.19444700        -0.11340100
        3.78008600        -0.17728650
        1.07098360         1.15040790
S   1   1.00
        0.28387980         1.00000000
P   3   1.00
       16.19444700         0.06854530
        3.78008600         0.33122540
        1.07098360         0.73460790
P   1   1.00
        0.28387980         1.00000000
****
"""

DALTON_TOTAL_H2O2 = [[0.00185729, 0.21502537, -0.31489439], [-0.18170015, -0.11914295, -0.13278624], [0.28010069,
    0.22775156, 0.11848905], [0.00185729, 0.21502537, 0.31489439], [-0.18170015, -0.11914295,
    0.13278624], [-0.28010069, -0.22775156, 0.11848905], [-0.00211571, -0.04532232, 0.10720121],
    [0.08577019, -0.00103808, -0.64651473], [-0.09767575, 0.69734896, 0.00355781], [-0.00211571,
    -0.04532232, -0.10720121], [0.08577019, -0.00103808, 0.64651473], [0.09767575, -0.69734896,
    0.00355781]]

DALTON_NUCLEAR_H2O2 = [[0.0, 0.2147501, -0.3483509], [-0.2147501, 0.0, -0.44325876], [0.3483509, 0.44325876, 0.0], [0.0,
    0.2147501, 0.3483509], [-0.2147501, 0.0, 0.44325876], [-0.3483509, -0.44325876, 0.0], [0.0,
    -0.14074017, 0.14322084], [0.14074017, 0.0, -2.63503372], [-0.14322084, 2.63503372, 0.0], [0.0,
    -0.14074017, -0.14322084], [0.14074017, 0.0, 2.63503372], [0.14322084, -2.63503372, 0.0]]

DALTON_TOTAL_OXIRANE = [[-0.0, 1.92149059, 1.078e-05], [-1.97715714, 0.0, -0.0], [-6.2e-07, -0.0, 0.0], [0.0, -0.38090477,
    1.00153712], [0.55884902, -0.0, 0.0], [-1.41189137, 0.0, 0.0], [0.0, -0.38094535, -1.0015388],
    [0.55889301, 0.0, -0.0], [1.4119008, 0.0, 0.0], [-0.01391844, -0.01854727, 0.10770736], [0.18404232,
    0.02888016, -0.31921122], [-0.39262117, 0.21775347, -0.03036909], [0.01391844, -0.01854727,
    0.10770736], [0.18404232, -0.02888016, 0.31921122], [-0.39262117, -0.21775347, 0.03036909],
    [-0.01391909, -0.0185545, -0.10771148], [0.18405694, 0.02888117, 0.31921295], [0.39262176,
    -0.21775465, -0.03037358], [0.01391909, -0.0185545, -0.10771148], [0.18405694, -0.02888117,
    -0.31921295], [0.39262176, 0.21775465, 0.03037358]]

DALTON_NUCLEAR_OXIRANE = [[0.0, 3.22387278, 0.0], [-3.22387278, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, -1.05932146, 2.07208356],
    [1.05932146, 0.0, 0.0], [-2.07208356, 0.0, 0.0], [0.0, -1.05937712, -2.07208586], [1.05937712, 0.0,
    0.0], [2.07208586, 0.0, 0.0], [0.0, -0.27548848, 0.59486813], [0.27548848, 0.0, -0.43724415],
    [-0.59486813, 0.43724415, 0.0], [0.0, -0.27548848, 0.59486813], [0.27548848, 0.0, 0.43724415],
    [-0.59486813, -0.43724415, 0.0], [0.0, -0.27550445, -0.59486586], [0.27550445, 0.0, 0.43724415],
    [0.59486586, -0.43724415, 0.0], [0.0, -0.27550445, -0.59486586], [0.27550445, 0.0, -0.43724415],
    [0.59486586, 0.43724415, 0.0]]


CASES = {
    'h2o2':    (H2O2,    '6-31G*', None,          DALTON_TOTAL_H2O2,    DALTON_NUCLEAR_H2O2,    'H2O2'),
    'oxirane': (OXIRANE, None,     DALTON_431G,   DALTON_TOTAL_OXIRANE, DALTON_NUCLEAR_OXIRANE, 'C2H4O'),
}
AO = {'h2o2': '6-31G*', 'oxirane': '4-31G'}


def _wfn(geom, basis, transcribed):
    psi4.core.clean()
    psi4.core.clean_options()
    psi4.geometry(geom)
    opts = {'scf_type': 'pk', 'e_convergence': 1e-13, 'd_convergence': 1e-13,
            'puream': False}          # DALTON's `Cartesian` keyword
    if transcribed is None:
        opts['basis'] = basis
        psi4.set_options(opts)
    else:
        psi4.set_options(opts)
        psi4.basis_helper(transcribed, name='dalton_transcribed')
    _, wfn = psi4.energy('scf', return_wfn=True)
    return wfn


@pytest.mark.parametrize('case', ['h2o2', 'oxirane'])
def test_hf_aat_vs_dalton(case):
    """RHF AAT (total and the nuclear block separately) vs DALTON's analytic SCF AATs."""
    geom, basis, transcribed, total_ref, nuc_ref, mol = CASES[case]
    r = pycc.aat(pycc.HFwfn(_wfn(geom, basis, transcribed)))
    nuc = np.asarray(r.nuclear).reshape(-1, 3)
    elec = np.asarray(r.reference).reshape(-1, 3)
    total = nuc + elec

    dev = float(np.max(np.abs(total - np.array(total_ref))))
    dev_nuc = float(np.max(np.abs(nuc - np.array(nuc_ref))))
    record('AAT', 'HF', 'all-electron', 'dalton', dev, molecule=mol, ao_basis=AO[case],
           note='spatial', limited_by='oracle-print')

    assert dev < 1e-7, (case, dev, total)
    assert dev_nuc < 1e-7, (case, dev_nuc)
    # the nuclear AAT is (Z_A/4) eps R, so it is antisymmetric in (cart, beta) per atom
    for a in range(nuc.shape[0] // 3):
        blk = nuc[3 * a:3 * a + 3]
        assert np.max(np.abs(blk + blk.T)) < 1e-12, (case, a)
    psi4.core.clean()
