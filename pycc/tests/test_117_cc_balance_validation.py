"""CCSD and CCSD(T) derivative balance tests for the supplementary validation table.

The second-round revision identified four thin spots in the CC blocks of Table S1.  This
module fills three of them; the fourth (non-canonical spatial-MO second derivatives) was
already covered by test_108 and only needed instrumenting.

  Gradients.  The table had exactly one CCSD gradient row (open-shell CH2 vs CFOUR) and no
    closed-shell CCSD gradient at all, while the RHF-CCSD(T) gradient rows were
    finite-difference only.  Added here: closed-shell CCSD and CCSD(T) gradients against
    CFOUR for water at 6-31G and cc-pVDZ, all-electron and frozen core, and closed-shell
    CCSD gradients against a stored finite difference of PyCC's own correlation energy.

  Perturbed-MO gauge.  The CCSD(T) gradient is run in both gauges.  The gauge branches in
    the orbital-response step (``correlatedderivs._orbital_response``): the canonical recipe
    carries the oo/vv dependent-pair rotations explicitly, the non-canonical one lets them
    vanish.  Both are checked against the same CFOUR oracle; they agree with each other to
    1.8e-16, so this is a genuine two-path check rather than one calculation reported twice.

  Open-shell CCSD second derivatives.  The Hessian block's only open-shell CCSD entries were
    H2O+ at STO-3G; the APT block had no open-shell CCSD entry at all.  Added here: triplet
    CH2 at 6-31G and cc-pVDZ, spin-orbital route, all-electron and frozen core, for both
    properties.  The frozen-core cases are included so these rows replace both H2O+/STO-3G
    rows rather than only the all-electron one.

Oracles are CFOUR (SCF_CONV=13, CC_CONV=12, LINEQ_CONV=12; DERIV_LEVEL=FIRST for the
gradients, VIB=EXACT for the Hessian and length-gauge APT).  Every array is a CORRELATION
block, formed as CFOUR(CC) minus CFOUR(SCF) exactly as the existing CC oracles are, with the
SCF run all-electron in both cases because frozen core is a no-op for HF.

Geometries are CFOUR's own frames.  CFOUR reorients a low-symmetry molecule into its
principal axes and none of these properties is rotation-invariant, so the frames were read
back from the MOL files and verified rather than assumed: water is only translated (all of
these properties are translation-invariant) and CH2 was supplied already in CFOUR's frame.

6-31G uses CFOUR's own GENBAS contraction, transcribed below, because Psi4's 6-31G differs
from CFOUR's by ~4e-8.  cc-pVDZ needs no transcription.

Measured agreement is 2e-11 to 2e-10 against CFOUR (its ten-decimal print precision, not
PyCC's error) and ~1e-12 against finite difference.
"""

import contextlib
import os

import numpy as np
import psi4
import pytest

import pycc
from .conftest import record

WATER = """
O  0.00000  0.00000  0.00000
H  0.00000  1.43121 -1.10664
H  0.00000 -1.43121 -1.10664
symmetry c1
units bohr
no_com
no_reorient
"""

# Triplet CH2 (3-B1), already in CFOUR's frame; the same geometry test_083 uses.
CH2 = """
0 3
C 0.000000000000000  0.000000000000000  0.114593744572731
H 0.000000000000000 -1.874001424240600 -0.682224040442087
H 0.000000000000000  1.874001424240600 -0.682224040442087
symmetry c1
units bohr
no_com
no_reorient
"""

# CFOUR's exact GENBAS 6-31G for H, O, F and C, transcribed so the AO basis matches
# CFOUR to all printed digits (Psi4's 6-31G differs by ~4e-8).
CFOUR_631G = """cartesian
****
H     0
S   3   1.00
     18.7311370             0.0334946
      2.8253944             0.2347270
      0.6401217             0.8137573
S   1   1.00
      0.1612778             1.0000000
****
O     0
S   6   1.00
   5484.6716600             0.0018311
    825.2349460             0.0139502
    188.0469580             0.0684451
     52.9645000             0.2327143
     16.8975704             0.4701929
      5.7996353             0.3585209
S   3   1.00
     15.5396162            -0.1107775
      3.5999336            -0.1480263
      1.0137618             1.1307670
S   1   1.00
      0.2700058             1.0000000
P   3   1.00
     15.5396162             0.0708743
      3.5999336             0.3397528
      1.0137618             0.7271586
P   1   1.00
      0.2700058             1.0000000
****
F     0
S   6   1.00
   7001.7130900             0.0018196
   1051.3660900             0.0139161
    239.2856900             0.0684053
     67.3974453             0.2331858
     21.5199573             0.4712674
      7.4031013             0.3566185
S   3   1.00
     20.8479528            -0.1085070
      4.8083083            -0.1464517
      1.3440699             1.1286886
S   1   1.00
      0.3581514             1.0000000
P   3   1.00
     20.8479528             0.0716287
      4.8083083             0.3459121
      1.3440699             0.7224700
P   1   1.00
      0.3581514             1.0000000
****
C     0
S   6   1.00
   3047.5248800             0.0018347
    457.3695180             0.0140373
    103.9486850             0.0688426
     29.2101553             0.2321844
      9.2866630             0.4679413
      3.1639270             0.3623120
S   3   1.00
      7.8682724            -0.1193324
      1.8812885            -0.1608542
      0.5442493             1.1434564
S   1   1.00
      0.1687145             1.0000000
P   3   1.00
      7.8682724             0.0689991
      1.8812885             0.3164240
      0.5442493             0.7443083
P   1   1.00
      0.1687145             1.0000000
****
"""

# CFOUR correlation gradients for water, CFOUR(CC) GRD minus CFOUR(SCF) GRD.
CFOUR_GRADIENT = {
    'CCSD_6-31G_ae': [[0.0, 0.0, -0.0341053991], [0.0, -0.0184274459, 0.0170526996], [0.0, 0.0184274459, 0.0170526996]],
    'CCSD_6-31G_fc': [[0.0, 0.0, -0.0341823], [0.0, -0.0184579885, 0.01709115], [0.0, 0.0184579885, 0.01709115]],
    'CCSD_cc-pVDZ_ae': [[0.0, 0.0, -0.0269223877], [0.0, -0.0128441487, 0.013461193900000001], [0.0, 0.0128441487,
        0.013461193900000001]],
    'CCSD_cc-pVDZ_fc': [[0.0, 0.0, -0.0275888956], [0.0, -0.0132597911, 0.0137944478], [0.0, 0.0132597911, 0.0137944478]],
    'CCSDT_6-31G_ae': [[0.0, 0.0, -0.0352085896], [0.0, -0.0190667754, 0.0176042948], [0.0, 0.0190667754, 0.0176042948]],
    'CCSDT_6-31G_fc': [[0.0, 0.0, -0.035281986700000004], [0.0, -0.0190952026, 0.0176409934], [0.0, 0.0190952026, 0.0176409934]],
    'CCSDT_cc-pVDZ_ae': [[0.0, 0.0, -0.0289237561], [0.0, -0.0136145681, 0.014461878000000001], [0.0, 0.0136145681,
        0.014461878000000001]],
    'CCSDT_cc-pVDZ_fc': [[0.0, 0.0, -0.029587622], [0.0, -0.0140295008, 0.014793811], [0.0, 0.0140295008, 0.014793811]],
}

# CFOUR correlation Hessian (FCMFINAL) and length-gauge APT (DIPDER) for triplet
# CH2, each CFOUR(CCSD) minus CFOUR(SCF).  APT is indexed [A, beta, alpha],
# matching pycc.apt().
CFOUR_CH2 = {
    '6-31G_ae': {
        'hessian': [[-0.011794637600000001, 0.0, 0.0, 0.005897318800000001, -0.0, 0.0, 0.005897318800000001, -0.0, 0.0], [0.0,
            -0.001521291999999952, 0.0, -0.0, 0.0007606460999999842, -0.002184092400000004, -0.0,
            0.0007606460999999842, 0.002184092400000004], [0.0, 0.0, -0.016236286400000022, -0.0,
            -0.0017589387999999984, 0.008118143100000003, 0.0, 0.0017589387999999984, 0.008118143100000003],
            [0.005897318800000001, -0.0, -0.0, -0.0062590471, 0.0, 0.0, 0.0003617283999999999, 0.0, 0.0],
            [-0.0, 0.0007606460999999842, -0.0017589387999999984, 0.0, -0.0012417263000000234,
            0.001971515600000001, 0.0, 0.00048108030000000015, -0.00021257679999999932], [0.0,
            -0.002184092400000004, 0.008118143100000003, 0.0, 0.001971515600000001, -0.0069051257000000005,
            -0.0, 0.00021257679999999932, -0.0012130173999999987], [0.005897318800000001, -0.0, 0.0,
            0.0003617283999999999, 0.0, -0.0, -0.0062590471, 0.0, 0.0], [-0.0, 0.0007606460999999842,
            0.0017589387999999984, 0.0, 0.00048108030000000015, 0.00021257679999999932, 0.0,
            -0.0012417263000000234, -0.001971515600000001], [0.0, 0.002184092400000004, 0.008118143100000003,
            0.0, -0.00021257679999999932, -0.0012130173999999987, 0.0, -0.001971515600000001,
            -0.0069051257000000005]],
        'apt': [[[0.004708498800000016, 0.0, 0.0], [-0.0, 0.002968697799999996, 0.0], [0.0, 0.0, -0.008770053600000008]],
            [[-0.002354249400000008, 0.0, -0.0], [0.0, -0.0014843489000000015, -0.0042471444], [0.0,
            0.00036987819999999283, 0.004385026900000005]], [[-0.002354249400000008, -0.0, 0.0], [0.0,
            -0.0014843489000000015, 0.0042471444], [-0.0, -0.00036987819999999283, 0.004385026900000005]]],
    },
    '6-31G_fc': {
        'hessian': [[-0.0119127833, 0.0, 0.0, 0.0059563915999999995, -0.0, 0.0, 0.0059563915999999995, -0.0, 0.0], [0.0,
            -0.0013668514000000354, 0.0, -0.0, 0.000683425800000026, -0.0022420437000000015, -0.0,
            0.000683425800000026, 0.0022420437000000015], [0.0, 0.0, -0.01625407450000002, -0.0,
            -0.001823840199999996, 0.008127037200000006, 0.0, 0.001823840199999996, 0.008127037200000006],
            [0.0059563915999999995, -0.0, -0.0, -0.0063099291, 0.0, 0.0, 0.00035353749999999997, 0.0, 0.0],
            [-0.0, 0.000683425800000026, -0.001823840199999996, 0.0, -0.0011483118000000236,
            0.002032941999999982, 0.0, 0.0004648861000000003, -0.0002091018], [0.0, -0.0022420435000000127,
            0.008127037200000006, 0.0, 0.0020329419000000015, -0.006918598000000012, -0.0,
            0.00020910169999999867, -0.0012084391999999996], [0.0059563915999999995, -0.0, 0.0,
            0.00035353749999999997, 0.0, -0.0, -0.0063099291, 0.0, 0.0], [-0.0, 0.000683425800000026,
            0.001823840199999996, 0.0, 0.0004648861000000003, 0.0002091018, 0.0, -0.0011483118000000236,
            -0.002032941999999982], [0.0, 0.0022420435000000127, 0.008127037200000006, 0.0,
            -0.00020910169999999867, -0.0012084391999999996, 0.0, -0.0020329419000000015,
            -0.006918598000000012]],
        'apt': [[[0.004995208799999984, 0.0, 0.0], [-0.0, 0.0033355338999999998, 0.0], [0.0, 0.0, -0.0085086323]],
            [[-0.002497604399999992, 0.0, -0.0], [0.0, -0.0016677669000000027, -0.004326551900000001], [0.0,
            0.0003528434999999913, 0.004254316200000004]], [[-0.002497604399999992, -0.0, 0.0], [0.0,
            -0.0016677669000000027, 0.004326551900000001], [-0.0, -0.0003528434999999913,
            0.004254316200000004]]],
    },
    'cc-pVDZ_ae': {
        'hessian': [[-0.0068724701, 0.0, 0.0, 0.0034362350999999998, 0.0, -0.0, 0.0034362350999999998, -0.0, 0.0], [0.0,
            0.00273637569999996, 0.0, 0.0, -0.0013681878999999841, -0.0020428210999999807, -0.0,
            -0.0013681878999999841, 0.0020428210999999807], [0.0, 0.0, -0.014654186099999994, -0.0,
            -0.001745325899999997, 0.007327093100000001, 0.0, 0.001745325899999997, 0.007327093100000001],
            [0.0034362350999999998, 0.0, -0.0, -0.004188989000000001, -0.0, 0.0, 0.0007527540000000001, 0.0,
            -0.0], [0.0, -0.0013681878999999841, -0.0017453258000000027, -0.0, 0.0006152029000000003,
            0.0018940735000000097, 0.0, 0.0007529850000000003, -0.0001487477000000001], [-0.0,
            -0.0020428210000000002, 0.007327093100000001, 0.0, 0.0018940735000000097, -0.0057001183999999955,
            0.0, 0.0001487476000000005, -0.0016269747000000005], [0.0034362350999999998, -0.0, 0.0,
            0.0007527540000000001, 0.0, 0.0, -0.004188989000000001, 0.0, 0.0], [-0.0, -0.0013681878999999841,
            0.0017453258000000027, 0.0, 0.0007529850000000003, 0.0001487477000000001, 0.0,
            0.0006152029000000003, -0.0018940735000000097], [0.0, 0.0020428210000000002, 0.007327093100000001,
            -0.0, -0.0001487476000000005, -0.0016269747000000005, 0.0, -0.0018940735000000097,
            -0.0057001183999999955]],
        'apt': [[[-0.015059411199999984, 0.0, -0.0], [0.0, -0.014078237299999997, -0.0], [-0.0, 0.0, -0.012631239899999994]],
            [[0.0075297054999999835, 0.0, 0.0], [-0.0, 0.007039118699999999, 0.0022687706], [0.0,
            -0.0002085956, 0.0063156199]], [[0.0075297054999999835, -0.0, 0.0], [0.0, 0.007039118699999999,
            -0.0022687706], [0.0, 0.0002085956, 0.0063156199]]],
    },
    'cc-pVDZ_fc': {
        'hessian': [[-0.0074409508, 0.0, 0.0, 0.0037204754, 0.0, -0.0, 0.0037204754, -0.0, 0.0], [0.0, 0.0036604445999999236,
            0.0, 0.0, -0.00183022239999997, -0.0023601340999999942, -0.0, -0.00183022239999997,
            0.0023601340999999942], [0.0, 0.0, -0.015171050399999997, -0.0, -0.0019409934000000073,
            0.007585525199999998, 0.0, 0.0019409934000000073, 0.007585525199999998], [0.0037204754, 0.0, -0.0,
            -0.004482747800000001, -0.0, 0.0, 0.0007622724000000001, 0.0, -0.0], [0.0, -0.00183022239999997,
            -0.0019409935000000017, -0.0, 0.0010664961000000361, 0.002150563800000005, 0.0,
            0.0007637263000000003, -0.00020957030000000147], [-0.0, -0.0023601341999999748,
            0.007585525199999998, 0.0, 0.002150563800000005, -0.00591351309999999, 0.0,
            0.00020957040000000107, -0.0016720121999999997], [0.0037204754, -0.0, 0.0, 0.0007622724000000001,
            0.0, 0.0, -0.004482747800000001, 0.0, 0.0], [-0.0, -0.00183022239999997, 0.0019409935000000017,
            0.0, 0.0007637263000000003, 0.00020957030000000147, 0.0, 0.0010664961000000361,
            -0.002150563800000005], [0.0, 0.0023601341999999748, 0.007585525199999998, -0.0,
            -0.00020957040000000107, -0.0016720121999999997, 0.0, -0.002150563800000005,
            -0.00591351309999999]],
        'apt': [[[-0.01475390539999999, 0.0, -0.0], [0.0, -0.0130502147, -0.0], [-0.0, 0.0, -0.012230269400000007]],
            [[0.007376952699999995, 0.0, 0.0], [-0.0, 0.006525107400000001, 0.0021737858], [0.0,
            -0.00036220120000000217, 0.006115134699999997]], [[0.007376952699999995, -0.0, 0.0], [0.0,
            0.006525107400000001, -0.0021737858], [0.0, 0.00036220120000000217, 0.006115134699999997]]],
    },
}

# Seven-point O(h^6) central difference of PyCC's own CCSD correlation energy at
# h = 2e-3, generated once by scratch gen_partb_fd.py with this test's convergence.
FD_GRADIENT = {
    'CCSD_H2O_6-31G_ae': [[-1.5959455978986625e-13, -2.0122792321330962e-13, -0.03410539911811311], [-1.5959455978986625e-13,
        -0.01842744583874928, 0.01705269955915717], [-2.1510571102112408e-13, 0.018427445838964385,
        0.017052699558928186]],
    'CCSD_H2O_6-31G_fc': [[-1.5265566588595902e-13, -2.0122792321330962e-13, -0.034182299988631815], [-1.5959455978986625e-13,
        -0.018457988417562576, 0.0170911499944304], [-2.0122792321330962e-13, 0.018457988417777682,
        0.0170911499941806]],
    'CCSD_H2O_cc-pVDZ_ae': [[-3.608224830031759e-13, 1.1102230246251565e-13, -0.02692238776151601], [1.1102230246251565e-13,
        -0.012844148765178698, 0.013461193880542899], [3.469446951953614e-13, 0.012844148764901142,
        0.013461193880542899]],
    'CCSD_H2O_cc-pVDZ_fc': [[-3.3306690738754696e-13, 8.326672684688674e-14, -0.02758889569141887], [8.326672684688674e-14,
        -0.01325979115071596, 0.01379444784554984], [3.469446951953614e-13, 0.01325979115046616,
        0.013794447845508206]],
}

# CFOUR CCSD correlation polarizability for water at 6-31G, POLAR minus POLARSCF
# from a PROP=SECOND_ORDER run.
CFOUR_POLAR = {
    'CCSD_6-31G_ae': [[0.07155561460000004, 0.0, -0.0], [0.0, 0.060171358399999875, 0.0], [-0.0, 0.0, 0.17359195389999993]],
    'CCSD_6-31G_fc': [[0.07184158279999986, 0.0, -0.0], [0.0, 0.06112609839999994, 0.0], [-0.0, 0.0, 0.17420342219999974]],
}

# CFOUR open-shell UHF-CCSD(T) correlation gradient for triplet CH2 / cc-pVDZ.
# The same array test_083 uses; repeated rather than imported across test modules.
CFOUR_GRAD_T_CH2_PVDZ = np.array([[0.0, 0.0, -0.0059503317], [0.0, 0.0098478138, 0.0029751658], [0.0, -0.0098478138, 0.0029751658]])


def _wfn(geom, basis, freeze_core, reference):
    """Converged reference.  6-31G uses CFOUR's exact GENBAS contraction."""
    psi4.core.clean()
    psi4.core.clean_options()
    psi4.geometry(geom)
    opts = {'scf_type': 'pk', 'reference': reference, 'freeze_core': freeze_core,
            'e_convergence': 1e-13, 'd_convergence': 1e-13, 'maxiter': 300}
    if basis == '6-31G':
        psi4.set_options(opts)
        psi4.basis_helper(CFOUR_631G, name='cfour631g')
    else:
        opts['basis'] = basis
        psi4.set_options(opts)
    _, wfn = psi4.energy('scf', return_wfn=True)
    return wfn


def _water_deriv(model, basis, freeze_core, route='spatial'):
    """CCderiv for closed-shell water on either orbital route."""
    wfn = _wfn(WATER, basis, freeze_core, 'rhf')
    cc = pycc.ccwfn(wfn, model=model, orbital_basis=route,
                    make_t3_density=(model == 'ccsd(t)'))
    with open(os.devnull, 'w') as dn, contextlib.redirect_stdout(dn):
        cc.solve_cc(1e-13, 1e-13, 300)
    return pycc.CCderiv(cc)


def _ch2_deriv(basis, freeze_core):
    """CCderiv for triplet CH2 on the spin-orbital route (model defaults to CCSD)."""
    wfn = _wfn(CH2, basis, freeze_core, 'uhf')
    cc = pycc.ccwfn(wfn, orbital_basis='spinorbital')
    with open(os.devnull, 'w') as dn, contextlib.redirect_stdout(dn):
        cc.solve_cc(1e-13, 1e-13, 300)
    return pycc.CCderiv(cc)


CASES = [('6-31G', False, 'all-electron'), ('6-31G', True, 'frozen core'),
         ('cc-pVDZ', False, 'all-electron'), ('cc-pVDZ', True, 'frozen core')]


ROUTES = [('spatial', 'spatial'), ('spinorbital', 'spin-orbital')]


@pytest.mark.parametrize('route,route_label', ROUTES)
@pytest.mark.parametrize('basis,freeze_core,case', CASES)
def test_ccsd_gradient_vs_cfour(basis, freeze_core, case, route, route_label):
    """Closed-shell CCSD correlation gradient for water vs the CFOUR GRD oracle.

    The table's only CCSD gradient row was open-shell CH2; this adds the closed-shell path
    on both orbital routes, in both bases and both frozen-core cases."""
    ref = np.array(CFOUR_GRADIENT['CCSD_%s_%s' % (basis, 'fc' if freeze_core else 'ae')])
    g = np.asarray(_water_deriv('ccsd', basis, freeze_core, route).gradient().correlation)
    dev = float(np.max(np.abs(g - ref)))
    record('Gradient', 'CCSD', case, 'cfour', dev, molecule='H2O', ao_basis=basis,
           note=route_label, limited_by='oracle-print')
    assert dev < 1e-9, (basis, case, route, dev, g)
    psi4.core.clean()


@pytest.mark.parametrize('gauge,label', [('canonical', 'spatial'),
                                         ('non-canonical', 'spatial, NCP')])
@pytest.mark.parametrize('basis,freeze_core,case', CASES)
def test_ccsdt_gradient_vs_cfour(basis, freeze_core, case, gauge, label):
    """Closed-shell CCSD(T) correlation gradient for water vs CFOUR, in both perturbed-MO gauges.

    The RHF-CCSD(T) gradient rows were finite-difference only.  Both gauges are checked
    against the same external oracle: the canonical branch carries the oo/vv dependent-pair
    rotations explicitly, the non-canonical branch lets them vanish."""
    ref = np.array(CFOUR_GRADIENT['CCSDT_%s_%s' % (basis, 'fc' if freeze_core else 'ae')])
    d = _water_deriv('ccsd(t)', basis, freeze_core)
    d._gauge_override = gauge
    assert d.perturbed_mo_gauge == gauge
    g = np.asarray(d.gradient().correlation)
    dev = float(np.max(np.abs(g - ref)))
    record('Gradient', 'CCSD(T)', case, 'cfour', dev, molecule='H2O', ao_basis=basis,
           note=label, limited_by='oracle-print')
    assert dev < 1e-9, (basis, case, gauge, dev, g)
    psi4.core.clean()


@pytest.mark.parametrize('basis,freeze_core,case', CASES)
def test_ccsd_gradient_vs_finite_difference(basis, freeze_core, case):
    """Closed-shell CCSD correlation gradient vs a stored finite difference of PyCC's own energy.

    Seven-point O(h^6) central difference of the CCSD CORRELATION energy at h = 2e-3,
    generated once with the same tight convergence this test uses.  Differencing E_corr
    rather than E_total keeps FD round-off, which scales as eps*|f|/h, off a quantity of
    magnitude ~76 a.u.  This layer shares no derivative machinery with the analytic code at
    all, so it validates the relaxed density and the MO Z-vector independently of CFOUR."""
    ref = np.array(FD_GRADIENT['CCSD_H2O_%s_%s' % (basis, 'fc' if freeze_core else 'ae')])
    g = np.asarray(_water_deriv('ccsd', basis, freeze_core).gradient().correlation)
    dev = float(np.max(np.abs(g - ref)))
    record('Gradient', 'CCSD', case, 'fd-energy', dev, molecule='H2O', ao_basis=basis,
           note='spatial', limited_by='fd-truncation')
    assert dev < 1e-9, (basis, case, dev, g)
    psi4.core.clean()


CH2_CASES = [('6-31G', False, 'all-electron'),
             ('6-31G', True, 'frozen core'),
             pytest.param('cc-pVDZ', False, 'all-electron', marks=pytest.mark.slow),
             pytest.param('cc-pVDZ', True, 'frozen core', marks=pytest.mark.slow)]


@pytest.mark.parametrize('route,route_label', ROUTES)
@pytest.mark.parametrize('freeze_core,case', [(False, 'all-electron'), (True, 'frozen core')])
def test_ccsd_polarizability_631g_vs_cfour(freeze_core, case, route, route_label):
    """Closed-shell CCSD static polarizability for water at 6-31G vs CFOUR.

    The polarizability block had no CCSD 6-31G rows at all while CCSD(T) had four, so the
    two methods could not be compared at the same basis.  Oracle is POLAR minus POLARSCF
    from one PROP=SECOND_ORDER run."""
    ref = np.array(CFOUR_POLAR['CCSD_6-31G_%s' % ('fc' if freeze_core else 'ae')])
    d = _water_deriv('ccsd', '6-31G', freeze_core, route)
    a = np.asarray(pycc.polarizability(d).correlation).reshape(3, 3)
    dev = float(np.max(np.abs(a - ref)))
    record('Static polarizability', 'CCSD', case, 'cfour', dev, molecule='H2O',
           ao_basis='6-31G', note=route_label, limited_by='oracle-print')
    assert dev < 1e-9, (case, route, dev)
    psi4.core.clean()


@pytest.mark.slow
def test_so_ccsdt_gradient_ch2_pvdz_noncanonical():
    """Open-shell UHF-CCSD(T) correlation gradient for CH2 / cc-pVDZ in the non-canonical gauge.

    The canonical companion lives in test_083 and the 6-31G gauge pair in test_108; this is
    the missing cc-pVDZ non-canonical entry, so both gauges are anchored to CFOUR in both
    bases.  Oracle is the same CFOUR GRD array test_083 uses, repeated here rather than
    imported across test modules."""
    wfn = _wfn(CH2, 'cc-pVDZ', False, 'uhf')
    cc = pycc.ccwfn(wfn, model='ccsd(t)', orbital_basis='spinorbital', make_t3_density=True)
    with open(os.devnull, 'w') as dn, contextlib.redirect_stdout(dn):
        cc.solve_cc(1e-13, 1e-13, 300)
    d = pycc.CCderiv(cc)
    d._gauge_override = 'non-canonical'
    assert d.perturbed_mo_gauge == 'non-canonical'
    g = np.asarray(d.gradient().correlation)
    dev = float(np.max(np.abs(g - CFOUR_GRAD_T_CH2_PVDZ)))
    record('Gradient', 'CCSD(T)', 'all-electron', 'cfour', dev, molecule='CH2',
           ao_basis='cc-pVDZ', note='spin-orbital, NCP', limited_by='oracle-print')
    assert dev < 1e-9, dev
    psi4.core.clean()


@pytest.mark.parametrize('basis,freeze_core,case', CH2_CASES)
def test_so_ccsd_hessian_ch2_vs_cfour(basis, freeze_core, case):
    """Open-shell UHF-CCSD correlation Hessian for triplet CH2 vs the CFOUR FCMFINAL oracle.

    Replaces H2O+/STO-3G as the table's open-shell CCSD Hessian entry, at the cc-pVDZ and
    6-31G level the rest of the table now uses."""
    ref = np.array(CFOUR_CH2['%s_%s' % (basis, 'fc' if freeze_core else 'ae')]['hessian'])
    h = np.asarray(pycc.hessian(_ch2_deriv(basis, freeze_core)).correlation).reshape(9, 9)
    dev = float(np.max(np.abs(h - ref)))
    record('Hessian', 'CCSD', case, 'cfour', dev, molecule='CH2', ao_basis=basis,
           note='spin-orbital', limited_by='oracle-print')
    assert dev < 1e-9, (basis, case, dev)
    assert np.max(np.abs(h - h.T)) < 1e-9                     # symmetric
    psi4.core.clean()


@pytest.mark.parametrize('basis,freeze_core,case', CH2_CASES)
def test_so_ccsd_apt_ch2_vs_cfour(basis, freeze_core, case):
    """Open-shell UHF-CCSD correlation length-gauge APT for triplet CH2 vs the CFOUR DIPDER oracle.

    The APT block had no open-shell CCSD entry; this is the suite's first."""
    ref = np.array(CFOUR_CH2['%s_%s' % (basis, 'fc' if freeze_core else 'ae')]['apt'])
    a = np.asarray(pycc.apt(_ch2_deriv(basis, freeze_core)).correlation).reshape(3, 3, 3)
    dev = float(np.max(np.abs(a - ref)))
    record('APT (length gauge)', 'CCSD', case, 'cfour', dev, molecule='CH2',
           ao_basis=basis, note='spin-orbital', limited_by='oracle-print')
    assert dev < 1e-9, (basis, case, dev)
    psi4.core.clean()
