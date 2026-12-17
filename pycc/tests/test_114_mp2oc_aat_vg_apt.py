"""Order-consistent MP2 AAT and velocity-gauge APT, pycc.aat/pycc.apt(..., variant='order-consistent'):
(P)-H2O2/STO-3G, all-electron and frozen core.  Reference: enantiopy (independent implementation).
"""

import psi4
import pycc
import numpy as np


# (P)-hydrogen peroxide, manuscript geometry (a.u.); atom order H,H,O,O.
H2O2 = """
H -1.780954530308296   1.411647335546379   0.872055376436941
H  1.780954530308296  -1.411647335546379   0.872055376436941
O -1.371214332646589  -0.115525249760340  -0.054947416764017
O  1.371214332646589   0.115525249760340  -0.054947416764017
no_com
no_reorient
symmetry c1
units bohr
"""

AAT_AE = np.array([
    [-0.0048558068,  0.0158564164,  0.0196997477],
    [ 0.1010661984, -0.1246830653,  0.3121808591],
    [-0.1729584144, -0.1883789473,  0.1376511670],
    [-0.0048558068,  0.0158564164, -0.0196997477],
    [ 0.1010661984, -0.1246830653, -0.3121808591],
    [ 0.1729584144,  0.1883789473,  0.1376511670],
    [-0.0020493088,  0.1004337517, -0.1561978138],
    [-0.0683083827, -0.1796134528,  0.6336115343],
    [ 0.1495026629, -0.5289153994,  0.1758606819],
    [-0.0020493088,  0.1004337517,  0.1561978138],
    [-0.0683083827, -0.1796134528, -0.6336115343],
    [-0.1495026629,  0.5289153994,  0.1758606819],
])

AAT_FC = np.array([
    [-0.0048538917,  0.0158577733,  0.0197013241],
    [ 0.1010670950, -0.1246666537,  0.3121669074],
    [-0.1729602463, -0.1883830048,  0.1376335544],
    [-0.0048538917,  0.0158577733, -0.0197013241],
    [ 0.1010670950, -0.1246666537, -0.3121669074],
    [ 0.1729602463,  0.1883830048,  0.1376335544],
    [-0.0020584871,  0.1004774742, -0.1562643348],
    [-0.0682927031, -0.1796561591,  0.6336939276],
    [ 0.1494718599, -0.5289735000,  0.1759130405],
    [-0.0020584871,  0.1004774742,  0.1562643348],
    [-0.0682927031, -0.1796561591, -0.6336939276],
    [-0.1494718599,  0.5289735000,  0.1759130405],
])

VG_AE = np.array([
    [ 0.9618446076,  0.1785367131,  0.1080074697],
    [ 0.0890257902,  0.3013976448, -0.3587287994],
    [ 0.0508277739, -0.3542399884,  0.6434359180],
    [ 0.9618446076,  0.1785367131, -0.1080074697],
    [ 0.0890257902,  0.3013976448,  0.3587287994],
    [-0.0508277739,  0.3542399884,  0.6434359180],
    [ 6.8055074251,  0.0552565234,  0.1595661784],
    [ 0.1450610951,  7.3140635590, -0.5492493342],
    [ 0.2451446254, -0.5412350540,  7.8197171046],
    [ 6.8055074251,  0.0552565234, -0.1595661784],
    [ 0.1450610951,  7.3140635590,  0.5492493342],
    [-0.2451446254,  0.5412350540,  7.8197171046],
])

VG_FC = np.array([
    [ 0.9618788279,  0.1785386295,  0.1080128639],
    [ 0.0890423796,  0.3014528632, -0.3586933555],
    [ 0.0508334428, -0.3542038227,  0.6434520059],
    [ 0.9618788279,  0.1785386295, -0.1080128639],
    [ 0.0890423796,  0.3014528632,  0.3586933555],
    [-0.0508334428,  0.3542038227,  0.6434520059],
    [ 6.8054718228,  0.0552346368,  0.1595351991],
    [ 0.1450095370,  7.3140044544, -0.5492891216],
    [ 0.2451089305, -0.5412673414,  7.8196699705],
    [ 6.8054718228,  0.0552346368, -0.1595351991],
    [ 0.1450095370,  7.3140044544,  0.5492891216],
    [-0.2451089305,  0.5412673414,  7.8196699705],
])


def _mpwfn(orbital_basis='spatial', freeze_core='false', geom=H2O2, basis='STO-3G'):
    psi4.core.clean()
    psi4.core.clean_options()
    psi4.geometry(geom)
    psi4.set_options({'basis': basis, 'scf_type': 'pk', 'freeze_core': freeze_core,
                      'e_convergence': 1e-12, 'd_convergence': 1e-12})
    _, wfn = psi4.energy('scf', return_wfn=True)
    mp = pycc.MPwfn(wfn, orbital_basis=orbital_basis)
    mp.compute_energy()
    return mp


# H2O2 with a distant He, non-polarizable in 6-31G (s functions only): the H2O2 block of the tensors must not change.
H2O2_HE = H2O2.replace('no_com', 'He 0.0 0.0 40.0\nno_com')

VARIANT = 'order-consistent'


def test_mp2oc_aat_all_electron():
    A = np.asarray(pycc.aat(pycc.MPderiv(_mpwfn()), variant=VARIANT).electronic).reshape(-1, 3)
    assert np.max(np.abs(A - AAT_AE)) < 1e-9, np.max(np.abs(A - AAT_AE))


def test_mp2oc_aat_frozen_core():
    A = np.asarray(pycc.aat(pycc.MPderiv(_mpwfn(freeze_core='true')), variant=VARIANT).electronic).reshape(-1, 3)
    assert np.max(np.abs(A - AAT_FC)) < 1e-9, np.max(np.abs(A - AAT_FC))


def test_mp2oc_vg_apt_all_electron():
    P = np.asarray(pycc.apt(pycc.MPderiv(_mpwfn()), gauge='velocity',
                              variant=VARIANT).total).reshape(-1, 3)
    assert np.max(np.abs(P - VG_AE)) < 1e-9, np.max(np.abs(P - VG_AE))


def test_mp2oc_vg_apt_frozen_core():
    P = np.asarray(pycc.apt(pycc.MPderiv(_mpwfn(freeze_core='true')), gauge='velocity',
                              variant=VARIANT).total).reshape(-1, 3)
    assert np.max(np.abs(P - VG_FC)) < 1e-9, np.max(np.abs(P - VG_FC))


def test_mp2oc_gauge_invariance():
    for fc in ('false', 'true'):
        d = pycc.MPderiv(_mpwfn(freeze_core=fc))
        A = np.asarray(pycc.aat(d, variant=VARIANT).correlation)
        P = np.asarray(pycc.apt(d, gauge='velocity', variant=VARIANT).correlation)
        canonical = np.asarray(pycc.aat(d, orbital_gauge='canonical', variant=VARIANT).correlation)
        assert np.max(np.abs(A - canonical)) < 1e-9
        canonical = np.asarray(pycc.apt(d, gauge='velocity', orbital_gauge='canonical',
                                         variant=VARIANT).correlation)
        assert np.max(np.abs(P - canonical)) < 1e-9
        d._gauge_override = 'canonical'
        assert np.max(np.abs(A - np.asarray(pycc.aat(d, variant=VARIANT).correlation))) < 1e-9
        assert np.max(np.abs(P - np.asarray(pycc.apt(d, gauge='velocity', variant=VARIANT).correlation))) < 1e-9


def test_mp2oc_vg_apt_sum_rule():
    """Charge sum rule sum_A P^A = 0 (neutral H2O2): exact for the shared length-gauge APT, violated
    by the velocity-gauge APT in a finite basis, with the violation carried by the reference."""
    for fc in ('false', 'true'):
        d = pycc.MPderiv(_mpwfn(freeze_core=fc))
        lg = np.asarray(pycc.apt(d, gauge='length').total).reshape(-1, 3, 3).sum(0)
        vg = pycc.apt(d, gauge='velocity', variant=VARIANT)
        total = np.asarray(vg.total).reshape(-1, 3, 3).sum(0)
        correlation = np.asarray(vg.correlation).reshape(-1, 3, 3).sum(0)
        assert np.max(np.abs(lg)) < 1e-10, np.max(np.abs(lg))
        assert np.max(np.abs(total)) > 1.0
        assert np.max(np.abs(correlation)) < 1e-2 * np.max(np.abs(total)), np.max(np.abs(correlation))

def test_mp2oc_size_extensivity():
    d = pycc.MPderiv(_mpwfn(basis='6-31G'))
    A = np.asarray(pycc.aat(d, variant=VARIANT).correlation)
    P = np.asarray(pycc.apt(d, gauge='velocity', variant=VARIANT).correlation)
    d2 = pycc.MPderiv(_mpwfn(geom=H2O2_HE, basis='6-31G'))
    A2 = np.asarray(pycc.aat(d2, variant=VARIANT).correlation)
    P2 = np.asarray(pycc.apt(d2, gauge='velocity', variant=VARIANT).correlation)
    assert np.max(np.abs(A2[:4] - A)) < 1e-10, np.max(np.abs(A2[:4] - A))
    assert np.max(np.abs(P2[:4] - P)) < 1e-10, np.max(np.abs(P2[:4] - P))


def test_mp2oc_from_ccsd():
    """The order-consistent tensors are the lambda^2 coefficients of the CCSD tensors under
    H = F + lambda W: the CC and perturbed-CC solves see lambda-scaled two-electron integrals, the
    orbital response and one-electron perturbed integrals stay at lambda = 1.  Degree-6 fit on
    seven points; the lambda^0 and lambda^1 coefficients vanish."""
    from pycc.cphf import Perturbation

    def ccsd_tensors(lam, fc):
        cc = pycc.ccwfn(_mpwfn(freeze_core=fc).ref)
        ERI, L = np.array(cc.H.ERI), np.array(cc.H.L)
        cc.H.ERI, cc.H.L = lam * ERI, lam * L
        ccd = pycc.CCderiv(cc, e_conv=1e-12, r_conv=1e-12, maxiter=300)
        cc.H.ERI, cc.H.L = ERI, L
        perts = [Perturbation('nuclear', (A, c)) for A in range(4) for c in range(3)]
        perts += [Perturbation(k, g) for k in ('magnetic', 'vecpot') for g in range(3)]
        perturbed_ints = {p: ccd._cc_perturbed_ints(p) for p in perts}
        perturbed_eri = {p: lam * ccd._cc_perturbed_eri(p) for p in perts}
        cc.H.ERI, cc.H.L = lam * ERI, lam * L
        ccd._cc_perturbed_ints = lambda p, gauge='non-canonical': perturbed_ints[p]
        ccd._cc_perturbed_eri = lambda p, gauge='non-canonical': perturbed_eri[p]
        return (np.asarray(ccd._correlation_aat()).ravel(),
                np.asarray(ccd._correlation_velocity_dipole_derivatives()).ravel())

    lam = np.array([0.0, 0.025, -0.025, 0.05, -0.05, 0.075, -0.075])
    for fc in ('false', 'true'):
        d = pycc.MPderiv(_mpwfn(freeze_core=fc))
        A = np.asarray(pycc.aat(d, variant=VARIANT).correlation).ravel()
        P = np.asarray(pycc.apt(d, gauge='velocity', variant=VARIANT).correlation).ravel()
        tensors = [ccsd_tensors(x, fc) for x in lam]
        coef_aat = np.polyfit(lam, np.array([a for a, _ in tensors]), 6)[::-1]
        coef_vg = np.polyfit(lam, np.array([p for _, p in tensors]), 6)[::-1]
        for coef, ref in ((coef_aat, A), (coef_vg, P)):
            assert np.max(np.abs(coef[0])) < 1e-12 and np.max(np.abs(coef[1])) < 1e-9
            assert np.max(np.abs(coef[2] - ref)) < 1e-9, np.max(np.abs(coef[2] - ref))

def test_mp2oc_spinorbital_raises():
    d = pycc.MPderiv(_mpwfn('spinorbital'))
    for call in (lambda: pycc.aat(d, variant=VARIANT), lambda: pycc.apt(d, gauge='velocity', variant=VARIANT)):
        try:
            call()
            assert False
        except NotImplementedError:
            pass
