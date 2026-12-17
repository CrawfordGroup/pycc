"""MP1 AAT and velocity-gauge APT, pycc.aat/pycc.apt(..., variant='mp1'): (P)-H2O2/STO-3G,
all-electron and frozen core, both spin paths.  Reference: enantiopy (independent implementation).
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
    [-0.0045215323,  0.0093140903,  0.0280578326],
    [ 0.0993647085, -0.1164549831,  0.3046367383],
    [-0.1692506450, -0.1866060905,  0.1294420089],
    [-0.0045215323,  0.0093140903, -0.0280578326],
    [ 0.0993647085, -0.1164549831, -0.3046367383],
    [ 0.1692506450,  0.1866060905,  0.1294420089],
    [-0.0025055488,  0.1060878029, -0.1731326555],
    [-0.0666030302, -0.1880587888,  0.6407994864],
    [ 0.1415715388, -0.5286425334,  0.1845395819],
    [-0.0025055488,  0.1060878029,  0.1731326555],
    [-0.0666030302, -0.1880587888, -0.6407994864],
    [-0.1415715388,  0.5286425334,  0.1845395819],
])

AAT_FC = np.array([
    [-0.0045215045,  0.0093140928,  0.0280579043],
    [ 0.0993648850, -0.1164552621,  0.3046366410],
    [-0.1692509438, -0.1866057467,  0.1294422032],
    [-0.0045215045,  0.0093140928, -0.0280579043],
    [ 0.0993648850, -0.1164552621, -0.3046366410],
    [ 0.1692509438,  0.1866057467,  0.1294422032],
    [-0.0025090502,  0.1061114045, -0.1731658237],
    [-0.0665901335, -0.1880794629,  0.6408084940],
    [ 0.1415486885, -0.5286298932,  0.1845650917],
    [-0.0025090502,  0.1061114045,  0.1731658237],
    [-0.0665901335, -0.1880794629, -0.6408084940],
    [-0.1415486885,  0.5286298932,  0.1845650917],
])

VG_AE = np.array([
    [ 0.9583660122,  0.1715463647,  0.1037115576],
    [ 0.0769126891,  0.3208797528, -0.3479639505],
    [ 0.0428876437, -0.3433554704,  0.6526935281],
    [ 0.9583660122,  0.1715463647, -0.1037115576],
    [ 0.0769126891,  0.3208797528,  0.3479639505],
    [-0.0428876437,  0.3433554704,  0.6526935281],
    [ 6.8063199038,  0.0638577103,  0.1626558574],
    [ 0.1580945181,  7.2951517956, -0.5574475145],
    [ 0.2598883070, -0.5490758801,  7.8094451761],
    [ 6.8063199038,  0.0638577103, -0.1626558574],
    [ 0.1580945181,  7.2951517956,  0.5574475145],
    [-0.2598883070,  0.5490758801,  7.8094451761],
])

VG_FC = np.array([
    [ 0.9583698442,  0.1715467404,  0.1037117385],
    [ 0.0769146960,  0.3208806639, -0.3479648542],
    [ 0.0428887241, -0.3433563625,  0.6526954102],
    [ 0.9583698442,  0.1715467404, -0.1037117385],
    [ 0.0769146960,  0.3208806639,  0.3479648542],
    [-0.0428887241,  0.3433563625,  0.6526954102],
    [ 6.8062688735,  0.0638505364,  0.1626489215],
    [ 0.1580753367,  7.2951063115, -0.5574526836],
    [ 0.2598824740, -0.5490814910,  7.8094052411],
    [ 6.8062688735,  0.0638505364, -0.1626489215],
    [ 0.1580753367,  7.2951063115,  0.5574526836],
    [-0.2598824740,  0.5490814910,  7.8094052411],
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

VARIANT = 'mp1'


def test_mp1_aat_all_electron():
    for ob in ('spatial', 'spinorbital'):
        A = np.asarray(pycc.aat(pycc.MPderiv(_mpwfn(ob)), variant=VARIANT).electronic).reshape(-1, 3)
        assert np.max(np.abs(A - AAT_AE)) < 1e-9, (ob, np.max(np.abs(A - AAT_AE)))


def test_mp1_aat_frozen_core():
    for ob in ('spatial', 'spinorbital'):
        A = np.asarray(pycc.aat(pycc.MPderiv(_mpwfn(ob, 'true')), variant=VARIANT).electronic).reshape(-1, 3)
        assert np.max(np.abs(A - AAT_FC)) < 1e-9, (ob, np.max(np.abs(A - AAT_FC)))


def test_mp1_vg_apt_all_electron():
    for ob in ('spatial', 'spinorbital'):
        P = np.asarray(pycc.apt(pycc.MPderiv(_mpwfn(ob)), gauge='velocity',
                                  variant=VARIANT).total).reshape(-1, 3)
        assert np.max(np.abs(P - VG_AE)) < 1e-9, (ob, np.max(np.abs(P - VG_AE)))


def test_mp1_vg_apt_frozen_core():
    for ob in ('spatial', 'spinorbital'):
        P = np.asarray(pycc.apt(pycc.MPderiv(_mpwfn(ob, 'true')), gauge='velocity',
                                  variant=VARIANT).total).reshape(-1, 3)
        assert np.max(np.abs(P - VG_FC)) < 1e-9, (ob, np.max(np.abs(P - VG_FC)))


def test_mp1_gauge_invariance():
    for fc in ('false', 'true'):
        for ob in ('spatial', 'spinorbital'):
            d = pycc.MPderiv(_mpwfn(ob, fc))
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


def test_mp1_vg_apt_sum_rule():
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

def test_mp1_size_extensivity():
    d = pycc.MPderiv(_mpwfn(basis='6-31G'))
    A = np.asarray(pycc.aat(d, variant=VARIANT).correlation)
    P = np.asarray(pycc.apt(d, gauge='velocity', variant=VARIANT).correlation)
    d2 = pycc.MPderiv(_mpwfn(geom=H2O2_HE, basis='6-31G'))
    A2 = np.asarray(pycc.aat(d2, variant=VARIANT).correlation)
    P2 = np.asarray(pycc.apt(d2, gauge='velocity', variant=VARIANT).correlation)
    assert np.max(np.abs(A2[:4] - A)) < 1e-10, np.max(np.abs(A2[:4] - A))
    assert np.max(np.abs(P2[:4] - P)) < 1e-10, np.max(np.abs(P2[:4] - P))
    # the unit-normalized default is not size extensive
    assert np.max(np.abs(np.asarray(pycc.aat(d2).correlation)[:4] - np.asarray(pycc.aat(d).correlation))) > 1e-6


def test_mp1_from_ccsd():
    """CCSD AAT/VG-APT code with T1 = 0, T2 = first-order doubles, Lambda2 = 2(2 T2 - T2^T) and the
    first-order perturbed doubles in place of the perturbed CC amplitudes reproduces MP1 exactly."""
    from pycc.ccdensity import ccdensity

    def lambda2(t2):
        return 2.0 * (2.0 * t2 - t2.swapaxes(2, 3))

    for fc in ('false', 'true'):
        mp = _mpwfn(freeze_core=fc)
        d = pycc.MPderiv(mp)
        A = np.asarray(pycc.aat(d, variant=VARIANT).correlation)
        P = np.asarray(pycc.apt(d, gauge='velocity', variant=VARIANT).correlation)
        o, v, c = mp.o, mp.v, d.contract
        t2, Dijab = np.asarray(mp.t2), np.asarray(mp.Dijab)
        cc = pycc.ccwfn(mp.ref)
        ccd = pycc.CCderiv(cc)
        cc.t1 = np.zeros_like(np.asarray(cc.t1))
        cc.t2 = t2.copy()
        ccd.cclambda.l1 = np.zeros_like(np.asarray(ccd.cclambda.l1))
        ccd.cclambda.l2 = lambda2(t2)
        ccd.ccdensity = ccdensity(cc, ccd.cclambda)
        t1_zero = np.zeros_like(np.asarray(cc.t1))

        def mp1_record(pert, gauge='non-canonical', **kw):
            if pert.kind == 'nuclear':
                dt2 = np.asarray(d._perturbed_t2_stored(pert)).real
                return t1_zero, dt2, t1_zero, lambda2(dt2)
            dF, _ = ccd._cc_perturbed_ints(pert, gauge)
            dERI = ccd._cc_perturbed_eri(pert, gauge)
            dt2 = (dERI.swapaxes(0, 2).swapaxes(1, 3)[o, o, v, v]
                   + c('ac,ijcb->ijab', dF[v, v], t2) + c('bc,ijac->ijab', dF[v, v], t2)
                   - c('ki,kjab->ijab', dF[o, o], t2) - c('kj,ikab->ijab', dF[o, o], t2)) / Dijab
            # imaginary perturbation: the perturbed Lambda has the opposite sign
            return t1_zero, dt2, t1_zero, -lambda2(dt2)

        ccd._cc_amplitude_record = mp1_record
        assert np.max(np.abs(np.asarray(ccd._correlation_aat()) - A)) < 1e-12
        assert np.max(np.abs(np.asarray(ccd._correlation_velocity_dipole_derivatives()) - P)) < 1e-12
