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


def _mpwfn(orbital_basis='spatial', freeze_core='false'):
    psi4.core.clean()
    psi4.core.clean_options()
    psi4.geometry(H2O2)
    psi4.set_options({'basis': 'STO-3G', 'scf_type': 'pk', 'freeze_core': freeze_core,
                      'e_convergence': 1e-12, 'd_convergence': 1e-12})
    _, wfn = psi4.energy('scf', return_wfn=True)
    mp = pycc.MPwfn(wfn, orbital_basis=orbital_basis)
    mp.compute_energy()
    return mp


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
        V = np.asarray(pycc.apt(pycc.MPderiv(_mpwfn(ob)), gauge='velocity', variant=VARIANT).total).reshape(-1, 3)
        assert np.max(np.abs(V - VG_AE)) < 1e-9, (ob, np.max(np.abs(V - VG_AE)))


def test_mp1_vg_apt_frozen_core():
    for ob in ('spatial', 'spinorbital'):
        V = np.asarray(pycc.apt(pycc.MPderiv(_mpwfn(ob, 'true')), gauge='velocity', variant=VARIANT).total).reshape(-1, 3)
        assert np.max(np.abs(V - VG_FC)) < 1e-9, (ob, np.max(np.abs(V - VG_FC)))


def test_mp1_gauge_invariance():
    for fc in ('false', 'true'):
        for ob in ('spatial', 'spinorbital'):
            d = pycc.MPderiv(_mpwfn(ob, fc))
            A = np.asarray(pycc.aat(d, variant=VARIANT).correlation)
            P = np.asarray(pycc.apt(d, gauge='velocity', variant=VARIANT).correlation)
            assert np.max(np.abs(A - np.asarray(pycc.aat(d, orbital_gauge='canonical', variant=VARIANT).correlation))) < 1e-9
            assert np.max(np.abs(P - np.asarray(pycc.apt(d, gauge='velocity', orbital_gauge='canonical', variant=VARIANT).correlation))) < 1e-9
            d._gauge_override = 'canonical'
            assert np.max(np.abs(A - np.asarray(pycc.aat(d, variant=VARIANT).correlation))) < 1e-9
            assert np.max(np.abs(P - np.asarray(pycc.apt(d, gauge='velocity', variant=VARIANT).correlation))) < 1e-9
