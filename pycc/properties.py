"""Molecular-property facade: uniform access to the analytic derivative properties, each returned
as its additive physical decomposition

    total = nuclear + reference + correlation

Every property is a method on the object that owns it -- a **derivative driver**
(``CCderiv``/``MPderiv``/``CIderiv``, which owns the solve and the correlation-derivative methods) or,
for a reference-only value, a bare ``HFwfn`` (its correlation block is zero).  ``pycc.hessian(x)`` and
the other module-level names are thin wrappers around ``x.hessian()`` etc., kept for discoverability.
Each returns a :class:`PropertyComponents`; the pieces are genuinely computed apart (the correlation
contribution is built from correlation quantities only, never as ``total - reference``).

Dispatch is explicit: each assembler below reads the reference block from the SCF ``HFwfn`` (its own
if the caller *is* an ``HFwfn``, else the driver's cached ``_reference_hf()``) and the correlation
block from the driver's ``_correlation_*`` method (zero for an ``HFwfn``).  No registry, no
name-keyed lookup.
"""

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import qcelemental as qcel

from .utils import field
from .timing import timer

#: Dipole polarizability atomic units (Bohr^3) to Angstrom^3 (= (a0 in Angstrom)^3), and the photon
#: wavelength (nm) per field frequency omega (Eh): ``lambda = NM_PER_EH / omega`` (= 1e7 nm/cm over
#: the Hartree-to-wavenumber relation).  Sourced from qcelemental so they track the same CODATA
#: revision as every other constant psi4 uses.
ANG3_PER_AU = (qcel.constants.get('bohr radius') * 1e10) ** 3
NM_PER_EH = 1e7 / (qcel.constants.get('hartree-inverse meter relationship') / 100.0)
#: Electric dipole moment atomic units (e a0) to Debye.
DEBYE_PER_AU = qcel.constants.conversion_factor('e * bohr', 'debye')

# hartree -> wavenumber, the conventional unit for a DBOC
CM_PER_EH = qcel.constants.get('hartree-inverse meter relationship') / 100.0


@dataclass(frozen=True)
class PropertyComponents:
    """Additive decomposition of a molecular-property tensor::

        total = nuclear + reference + correlation

    all the same shape.  ``reference`` is the SCF electronic contribution, ``correlation`` the
    post-SCF (e.g. MP2) correction -- an all-zeros array for an SCF wavefunction.  ``origin``
    records the coordinate/gauge origin used by origin-dependent properties (the AAT), else
    ``None``.

    Access is by name (never by position): ``.total`` and ``.electronic`` are derived so they
    can never drift out of sync with the stored pieces; ``.scf`` and ``.hf`` are aliases of
    ``.reference``.
    """

    nuclear: np.ndarray
    reference: np.ndarray
    correlation: np.ndarray
    origin: Optional[Tuple[float, float, float]] = None

    @property
    def total(self) -> np.ndarray:
        """nuclear + reference + correlation."""
        return self.nuclear + self.reference + self.correlation

    @property
    def electronic(self) -> np.ndarray:
        """reference + correlation (the full electronic contribution)."""
        return self.reference + self.correlation

    @property
    def scf(self) -> np.ndarray:
        """Alias of :attr:`reference`."""
        return self.reference

    @property
    def hf(self) -> np.ndarray:
        """Alias of :attr:`reference`."""
        return self.reference

    def report(self, name: str, unit: str = "a.u.", params=None, summary=None) -> "PropertyComponents":
        """Print the property as an SCF / correlation / total breakdown and return ``self``
        (so a facade can ``return components.report(...)``).  ``SCF`` is the full SCF-level value
        ``nuclear + reference`` (what a bare Hartree-Fock calculation gives), ``correlation`` the
        post-SCF correction, and ``total`` their sum -- so ``SCF + correlation = total``.

        ``params`` is an optional list of ``(label, value)`` rows printed above the tensor (e.g. the
        field frequency of a polarizability); ``summary`` an optional list printed below it (e.g. the
        isotropic invariant)."""
        scf = self.nuclear + self.reference
        pre = " " * 17

        def fmt(a):
            return np.array2string(np.asarray(a), precision=8, suppress_small=True,
                                   separator=", ", prefix=pre)

        print("\n" + "=" * 70)
        print("%s  (%s)" % (name, unit))
        print("=" * 70)
        for label, value in (params or []):
            print(field(label, value))
        print("  SCF          : " + fmt(scf))
        print("  correlation  : " + fmt(self.correlation))
        print("  total        : " + fmt(self.total))
        for label, value in (summary or []):
            print(field(label, value))
        return self


# ------------------------------------------------------------------------------------------------
# Nuclear-only contributions (geometry + charge; no wavefunction).  One helper per property whose
# total carries a nuclear term (the gradient/Hessian nuclear terms are the nuclear-repulsion
# derivatives, taken from Derivatives; polarizability has no nuclear term).
# ------------------------------------------------------------------------------------------------

# Levi-Civita symbol eps_{alpha,beta,gamma}
_LEVI_CIVITA = np.zeros((3, 3, 3))
for _a, _b, _g in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
    _LEVI_CIVITA[_a, _b, _g] = 1.0
    _LEVI_CIVITA[_a, _g, _b] = -1.0


def _nuclear_dipole(mol) -> np.ndarray:
    """Nuclear contribution to the electric dipole (a.u.), shape ``(3,)``: ``sum_A Z_A R_A``."""
    geom = np.asarray(mol.geometry().np)
    Z = np.array([mol.Z(A) for A in range(mol.natom())])
    return np.einsum('a,ax->x', Z, geom)


def _nuclear_apt(mol) -> np.ndarray:
    """Nuclear contribution to the APT (length or velocity gauge), shape ``(natom, 3, 3)``
    indexed ``[A, beta, alpha]``: ``Z_A delta_{alpha,beta}``."""
    natom = mol.natom()
    nuc = np.zeros((natom, 3, 3))
    for A in range(natom):
        for a in range(3):
            nuc[A, a, a] = mol.Z(A)
    return nuc


def _nuclear_aat(mol, origin) -> np.ndarray:
    """Nuclear contribution to the AAT (a.u.), shape ``(natom, 3, 3)``::

        I^A_{alpha,beta} = (Z_A / 4) sum_gamma eps_{alpha,beta,gamma} (R_{A,gamma} - O_gamma)

    ``origin`` O (in the molecule's frame, bohr); ``None`` -> the coordinate origin (0, 0, 0)."""
    natom = mol.natom()
    R = np.asarray(mol.geometry().np)                    # (natom, 3), bohr, input frame
    O = np.zeros(3) if origin is None else np.asarray(origin, dtype=float)
    Z = np.array([mol.Z(A) for A in range(natom)])
    return 0.25 * Z[:, None, None] * np.einsum('abg,Ag->Aab', _LEVI_CIVITA, R - O)


# ------------------------------------------------------------------------------------------------
# Property facade: each assembler reads the reference and correlation blocks by explicit method
# call (no registry, no name-keyed dispatch) and packs the PropertyComponents decomposition.  The
# public ``x.hessian()`` etc. methods on HFwfn / the drivers are thin delegators to these.
# ------------------------------------------------------------------------------------------------


def _wavefunction(obj):
    """The underlying wavefunction of ``obj``: ``obj.wfn`` if ``obj`` is a derivative driver, else
    ``obj`` itself (an ``HFwfn``).  The nuclear terms (molecule / nuclear-repulsion derivatives)
    live on the wavefunction regardless of what was handed in."""
    from .correlatedderivs import CorrelatedDerivs
    return obj.wfn if isinstance(obj, CorrelatedDerivs) else obj


def _is_hf(obj) -> bool:
    """True if ``obj`` is a bare ``HFwfn`` (reference-only: its correlation block is zero)."""
    from .hfwfn import HFwfn
    return isinstance(obj, HFwfn)


def _require_driver(obj) -> None:
    """Reject a bare wavefunction: the facades take a derivative driver (or an HFwfn), never an
    xxwfn -- the driver owns the solve/response cache, so pinning the routes to it keeps results from
    silently going stale under a re-solve."""
    from .hfwfn import HFwfn
    from .correlatedderivs import CorrelatedDerivs
    if not isinstance(obj, (HFwfn, CorrelatedDerivs)):
        raise TypeError("pass a derivative driver (pycc.CCderiv/MPderiv/CIderiv) or an HFwfn, not a "
                        "bare %s -- e.g. pycc.hessian(pycc.CCderiv(wfn))." % type(obj).__name__)


def _method_label(obj) -> str:
    """The label for a property report -- ``'SCF'``, ``'MP2'``, or the model of the underlying
    wavefunction (``'CCSD'`` / ``'CCSD(T)'`` / ``'CISD'`` / ...)."""
    from .mpwfn import MPwfn
    if _is_hf(obj):
        return "SCF"
    w = _wavefunction(obj)
    if isinstance(w, MPwfn):
        return "MP2"
    return getattr(w, 'model', type(w).__name__)


def _record(obj, key: str, pc: "PropertyComponents") -> "PropertyComponents":
    """Stash a computed property on the underlying wavefunction so a checkpoint can harvest it
    later (see :func:`~pycc.checkpoint.save_checkpoint`): everything computed on a single point
    accumulates together in ``wfn._property_results`` (a name -> PropertyComponents dict).  Returns
    ``pc`` so an assembler can chain ``return _record(...).report(...)``."""
    w = _wavefunction(obj)
    cache = getattr(w, '_property_results', None)
    if cache is None:
        cache = w._property_results = {}
    cache[key] = pc
    return pc


def dipole(wfn) -> PropertyComponents:
    """Electric-dipole moment as a :class:`PropertyComponents` (``nuclear + reference +
    correlation``, shape ``(3,)`` each) for any supported wavefunction type.  The report gives the
    SCF/correlation/total vectors in a.u. and, for the total, the vector and magnitude in Debye."""
    _require_driver(wfn)
    if _is_hf(wfn):
        reference = np.asarray(wfn._dipole_electronic())
        correlation = np.zeros_like(reference)
    else:
        reference = np.asarray(wfn._reference_hf()._dipole_electronic())
        correlation = np.asarray(wfn._correlation_dipole())
    pc = PropertyComponents(_nuclear_dipole(_wavefunction(wfn).ref.molecule()), reference, correlation)
    total = np.asarray(pc.total)
    mag = float(np.linalg.norm(total))
    debye = np.array2string(total * DEBYE_PER_AU, precision=8, suppress_small=True, separator=", ")
    _record(wfn, 'dipole', pc)
    return pc.report(
        "%s dipole moment" % _method_label(wfn),
        summary=[("total (Debye)", debye),
                 ("|mu|", "%.6f a.u.   %.6f Debye" % (mag, mag * DEBYE_PER_AU))])


def dboc(wfn, variant: str = None) -> PropertyComponents:
    """Diagonal Born-Oppenheimer correction as a :class:`PropertyComponents` (scalar), in hartree,
    with the wavenumber value in the summary.

    The DBOC is the expectation value of the nuclear kinetic-energy operator over the electronic
    wavefunction, `E = sum_{A,alpha} ||d psi / d R_{A,alpha}||^2 / 2 M_A`, with **bare nuclear**
    masses.  It is a pure electronic quantity, so the nuclear block is zero; the driver methods
    return the total, and ``correlation`` is that total minus the Hartree-Fock value, which is the
    decomposition CFOUR's ``method - SCF`` oracle recipe assumes.  Frozen core is a no-op for the
    reference, so the subtraction is valid for either.

    Unlike the energy-derivative facades this is an overlap of wavefunction derivatives, the same
    family as :func:`aat` and the velocity-gauge :func:`apt`: :meth:`~pycc.cideriv.CIderiv.dboc`
    reuses the AAT's sectors with both perturbations nuclear, plus an AO contact term that has no
    AAT analogue because both perturbations move the basis functions.

    ``variant`` selects among the MP2 formulations, and applies only to
    :class:`~pycc.mpderiv.MPderiv`:

    * ``None`` (default) -- :meth:`~pycc.mpderiv.MPderiv.dboc`, the published formalism of Gauss,
      Tajti, Kallay, Stanton and Szalay, J. Chem. Phys. **125**, 144111 (2006).  For CISD, CCSD and
      Hartree-Fock this is the only route and ``variant`` must be left unset.
    * ``'mp1'`` -- :meth:`~pycc.mpderiv.MPderiv.dboc_mp1`.
    * ``'order-consistent'`` -- :meth:`~pycc.mpderiv.MPderiv.dboc_mp2_oc`, Eq. (31) of Tajti,
      Szalay and Gauss, J. Chem. Phys. **127**, 014102 (2007); this is the quantity CFOUR's
      ``CALC=MP2 DBOC=ON`` evaluates.
    """
    from .mpderiv import MPderiv
    _require_driver(wfn)
    routes = {None: 'dboc', 'mp1': 'dboc_mp1', 'order-consistent': 'dboc_mp2_oc'}
    if variant not in routes:
        raise ValueError("unknown DBOC variant %r: choose from %s"
                         % (variant, ", ".join(repr(k) for k in routes if k is not None)))
    if variant is not None and not isinstance(wfn, MPderiv):
        raise ValueError("variant=%r applies only to MPderiv (the MP2 formulations); %s has a "
                         "single DBOC route, so leave variant unset."
                         % (variant, type(wfn).__name__))
    label = {"mp1": "MP1", "order-consistent": "MP2 (order-consistent)"}.get(
        variant, _method_label(wfn))

    with timer("%s DBOC" % label):
        if _is_hf(wfn):
            reference = float(wfn.dboc())
            correlation = 0.0
        else:
            reference = float(wfn._reference_hf().dboc())
            correlation = float(getattr(wfn, routes[variant])()) - reference

    pc = PropertyComponents(np.asarray(0.0), np.asarray(reference), np.asarray(correlation))
    _record(wfn, 'dboc', pc)
    return pc.report(
        "%s diagonal Born-Oppenheimer correction" % label,
        summary=[("total (cm^-1)", "%.6f" % (float(pc.total) * CM_PER_EH)),
                 ("correlation (cm^-1)", "%.6f" % (correlation * CM_PER_EH))])


def gradient(wfn) -> PropertyComponents:
    """Analytic energy gradient as a :class:`PropertyComponents` (``nuclear + reference +
    correlation``, shape ``(natom, 3)`` each).  The nuclear block is the nuclear-repulsion
    derivative ``dV_NN/dX``."""
    _require_driver(wfn)
    with timer("%s gradient" % _method_label(wfn)):
        if _is_hf(wfn):
            reference = np.asarray(wfn._gradient_electronic())
            correlation = np.zeros_like(reference)
        else:
            reference = np.asarray(wfn._reference_hf()._gradient_electronic())
            correlation = np.asarray(wfn._correlation_gradient())
    nuclear = np.asarray(_wavefunction(wfn).derivatives.nuclear_repulsion())
    pc = PropertyComponents(nuclear, reference, correlation)
    _record(wfn, 'gradient', pc)
    return pc.report("%s gradient" % _method_label(wfn))


def _omega_to_hartree(omega, units):
    """Interpret a response frequency given in ``units`` and return it in hartree (Eh).

    ``units='Eh'`` (aliases ``'hartree'`` / ``'au'``) leaves ``omega`` unchanged; ``units='nm'``
    treats ``omega`` as a wavelength in nm and converts it (``omega_Eh = NM_PER_EH / lambda_nm``),
    which requires a positive wavelength (there is no static ``omega = 0`` wavelength)."""
    u = str(units).lower()
    if u in ('eh', 'hartree', 'au', 'a.u.'):
        return float(omega)
    if u == 'nm':
        if omega <= 0.0:
            raise ValueError(
                "a wavelength in nm must be positive; there is no static (omega=0) wavelength.  "
                "For the static value use the default units='Eh' with omega=0.")
        return NM_PER_EH / float(omega)
    raise ValueError("unknown frequency units %r; use 'Eh' (hartree/au) or 'nm'." % (units,))


def polarizability(wfn, omega: float = 0.0, relaxed: bool = None,
                   units: str = 'Eh') -> PropertyComponents:
    """Electric-dipole polarizability as a :class:`PropertyComponents`, shape ``(3, 3)`` each.  A
    pure electronic response property: the nuclear block is zero.  The report also prints the field
    frequency (in Eh and nm) and the isotropic invariant ``(1/3) Tr(alpha)`` in a.u. and Angstrom^3.

    Two routes, selected by ``omega`` and ``relaxed``:

    * **relaxed** -- the orbital-relaxed analytic second derivative (2n+1 route), the default at
      ``omega = 0``.  Available for MP2 / CISD / CCSD.  Static only: a relaxed value at ``omega != 0``
      is undefined and raises.
    * **unrelaxed** -- the CC linear-response value
      (:meth:`~pycc.ccderiv.CCderiv._correlation_dynamic_polarizability`), which
      omits the orbital (MO) response.  This is the convention for *dynamic* response properties --
      including the orbital relaxation introduces spurious poles -- so it is the default at
      ``omega != 0``.  **CCSD only** (needs a :class:`~pycc.ccderiv.CCderiv`).  Because there is no
      MO response, there is no Hartree-Fock contribution: the value is correlation-only, so the SCF
      block is zero.

    ``omega`` is the external-field frequency, in hartree by default (``0 = static``).  Set
    ``units='nm'`` to give ``omega`` as a wavelength in nm instead (converted internally; a positive
    wavelength only, since the static value has no wavelength).  ``relaxed`` overrides the route:
    the default (``None``) picks relaxed at ``omega = 0`` and unrelaxed otherwise; ``relaxed=False``
    takes the unrelaxed route at ``omega = 0`` too."""
    _require_driver(wfn)
    omega = _omega_to_hartree(omega, units)
    if relaxed is None:
        relaxed = (omega == 0.0)
    if relaxed and omega != 0.0:
        raise ValueError(
            "a relaxed polarizability at omega != 0 is not defined: dynamic response omits the "
            "orbital relaxation (which introduces spurious poles).  Use the default (relaxed=None) "
            "or relaxed=False for the unrelaxed dynamic value.")

    freq = "%.6f Eh   (static)" % omega if omega == 0.0 else \
           "%.6f Eh   (%.2f nm)" % (omega, NM_PER_EH / omega)

    with timer("%s polarizability" % _method_label(wfn)):
        if relaxed:
            if _is_hf(wfn):
                reference = np.asarray(wfn._polarizability_electronic())
                correlation = np.zeros_like(reference)
            else:
                reference = np.asarray(wfn._reference_hf()._polarizability_electronic())
                correlation = np.asarray(wfn._correlation_polarizability())
            pc = PropertyComponents(np.zeros((3, 3)), reference, correlation)
            route = "relaxed (orbital-relaxed derivative)"
        else:
            if not hasattr(wfn, '_correlation_dynamic_polarizability'):
                raise NotImplementedError(
                    "the dynamic (unrelaxed) polarizability is implemented for CCSD only; pass a "
                    "pycc.CCderiv for a CCSD wavefunction (got %s)." % type(wfn).__name__)
            # Correlation-only: no MO response, hence no HF/SCF contribution (see the docstring).
            correlation = np.asarray(wfn._correlation_dynamic_polarizability(omega))
            pc = PropertyComponents(np.zeros((3, 3)), np.zeros((3, 3)), correlation)
            route = "unrelaxed (no orbital relaxation; correlation only)"
    iso_au = float(np.trace(np.asarray(pc.total)).real) / 3.0
    _record(wfn, 'polarizability' if omega == 0.0 else 'polarizability(omega=%g)' % omega, pc)
    return pc.report(
        "%s polarizability" % _method_label(wfn),
        params=[("frequency (omega)", freq), ("response", route)],
        summary=[("isotropic (1/3 Tr)", "%.6f a.u.   %.6f Angstrom^3" % (iso_au, iso_au * ANG3_PER_AU))])


def optical_rotation(wfn, omega, units: str = 'Eh') -> PropertyComponents:
    """Optical-rotation (optical-activity) tensor ``G'(omega)`` as a :class:`PropertyComponents`,
    shape ``(3, 3)`` -- the unrelaxed CC linear response of the electric dipole to the magnetic
    dipole (:meth:`~pycc.ccderiv.CCderiv.optical_rotation`).

    **CCSD only** (needs a :class:`~pycc.ccderiv.CCderiv`), and ``omega`` must be nonzero -- there is
    no static optical rotation.  Like the dynamic polarizability it omits the orbital (MO) response,
    so it carries no Hartree-Fock contribution: the SCF block is zero and correlation = total.  The
    report prints the field frequency (Eh and nm), ``Tr(G')`` in a.u., and the specific rotation
    ``[alpha]`` in deg/(dm (g/mL)).

    ``omega`` is in hartree by default; set ``units='nm'`` to give it as a wavelength in nm instead
    (converted internally)."""
    _require_driver(wfn)
    omega = _omega_to_hartree(omega, units)
    if omega == 0.0:
        raise ValueError("optical rotation requires a nonzero field frequency; there is no static "
                         "optical rotation.")
    if not hasattr(wfn, '_correlation_optical_rotation'):
        raise NotImplementedError(
            "optical rotation is implemented for CCSD only; pass a pycc.CCderiv for a CCSD "
            "wavefunction (got %s)." % type(wfn).__name__)
    with timer("%s optical rotation" % _method_label(wfn)):
        g = np.asarray(wfn._correlation_optical_rotation(omega))
    pc = PropertyComponents(np.zeros((3, 3)), np.zeros((3, 3)), g)
    trace = float(np.trace(g).real)
    alpha = _specific_rotation(trace, omega, _wavefunction(wfn).ref.molecule())
    _record(wfn, "optical_rotation(omega=%g)" % omega, pc)
    return pc.report(
        "%s optical rotation, G'" % _method_label(wfn),
        params=[("frequency (omega)", "%.6f Eh   (%.2f nm)" % (omega, NM_PER_EH / omega)),
                ("response", "unrelaxed (no orbital relaxation; correlation only)")],
        summary=[("Tr(G')", "%.6f a.u." % trace),
                 ("specific rotation", "%.4f deg/(dm (g/mL))" % alpha)])


def hessian(wfn) -> PropertyComponents:
    """Molecular (nuclear) Hessian as a :class:`PropertyComponents` (``nuclear + reference +
    correlation``, shape ``(3*natom, 3*natom)`` each).  The nuclear block is the nuclear-
    repulsion second derivative ``d^2 V_NN/dX dY``."""
    _require_driver(wfn)
    with timer("%s Hessian" % _method_label(wfn)):
        if _is_hf(wfn):
            reference = np.asarray(wfn._hessian_electronic())
            correlation = np.zeros_like(reference)
        else:
            # The driver computes both blocks in one pass, sharing ao_tei_deriv2 between the reference
            # skeleton and the correlation assembly (computed once, not twice).
            reference, correlation = wfn._hessian_blocks()
            reference, correlation = np.asarray(reference), np.asarray(correlation)
    nuclear = np.asarray(_wavefunction(wfn).derivatives.nuclear_repulsion2())
    pc = PropertyComponents(nuclear, reference, correlation)
    _record(wfn, 'hessian', pc)
    return pc.report("%s Hessian" % _method_label(wfn))


def _mp2_variant(wfn, variant, what):
    """MP2 ``variant`` as for :func:`dboc`; returns the report label."""
    from .mpderiv import MPderiv
    routes = (None, 'mp1', 'order-consistent')
    if variant not in routes:
        raise ValueError("unknown %s variant %r: choose from %s"
                         % (what, variant, ", ".join(repr(k) for k in routes if k is not None)))
    if variant is not None and not isinstance(wfn, MPderiv):
        raise ValueError("variant=%r applies only to MPderiv (the MP2 formulations); %s has a "
                         "single %s route, so leave variant unset."
                         % (variant, type(wfn).__name__, what))
    return {"mp1": "MP1", "order-consistent": "MP2 (order-consistent)"}.get(variant, _method_label(wfn))


def apt(wfn, gauge='length', route='2n+1-field', orbital_gauge='non-canonical',
        variant: str = None) -> PropertyComponents:
    """Atomic polar tensors (nuclear dipole derivatives) as a :class:`PropertyComponents`
    (``nuclear + reference + correlation``, shape ``(natom, 3, 3)`` each), indexed
    ``[A, beta, alpha]``.  The nuclear block is ``Z_A delta_{alpha,beta}``.

    ``gauge='length'`` (default) is the length-gauge APT (correlation block from the driver's
    :meth:`~pycc.correlatedderivs.CorrelatedDerivs._correlation_dipole_derivatives`);
    ``gauge='velocity'`` is the velocity-gauge APT (correlation block from the driver's
    ``_correlation_velocity_dipole_derivatives``).

    ``route`` (length gauge only) selects the algorithm -- ``'2n+1-field'`` (default -- the
    O(N)-cheaper route, 3 field solves) or ``'2n+1-nuclear'``; both give the same tensor.

    ``orbital_gauge`` (velocity gauge only; **expert only**) selects the redundant momentum
    orbital-rotation gauge of the correlation VG APT (MP2, CISD or CCSD), ``'non-canonical'``
    (default, numerically stable) or ``'canonical'``.  The velocity APT is invariant to this choice, so it
    exists only for verification/debugging.
    Both extra knobs are ignored for an ``HFwfn`` (no correlation).
    ``variant`` (velocity gauge only): ``None``, ``'mp1'`` or ``'order-consistent'``, as for :func:`dboc`."""
    _require_driver(wfn)
    label = _mp2_variant(wfn, variant, 'APT')
    if gauge == 'length' and variant is not None:
        raise ValueError("variant=%r applies to the velocity-gauge APT only (gauge='velocity')" % variant)
    with timer("%s atomic polar tensors (%s gauge)" % (label, gauge)):
        if gauge == 'length':
            if _is_hf(wfn):
                reference = np.asarray(wfn._dipole_derivatives_electronic())
                correlation = np.zeros_like(reference)
            else:
                reference = np.asarray(wfn._reference_hf()._dipole_derivatives_electronic())
                correlation = np.asarray(wfn._correlation_dipole_derivatives(route=route))
        elif gauge == 'velocity':
            if _is_hf(wfn):
                reference = np.asarray(wfn._velocity_dipole_derivatives_electronic())
                correlation = np.zeros_like(reference)
            else:
                reference = np.asarray(wfn._reference_hf()._velocity_dipole_derivatives_electronic())
                correlation = np.asarray(wfn._correlation_velocity_dipole_derivatives(
                    gauge=orbital_gauge, **({} if variant is None else {'variant': variant})))
        else:
            raise ValueError(f"apt: gauge must be 'length' or 'velocity', got {gauge!r}")
    pc = PropertyComponents(_nuclear_apt(_wavefunction(wfn).ref.molecule()), reference, correlation)
    _record(wfn, 'apt' if gauge == 'length' else 'apt_velocity', pc)
    return pc.report("%s APT (%s gauge)" % (label, gauge))


def aat(wfn, origin=None, orbital_gauge='non-canonical', variant: str = None) -> PropertyComponents:
    """Atomic axial tensors (AATs, for VCD) as a :class:`PropertyComponents`
    (``nuclear + reference + correlation``), shape ``(natom, 3, 3)`` each.  Like the other property
    facades, ``wfn`` is a derivative driver (:class:`~pycc.mpderiv.MPderiv`,
    :class:`~pycc.cideriv.CIderiv` or :class:`~pycc.ccderiv.CCderiv`) for a correlated method, or an
    :class:`~pycc.hfwfn.HFwfn` for the SCF reference.

    The correlation block is the genuine correlation contribution (the driver's
    ``_correlation_aat``, which excludes the reference density; MP2 and CISD use a half-derivative
    overlap formulation, CCSD the antisymmetric full-derivative one of Eq. (39)), the reference block is the
    independent SCF AAT (:meth:`~pycc.hfwfn.HFwfn._aat_electronic`), and the nuclear block is
    ``(Z_A/4) eps R``.  Each block is orbital-gauge invariant, so the decomposition is well defined
    independent of the magnetic oo/vv gauge.

    ``origin`` is the coordinate origin for the nuclear term; ``None`` (default) uses the current
    coordinate origin ``(0, 0, 0)`` in the molecule's input frame (honoring ``no_com`` /
    ``no_reorient``).  The electronic AAT's common gauge origin is psi4's (the input-frame
    origin), which matches the default; a non-default ``origin`` shifts only the nuclear term (the
    matching electronic-gauge shift is a planned follow-up).

    ``orbital_gauge`` (**expert only**) selects the redundant magnetic orbital-rotation gauge of
    the correlation AAT (MP2, CISD or CCSD), ``'non-canonical'`` (default, numerically stable) or
    ``'canonical'``.  The AAT is invariant to this choice, so it exists only for
    verification/debugging; it is ignored for an ``HFwfn`` (no correlation).
    ``variant``: ``None``, ``'mp1'`` or ``'order-consistent'``, as for :func:`dboc`."""
    _require_driver(wfn)
    label = _mp2_variant(wfn, variant, 'AAT')
    mol = _wavefunction(wfn).ref.molecule()
    nuclear = _nuclear_aat(mol, origin)
    with timer("%s atomic axial tensors" % label):
        if _is_hf(wfn):
            reference = np.asarray(wfn._aat_electronic())
            correlation = np.zeros_like(reference)
        else:
            reference = np.asarray(wfn._reference_hf()._aat_electronic())
            correlation = np.asarray(wfn._correlation_aat(
                gauge=orbital_gauge, **({} if variant is None else {'variant': variant})))
    o = (0.0, 0.0, 0.0) if origin is None else tuple(float(x) for x in origin)
    pc = PropertyComponents(nuclear=nuclear, reference=reference, correlation=correlation, origin=o)
    _record(wfn, 'aat', pc)
    return pc.report("%s AAT" % label)


def _specific_rotation(trace_G, omega, mol):
    r"""Specific rotation ``[alpha]`` in deg/(dm (g/mL)) from the trace of the optical-activity
    tensor ``G'`` (a.u.), the field frequency ``omega`` (Eh), and the molecule (for its molar mass),
    via the Rosenfeld expression (Barron, *Molecular Light Scattering and Optical Activity*, 2nd ed.,
    p. 143; see the specific-rotation-units derivation)::

        [alpha] = -(3.60e4 / 6 pi) (omega/tau) mu0 N_A (e^2 a0^3 / hbar) Tr(G') / M

    ``omega/tau`` is ``omega`` in rad/s (``tau`` = atomic unit of time = hbar/Eh, so Eh/hbar = 1/tau,
    equivalently ``2 pi c / lambda``); ``M`` is the molar mass in kg/mol; ``Tr(G')`` is the full
    trace (the 1/3 of the isotropic average is folded into the 3.60e4).  Constants from qcelemental."""
    tau = qcel.constants.get('atomic unit of time')
    mu0 = qcel.constants.get('mag. constant')
    n_a = qcel.constants.get('Avogadro constant')
    e = qcel.constants.get('elementary charge')
    a0 = qcel.constants.get('Bohr radius')
    hbar = qcel.constants.get('Planck constant over 2 pi')
    m_kg = sum(mol.mass(atom) for atom in range(mol.natom())) * 1e-3
    return -(3.60e4) / (6.0 * np.pi) * (omega / tau) * mu0 * n_a * (e ** 2 * a0 ** 3 / hbar) / m_kg * trace_G
