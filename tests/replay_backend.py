"""The replay backend: a test double of the backend contract, not a backend option.

A backend is a quantum-chemistry code behind the contract (`prop_sapt.backends.base`):
it runs the monomer SCFs, makes the integrals and applies the orbital Hessian to
vectors. The replay backend does none of that. It replays the arrays of a recorded RHF
calculation, Psi4's here, and redoes only the operations, in NumPy from the recorded
`Qpq`: the J/K builds and the orbital-Hessian products. A dimer on it
(`Dimer.from_backend`) runs propSAPT on the contract alone, so code that still reaches
into Psi4 fails, through the Psi4 attributes of the dimer or `no_psi4_calls`. It has no
basis functions of its own: the analysis of AO matrices needs a `basis` given to it, such
as the s-Gaussian one of `tests/s_gaussian_basis.py`.

Its J/K and Hessian products are those of the fitted integrals that `Qpq` factors. They
match Psi4's when Psi4 fits its own J/K in the same basis (`scf_type df` with
`df_basis_scf` the `DF_BASIS_SAPT` basis), as for the `matched_psi4_dimer` fixture.
"""

import copy
import dataclasses
import logging
from contextlib import contextmanager

import numpy as np
import psi4
import pytest

from prop_sapt.backends import AOBasis, Backend

from .matched_integrals import df_jk

#: Functions of Psi4's driver that `no_psi4_calls` replaces, beside all of `psi4.core`.
PSI4_DRIVER_FUNCTIONS = (
    "basis_helper",
    "energy",
    "fchk",
    "geometry",
    "set_memory",
    "set_options",
)


class ReplayBackend(Backend):
    """
    A recorded RHF calculation of a dimer, with the operations of the contract redone
    in NumPy: J/K from `Qpq`, and the orbital-Hessian product from that J/K. A test
    double, see the module docstring; `record` makes one of another backend.

    Args:
        monomers (Mapping[str, MonomerReference]): SCFs of monomers "A" and "B".
        S (np.ndarray): AO overlap matrix.
        Qpq (np.ndarray): Density-fitting factor of the two-electron integrals.
        nuclear_repulsion (float): Repulsion of all nuclei of the dimer.
        fragments (DimerFragments): Atoms and fragments of the dimer.
        dipole_integrals (Sequence[np.ndarray]): AO integrals of the electronic dipole
            operator, x, y and z.
        nuclear_dipole (np.ndarray): Dipole moment of the nuclei.
        basis (AOBasis | None, optional): The dimer basis set, in the AO order of the
            recorded arrays. Defaults to none.
        basis_fingerprint (dict | None, optional): The recorded backend's fingerprint of
            the dimer basis set, which density bundles record. Defaults to none: no
            bundles then.

    Its bundles are the replay backend's ("replay"), with no wavefunctions.
    """

    name = "replay"

    def __init__(
        self,
        *,
        monomers,
        S,
        Qpq,
        nuclear_repulsion,
        fragments,
        dipole_integrals,
        nuclear_dipole,
        basis=None,
        basis_fingerprint=None,
    ):

        super().__init__(
            reference="RHF",
            monomers=monomers,
            S=S,
            Qpq=Qpq,
            nuclear_repulsion=nuclear_repulsion,
            fragments=fragments,
        )
        self._dipole_integrals = [np.array(component) for component in dipole_integrals]
        self._nuclear_dipole = np.array(nuclear_dipole)
        self._basis = basis
        self._basis_fingerprint = basis_fingerprint

    @classmethod
    def record(cls, backend: Backend, basis: AOBasis | None = None) -> "ReplayBackend":
        """
        The replay of `backend`'s calculation, with copies of all its arrays and of its
        basis fingerprint, if any, and with `basis` as its basis.

        Raises:
            ValueError: If the calculation is not RHF: the Hessian of RKS needs the
                exchange-correlation kernel, which the replay cannot redo.
        """

        if backend.reference != "RHF":
            raise ValueError(
                f"The replay backend replays RHF calculations, not {backend.reference}: "
                "the orbital Hessian of RKS needs the exchange-correlation kernel."
            )

        monomers = {
            label: dataclasses.replace(
                monomer,
                C=np.array(monomer.C),
                eps=np.array(monomer.eps),
                V=np.array(monomer.V),
            )
            for label, monomer in backend.monomers.items()
        }

        return cls(
            monomers=monomers,
            S=np.array(backend.S),
            Qpq=np.array(backend.Qpq),
            nuclear_repulsion=backend.nuclear_repulsion,
            fragments=backend.fragments,
            dipole_integrals=backend.dipole_integrals(),
            nuclear_dipole=backend.nuclear_dipole(),
            basis=basis,
            basis_fingerprint=_fingerprint_of(backend),
        )

    @property
    def basis(self):
        return super().basis if self._basis is None else self._basis

    def basis_fingerprint(self):
        if self._basis_fingerprint is None:
            return super().basis_fingerprint()
        return copy.deepcopy(self._basis_fingerprint)

    def compute_jk(self, lefts, rights):
        """J and K of each pair on the fitted integrals of `Qpq`."""

        pairs = [df_jk(self.Qpq, Cl, Cr) for Cl, Cr in zip(lefts, rights, strict=True)]

        return [J for J, _ in pairs], [K for _, K in pairs]

    def orbital_hessian_product(self, monomer, vectors, cpscf_jk=None):
        """RHF orbital-Hessian products, see `Backend.orbital_hessian_product`. With
        ``D = C_occ x C_vir^T`` of a vector x, ::

            H x = (eps_r - eps_a) x_ar + C_occ^T (4 J[D] - K[D] - K[D]^T) C_vir

        with the J/K of all vectors built together."""

        if cpscf_jk is not None:
            raise ValueError("The replay backend has no CPSCF J/K objects.")

        reference = self.monomers[monomer]
        Co = reference.C[:, : reference.ndocc]
        Cv = reference.C[:, reference.ndocc :]
        gaps = reference.eps[reference.ndocc :] - reference.eps[: reference.ndocc, None]

        J_list, K_list = self.compute_jk([Co @ x for x in vectors], [Cv] * len(vectors))

        return [
            gaps * x + Co.T @ (4 * J - K - K.T) @ Cv
            for x, J, K in zip(vectors, J_list, K_list)
        ]

    def dipole_integrals(self):
        return [component.copy() for component in self._dipole_integrals]

    def nuclear_dipole(self):
        return self._nuclear_dipole.copy()


def _fingerprint_of(backend: Backend) -> dict | None:
    """The basis fingerprint of `backend`, None if it has none."""

    try:
        return copy.deepcopy(backend.basis_fingerprint())
    except NotImplementedError:
        return None


@contextmanager
def no_psi4_calls():
    """
    Make every call into Psi4 inside the block fail with an AssertionError naming it:
    all public functions and classes of `psi4.core` and the `PSI4_DRIVER_FUNCTIONS`.

    `psi4.core.print_out` included: the Psi4 backend's log handler, installed once a
    Psi4 dimer has been built in the session, is taken off the `prop_sapt` logger for
    the block. The calculations on a dimer of another backend take it off themselves,
    but the dimer's own methods, such as `get_cpscf_ra`, log where the last one left the
    records.
    """

    def tripwire(name):
        def call(*args, **kwargs):
            raise AssertionError(f"propSAPT called {name}")

        return call

    with pytest.MonkeyPatch.context() as patch:
        logger = logging.getLogger("prop_sapt")
        patch.setattr(
            logger,
            "handlers",
            [
                h
                for h in logger.handlers
                if getattr(h, "_prop_sapt_output", None) != "psi4"
            ],
        )
        for name in dir(psi4.core):
            if name.startswith("_"):
                continue
            if callable(getattr(psi4.core, name)):
                patch.setattr(psi4.core, name, tripwire(f"psi4.core.{name}"))
        for name in PSI4_DRIVER_FUNCTIONS:
            patch.setattr(psi4, name, tripwire(f"psi4.{name}"))

        yield
