"""The backend contract: what a quantum-chemistry code supplies to propSAPT.

A backend is a finished reference calculation of a dimer: the SCFs of both monomers in
the dimer-centred basis set (DCBS) and the integrals of the dimer, as NumPy arrays, with
the operations propSAPT calls while it calculates. `helper_SAPT` reads only these, so
the SAPT contractions work with any code that supplies them.

The analysis of AO matrices (`prop_sapt.evaluate`, `prop_sapt.partition`,
`prop_sapt.cubes`, `prop_sapt.forces`) needs no calculation, only a basis set on its
atoms: an `AOBasis`, which a backend gives as its `basis`.

What a backend saves is its own: density bundles record its `name`, its `metadata`,
its `basis_fingerprint` and its `wavefunction_data`, each in the backend's own form, and
are read with the same backend. Features only one backend supports check for it with
`require_backend`.

Conventions every backend follows, where the arrays enter or leave propSAPT:

- AO arrays are in the dimer basis set, monomer ghosts and extra fragments included,
  in the backend's own AO order; the contractions work in the MO basis, so the order
  cancels inside propSAPT and only matters for AO matrices passed in or handed out.
- Orbitals are the columns of the MO coefficients `C`, occupied first.
- `V` of a monomer is the attraction of an electron by that monomer's nuclei, -Z/r
  summed over its atoms.
- `Qpq` is a factor of the density-fitted two-electron integrals in the fitting basis
  of the SAPT terms (Psi4's `DF_BASIS_SAPT`): ``sum_Q Q_pq Q_rs = (pq|rs)``. Any
  factor works, e.g. ``J^(-1/2) (P|pq)`` or a Cholesky one.
"""

import logging
from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from ..fragments import DimerFragments

#: Monomer labels of a dimer.
MONOMERS = ("A", "B")


def check_reference(reference: str) -> str:
    """
    Check that propSAPT supports a reference.

    Args:
        reference (str): "RHF" or "RKS"; "ROHF", "UHF" and "UKS" are not implemented yet.

    Raises:
        ValueError: If the reference is unknown or not implemented yet.

    Returns:
        str: The reference.
    """

    if reference not in ["RHF", "ROHF", "UHF", "RKS", "UKS"]:
        raise ValueError(f"Unsupported reference type '{reference}'.")

    if reference in ["ROHF", "UHF", "UKS"]:
        # NOTE: Future upgrades
        raise ValueError(f"Reference '{reference}' not implemented yet.")

    return reference


@dataclass(frozen=True, eq=False)
class MonomerReference:
    """
    The SCF of one monomer in the dimer-centred basis set.
    """

    #: MO coefficients, (nbf, nmo): doubly occupied, singly occupied, virtual orbitals.
    C: np.ndarray
    #: Orbital energies, (nmo,).
    eps: np.ndarray
    #: Number of doubly occupied orbitals.
    ndocc: int
    #: Attraction of an electron by the monomer's nuclei in the AO basis, (nbf, nbf).
    V: np.ndarray
    #: SCF energy.
    energy: float
    #: Repulsion of the monomer's nuclei.
    nuclear_repulsion: float
    #: Number of singly occupied orbitals, 0 for closed-shell references.
    nsocc: int = 0

    def __post_init__(self):
        nbf, nmo = _shape(self.C, 2, "C")
        if _shape(self.eps, 1, "eps") != (nmo,):
            raise ValueError(
                f"Orbital energies should have shape ({nmo},), not {self.eps.shape}!"
            )
        if _shape(self.V, 2, "V") != (nbf, nbf):
            raise ValueError(
                f"V should have shape ({nbf}, {nbf}) to match the AOs of C, "
                f"not {self.V.shape}!"
            )
        if not 0 <= self.ndocc + self.nsocc <= nmo or min(self.ndocc, self.nsocc) < 0:
            raise ValueError(
                f"{self.ndocc} doubly and {self.nsocc} singly occupied orbitals do not "
                f"fit in {nmo} orbitals!"
            )

    @property
    def nbf(self) -> int:
        """Number of basis functions."""
        return self.C.shape[0]

    @property
    def nmo(self) -> int:
        """Number of molecular orbitals."""
        return self.C.shape[1]


class AOBasis(ABC):
    """
    The AOs of a quantum-chemistry code on their atoms, with the values and integrals
    propSAPT needs to analyse AO matrices.

    The AOs are in the code's own order, the one of the matrices its backend hands out
    (`Backend.S`, the MO coefficients, the density matrices of `calc_densities`).
    Matrices of one code with the basis of another give wrong numbers without an error
    whenever the sizes match.
    """

    @property
    @abstractmethod
    def nbf(self) -> int:
        """Number of basis functions."""

    @property
    @abstractmethod
    def coordinates(self) -> np.ndarray:
        """Coordinates of the atoms in bohr, (natom, 3), ghost atoms included. Those of
        a backend's `basis` are its `fragments.coordinates`, in their order."""

    @property
    @abstractmethod
    def charges(self) -> np.ndarray:
        """Nuclear charges of the atoms, (natom,), 0 for ghost atoms."""

    @abstractmethod
    def values(self, points: np.ndarray) -> np.ndarray:
        """
        Values of the AOs at points, all computed at once: propSAPT passes large sets of
        points in blocks. No distant AO is screened out.

        Args:
            points (np.ndarray): Points in bohr, (n, 3).

        Returns:
            np.ndarray: The values, (n, nbf).
        """

    def value_blocks(
        self, points: np.ndarray, block_size: int
    ) -> Iterator[tuple[slice, np.ndarray]]:
        """
        `values` at consecutive blocks of `points`, at most `block_size` points at a
        time, as propSAPT computes them. By default, one `values` call per block; a code
        may keep what it needs between the blocks of one loop, but not after it.

        Args:
            points (np.ndarray): Points in bohr, (n, 3).
            block_size (int): Largest number of points in a block, >= 1.

        Yields:
            tuple[slice, np.ndarray]: Slice of `points` in the block, and the values
                there, (n_block, nbf).
        """

        for start in range(0, len(points), block_size):
            block = points[start : start + block_size]

            yield slice(start, start + len(block)), self.values(block)

    @abstractmethod
    def overlap(self) -> np.ndarray:
        """
        Overlap matrix of the AOs.

        Returns:
            np.ndarray: The matrix, (nbf, nbf).
        """

    @abstractmethod
    def potential(self, dms: np.ndarray, points: np.ndarray) -> np.ndarray:
        """
        Electrostatic potential of the electrons of AO density matrices at points, from
        analytic integrals: ``-sum_mn D_mn <m| 1/|r - R| |n>``, negative for a positive
        density. The nuclei are not included, nor any spin factor.

        Args:
            dms (np.ndarray): AO density matrices, (M, nbf, nbf).
            points (np.ndarray): Points R in bohr, (n, 3).

        Returns:
            np.ndarray: The potential, (M, n).
        """

    @abstractmethod
    def field_integrals(self, origin: np.ndarray) -> list[np.ndarray]:
        """
        Integrals of the electric field operator, ``<m| (r - R)/|r - R|^3 |n>``.

        Args:
            origin (np.ndarray): The point R in bohr, (3,).

        Returns:
            list[np.ndarray]: The x, y and z components, (nbf, nbf) each.
        """

    def molecular_grid(
        self,
        radial_points: int,
        spherical_points: int,
        nuclear_scheme: str,
        bs_radius_alpha: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        The code's molecular quadrature grid around the atoms, ghost atoms included: an
        unpruned Treutler radial grid times a Lebedev spherical grid at every atom, with
        space divided between the atoms. The arguments are those of
        `prop_sapt.partition.molecular_grid`, checked and with their defaults filled in.

        Returns:
            tuple[np.ndarray, np.ndarray, np.ndarray]: Points in bohr, (n, 3), weights,
                (n,), and the index of the atom each point belongs to, (n,).

        Raises:
            NotImplementedError: If the code has no such grid, as by default.
        """

        raise NotImplementedError(
            f"{type(self).__name__} has no molecular quadrature grid; "
            "give the points and weights of another grid."
        )


class Backend(ABC):
    """
    A reference calculation of a dimer by a quantum-chemistry code, with the operations
    propSAPT needs from that code. Subclasses run the calculation and pass its results
    to this constructor, which checks them.

    Args:
        reference (str): "RHF" or "RKS", see `check_reference`.
        monomers (Mapping[str, MonomerReference]): SCFs of monomers "A" and "B".
        S (np.ndarray): AO overlap matrix, (nbf, nbf).
        Qpq (np.ndarray): Density-fitting factor of the two-electron integrals,
            (naux, nbf, nbf), see the module conventions.
        nuclear_repulsion (float): Repulsion of all nuclei of the dimer.
        fragments (DimerFragments): Atoms and fragments of the dimer, in the frame of
            the calculation.
        functional (str | None, optional): Functional of an RKS reference, ignored for
            other references. Defaults to None.
        grac_A (float | None, optional): GRAC shift of monomer A. Defaults to None.
        grac_B (float | None, optional): GRAC shift of monomer B. Defaults to None.

    Raises:
        ValueError: If the reference is not supported, or the arrays are inconsistent.
    """

    #: The backend's name, e.g. "psi4", recorded in what it saves: results are read with
    #: the backend that made them. None for a backend that cannot save. It also names
    #: the AO order of the AO matrices the backend hands out (a bundle's ``ao_order``),
    #: so a setting that changes that order has to change `basis_fingerprint` too.
    name: str | None = None

    def __init__(
        self,
        *,
        reference: str,
        monomers: Mapping[str, MonomerReference],
        S: np.ndarray,
        Qpq: np.ndarray,
        nuclear_repulsion: float,
        fragments: "DimerFragments",
        functional: str | None = None,
        grac_A: float | None = None,
        grac_B: float | None = None,
    ):

        self.reference = check_reference(reference)
        self.functional = functional if reference == "RKS" else None
        self.grac_A = grac_A
        self.grac_B = grac_B

        if set(monomers) != set(MONOMERS):
            raise ValueError(
                f"The monomers should be {list(MONOMERS)}, not {sorted(monomers)}!"
            )
        for label in MONOMERS:
            if not isinstance(monomers[label], MonomerReference):
                raise ValueError(
                    f"Monomer {label} should be a MonomerReference, "
                    f"not {type(monomers[label]).__name__}!"
                )

        nbf = _shape(S, 2, "S")[0]
        if S.shape != (nbf, nbf):
            raise ValueError(f"S should be square, but has shape {S.shape}!")
        if _shape(Qpq, 3, "Qpq")[1:] != (nbf, nbf):
            raise ValueError(
                f"Qpq should have shape (naux, {nbf}, {nbf}) to match S, not {Qpq.shape}!"
            )
        for label in MONOMERS:
            if monomers[label].nbf != nbf:
                raise ValueError(
                    f"Monomer {label} has {monomers[label].nbf} basis functions, but "
                    f"the dimer has {nbf}: the monomers should use the dimer basis set!"
                )
        nmo_A, nmo_B = monomers["A"].nmo, monomers["B"].nmo
        if nmo_A != nmo_B:
            raise ValueError(
                f"Monomer A has {nmo_A} orbitals and monomer B {nmo_B}, but they should "
                "have the same number: both use the dimer basis set!"
            )

        self.monomers = dict(monomers)
        self.S = S
        self.Qpq = Qpq
        self.nuclear_repulsion = nuclear_repulsion
        self.fragments = fragments

    @property
    def nbf(self) -> int:
        """Number of basis functions of the dimer basis set."""
        return self.S.shape[0]

    @property
    def basis(self) -> AOBasis:
        """The dimer basis set on the dimer's atoms, in the order of `fragments` and the
        AO order of `S`, to analyse AO matrices with. Not needed for energies, properties and density matrices;
        raises `NotImplementedError` if the backend has none, as by default."""

        raise NotImplementedError(
            f"{type(self).__name__} has no `basis`, which the analysis of AO matrices "
            "(cubes, values at points, fragment operators) needs."
        )

    def metadata(self) -> dict:
        """
        The code's version and the settings of the calculation, recorded in density
        bundles with the backend's `name`, in the backend's own form.

        Returns:
            dict: Entries JSON stores as they are (no NumPy scalars), at least
                "version". By default the version alone, None.
        """

        return {"version": None}

    def basis_fingerprint(self) -> dict:
        """
        The dimer basis set as recorded in density bundles, to check a bundle against a
        dimer of the same backend.

        Returns:
            dict: Entries JSON stores as they are (no NumPy scalars), at least
                "nbf", the number of basis functions (an int), and "sha256", a digest of
                the basis set (a str); a bundle matches a dimer if both are equal. Other
                entries describe the basis set.

        Raises:
            NotImplementedError: If the backend has none, as by default; it cannot save
                bundles then.
        """

        raise NotImplementedError(
            f"{type(self).__name__} has no `basis_fingerprint`, which density bundles "
            "record."
        )

    def wavefunction_data(self, monomer: str) -> dict | None:
        """
        A monomer's SCF wavefunction as stored in density bundles, in the backend's own
        form, which the same backend reads back.

        Args:
            monomer (str): "A" or "B".

        Returns:
            dict | None: A tree of dicts, lists and tuples of arrays, numbers, strings
                and None (see `prop_sapt.artifacts`), or None, the default, to store no
                wavefunction.
        """

        return None

    @abstractmethod
    def compute_jk(
        self, lefts: Sequence[np.ndarray], rights: Sequence[np.ndarray]
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """
        J and K matrices of the generalized densities ``D = C_left C_right^T``, in the
        AO basis: ``J_mn = (mn|ls) D_ls`` and ``K_mn = (ml|ns) D_ls``. propSAPT passes
        only pairs with at least one column on each side.

        Args:
            lefts (Sequence[np.ndarray]): C_left matrices, (nbf, k) each.
            rights (Sequence[np.ndarray]): C_right matrices, one per C_left and with as
                many columns, (nbf, k) each.

        Returns:
            tuple[list[np.ndarray], list[np.ndarray]]: The J and the K matrices, in the
                order of the pairs.
        """

    @abstractmethod
    def orbital_hessian_product(
        self, monomer: str, vectors: Sequence[np.ndarray], cpscf_jk: object = None
    ) -> list[np.ndarray]:
        """
        Products of the orbital Hessian of a monomer with (ov) vectors, the left-hand
        side of its CPSCF equations.

        The Hessian is the symmetric positive definite one of a real singlet
        perturbation, for RHF ::

            H_{ar,a'r'} = (eps_r - eps_a) delta_{aa'} delta_{rr'}
                          + 4 (ar|a'r') - (ar'|a'r) - (aa'|rr')

        and for RKS with the exchange-correlation kernel too.

        Args:
            monomer (str): "A" or "B".
            vectors (Sequence[np.ndarray]): (ov) vectors, (ndocc, nvirt) each.
            cpscf_jk (object, optional): J/K object of `build_cpscf_jk` to build the
                products with; None, the default, uses the J/K of the monomer SCF.

        Returns:
            list[np.ndarray]: The (ov) products, in the order of `vectors`.
        """

    @abstractmethod
    def dipole_integrals(self) -> list[np.ndarray]:
        """
        Integrals of the electronic dipole operator, -r, in the AO basis, about the
        origin of the dimer's frame, with the electron charge included, as in Psi4's
        `ao_dipole`.

        Returns:
            list[np.ndarray]: The x, y and z components, (nbf, nbf) each.
        """

    @abstractmethod
    def nuclear_dipole(self) -> np.ndarray:
        """
        Dipole moment of the dimer's nuclei, sum_A Z_A R_A, about the origin of the
        dimer's frame. Ghost atoms carry no charge.

        Returns:
            np.ndarray: The x, y and z components, (3,).
        """

    def build_cpscf_jk(self, cpscf_type: str, df_basis: str | None = None) -> object:
        """
        J/K object for CPSCF solves of type `cpscf_type` (see the `cpscf_type` option),
        to pass to `orbital_hessian_product`.

        Args:
            cpscf_type (str): "DIRECT" or "DF".
            df_basis (str | None, optional): Fitting basis of "DF"; None, the default,
                is the backend's default fitting basis.

        Returns:
            object: The J/K object, or None if the monomer SCF's J/K is of this type
                already.

        Raises:
            NotImplementedError: If the backend has no CPSCF J/K types, as by default.
        """

        raise NotImplementedError(
            f"{type(self).__name__} has no CPSCF J/K types; "
            "leave the `cpscf_type` option at None."
        )

    def clean_scratch(self) -> None:
        """Remove the files the backend keeps on disk between calculations, at the end
        of a job such as `calc_sapt_energy`. Does nothing by default."""

    def timer(self) -> AbstractContextManager[None]:
        """A context timed by the backend's own timers, if it has any; propSAPT logs its
        own timings either way. By default, a context that does nothing."""

        return nullcontext()

    @classmethod
    def log_handler(cls) -> logging.Handler | None:
        """A handler for the records of the `prop_sapt` logger, e.g. into the code's
        own output, installed in place of another backend's when a dimer of the backend
        is built, see `prop_sapt.log`; its class attribute ``_prop_sapt_output`` names
        its kind, e.g. "psi4". It is asked for with every dimer and kept only if none of
        its kind is installed, so making it must not open files for writing. None, the
        default, leaves the records to Python's logging."""

        return None


def require_backend(actual: str | None, required: str, feature: str) -> None:
    """
    Check that something made by backend `actual` (a dimer's, a bundle's) can be used by
    a feature that only backend `required` supports.

    Args:
        actual (str | None): Name of the backend, see `Backend.name`.
        required (str): Name of the backend the feature needs, e.g. "psi4".
        feature (str): What needs it, e.g. "TREXIO export".

    Raises:
        NotImplementedError: If the backends differ.
    """

    if actual != required:
        raise NotImplementedError(
            f"{feature} needs the {required} backend, but this one is {actual}."
        )


def _shape(array: np.ndarray, ndim: int, name: str) -> tuple[int, ...]:
    """Shape of `array`, checked to have `ndim` dimensions."""

    if not isinstance(array, np.ndarray):
        raise ValueError(
            f"{name} should be a {ndim}-dimensional array, "
            f"not a {type(array).__name__}!"
        )
    if array.ndim != ndim:
        raise ValueError(
            f"{name} should be a {ndim}-dimensional array, but has shape {array.shape}!"
        )

    return array.shape
