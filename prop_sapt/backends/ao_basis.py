"""The `mol` and `basisset` arguments of propSAPT's analysis functions
(`prop_sapt.evaluate`, `prop_sapt.partition`, `prop_sapt.cubes`, `prop_sapt.forces`): an
AO basis of any code, or a Psi4 molecule or basis set. Psi4 is imported only for the
latter, so the analysis modules load without it.
"""

import sys
from typing import TYPE_CHECKING, Union

import numpy as np

from .base import AOBasis

if TYPE_CHECKING:
    import psi4

#: The basis set an analysis function takes, see `as_ao_basis`.
BasisLike = Union[AOBasis, "psi4.core.BasisSet"]
#: The atoms an analysis function takes, see `atoms_of`.
AtomsLike = Union[AOBasis, "psi4.core.Molecule"]


def as_ao_basis(basisset: BasisLike) -> AOBasis:
    """
    The AO basis of an analysis function's `basisset` argument: an `AOBasis` as it is, a
    Psi4 basis set as a `Psi4Basis`.

    Raises:
        TypeError: If `basisset` is neither.
    """

    if isinstance(basisset, AOBasis):
        return basisset

    if _is_psi4(basisset, "BasisSet"):
        from .psi4_basis import Psi4Basis

        return Psi4Basis(basisset)

    raise TypeError(
        "`basisset` should be of type `psi4.core.BasisSet` or "
        f"`prop_sapt.backends.AOBasis` was `{type(basisset)}`!"
    )


def atoms_of(mol: AtomsLike) -> tuple[np.ndarray, np.ndarray]:
    """
    The atoms of an analysis function's `mol` argument: a Psi4 molecule, whose geometry
    is updated first (`Molecule.update_geometry`), or an AO basis.

    Raises:
        TypeError: If `mol` is neither.

    Returns:
        tuple[np.ndarray, np.ndarray]: Coordinates in bohr, (natom, 3), and charges,
            (natom,), 0 for ghost atoms.
    """

    if isinstance(mol, AOBasis):
        return mol.coordinates, mol.charges

    if _is_psi4(mol, "Molecule"):
        from .psi4_basis import molecule_arrays

        mol.update_geometry()
        return molecule_arrays(mol)

    raise TypeError(
        "`mol` should be of type `psi4.core.Molecule` or "
        f"`prop_sapt.backends.AOBasis` was `{type(mol)}`!"
    )


def atoms_and_basis(
    mol: AtomsLike, basisset: BasisLike | None
) -> tuple[np.ndarray, np.ndarray, AOBasis]:
    """
    The atoms and the AO basis of an analysis function's `mol` and `basisset` arguments.

    Args:
        mol (AOBasis | psi4.core.Molecule): The atoms, see `atoms_of`.
        basisset (AOBasis | psi4.core.BasisSet | None): The basis set. None is `mol`
            itself if that is an AO basis, and otherwise the basis set of the current
            `BASIS` option, built for the molecule.

    Raises:
        TypeError: If `mol` or `basisset` is of another type.

    Returns:
        tuple[np.ndarray, np.ndarray, AOBasis]: Coordinates in bohr, (natom, 3), and
            charges, (natom,), of the atoms, and the AO basis.
    """

    coordinates, charges = atoms_of(mol)
    if basisset is None:
        if isinstance(mol, AOBasis):
            return coordinates, charges, mol
        from .psi4_basis import option_basis

        return coordinates, charges, option_basis(mol)

    return coordinates, charges, as_ao_basis(basisset)


def _is_psi4(argument: object, name: str) -> bool:
    """Whether `argument` is of the class `name` of `psi4.core`. Nothing is where Psi4
    has not been imported."""

    psi4 = sys.modules.get("psi4")

    return psi4 is not None and isinstance(argument, getattr(psi4.core, name))
