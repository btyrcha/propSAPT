"""Psi4 basis sets as the AO basis of propSAPT's analysis functions.

The functions of `prop_sapt.evaluate`, `prop_sapt.partition`, `prop_sapt.cubes` and
`prop_sapt.forces` work from a `prop_sapt.backends.AOBasis`. They take a Psi4 basis set
as well: `as_ao_basis` makes a `Psi4Basis` of it.
"""

import numpy as np
import psi4
from psi4.driver.p4util import OptionsState

from .base import AOBasis

#: The basis set an analysis function takes, see `as_ao_basis`.
BasisLike = AOBasis | psi4.core.BasisSet
#: The atoms an analysis function takes, see `atoms_of`.
AtomsLike = AOBasis | psi4.core.Molecule


class Psi4Basis(AOBasis):
    """
    A Psi4 basis set on the atoms of its molecule.

    Attributes:
        basisset (psi4.core.BasisSet): The basis set.

    Args:
        basisset (psi4.core.BasisSet): The basis set.

    Raises:
        TypeError: If `basisset` is not a Psi4 basis set.
    """

    def __init__(self, basisset: psi4.core.BasisSet):

        if not isinstance(basisset, psi4.core.BasisSet):
            raise TypeError(
                "`basisset` should be of type `psi4.core.BasisSet` "
                f"was `{type(basisset)}`!"
            )

        self.basisset = basisset
        self._coordinates, self._charges = molecule_arrays(basisset.molecule())

        # made when first needed, and kept
        self._mints = None
        self._extents = None
        self._functions = None
        self._max_points = 0  # points `_functions` has room for

    @property
    def nbf(self) -> int:
        """Number of basis functions."""

        return self.basisset.nbf()

    @property
    def coordinates(self) -> np.ndarray:
        """Coordinates of the molecule's atoms in bohr, read-only."""

        return self._coordinates

    @property
    def charges(self) -> np.ndarray:
        """Nuclear charges of the molecule's atoms, 0 for ghost atoms, read-only."""

        return self._charges

    @property
    def mints(self) -> psi4.core.MintsHelper:
        """`psi4.core.MintsHelper` of the basis set."""

        if self._mints is None:
            self._mints = psi4.core.MintsHelper(self.basisset)

        return self._mints

    def values(self, points: np.ndarray) -> np.ndarray:
        """Values of the basis functions at `points`, see `AOBasis.values`. The Psi4
        objects that compute them are kept for the next call, with room for as many
        points as the largest call had."""

        n_points = len(points)
        nbf = self.nbf
        if n_points == 0:
            return np.zeros((0, nbf))

        if self._extents is None:
            # delta = 0 switches the screening off, any positive cutoff zeroes distant
            # functions
            self._extents = psi4.core.BasisExtents(self.basisset, 0.0)
        if n_points > self._max_points:
            self._functions = psi4.core.BasisFunctions(self.basisset, n_points, nbf)
            self._max_points = n_points

        block = psi4.core.BlockOPoints(
            psi4.core.Vector.from_array(np.ascontiguousarray(points[:, 0])),
            psi4.core.Vector.from_array(np.ascontiguousarray(points[:, 1])),
            psi4.core.Vector.from_array(np.ascontiguousarray(points[:, 2])),
            psi4.core.Vector.from_array(
                np.zeros(n_points)
            ),  # quadrature weights, unused
            self._extents,
        )
        self._functions.compute_functions(block)

        # values come for the block's local functions, scatter them into Psi4 AO order
        local_to_global = np.asarray(block.functions_local_to_global(), dtype=int)
        phi = np.zeros((n_points, nbf))
        phi[:, local_to_global] = np.asarray(self._functions.basis_values()["PHI"])[
            :n_points, : local_to_global.size
        ]

        return phi

    def overlap(self) -> np.ndarray:
        """Overlap matrix (`MintsHelper.ao_overlap`)."""

        return np.asarray(self.mints.ao_overlap())

    def potential(self, dms: np.ndarray, points: np.ndarray) -> np.ndarray:
        """Electrostatic potential of the electrons of `dms` at `points`
        (`MintsHelper.electrostatic_potential_value`), see `AOBasis.potential`."""

        potential = np.zeros((len(dms), len(points)))
        if len(points) == 0:
            return potential

        psi4_points = psi4.core.Matrix.from_array(np.ascontiguousarray(points))
        # unit probe charge at every point, Psi4 returns the electronic potential only
        probe_charges = psi4.core.Vector.from_array(np.ones(len(points)))

        for m_idx, dm in enumerate(dms):
            potential[m_idx] = np.asarray(
                self.mints.electrostatic_potential_value(
                    probe_charges, psi4_points, psi4.core.Matrix.from_array(dm)
                )
            )

        return potential

    def field_integrals(self, origin: np.ndarray) -> list[np.ndarray]:
        """Electric field integrals at `origin` (`MintsHelper.electric_field`), see
        `AOBasis.field_integrals`."""

        return [ints.to_array() for ints in self.mints.electric_field(origin)]

    def molecular_grid(
        self,
        radial_points: int,
        spherical_points: int,
        nuclear_scheme: str,
        bs_radius_alpha: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Psi4's molecular quadrature grid (`DFTGrid`), see `AOBasis.molecular_grid`.
        The grid options are set here and do not follow the global Psi4 DFT options."""

        int_options = {
            "DFT_RADIAL_POINTS": radial_points,
            "DFT_SPHERICAL_POINTS": spherical_points,
        }
        str_options = {
            "DFT_NUCLEAR_SCHEME": str(nuclear_scheme).upper(),
            "DFT_RADIAL_SCHEME": "TREUTLER",
            "DFT_PRUNING_SCHEME": "NONE",
            "DFT_BLOCK_SCHEME": "ATOMIC",  # every block of points belongs to one atom
        }

        # the Python binding takes only integer and string options,
        # the radial extent is read from the global options
        saved_options = OptionsState(["DFT_BS_RADIUS_ALPHA"])
        try:
            psi4.core.set_global_option("DFT_BS_RADIUS_ALPHA", float(bs_radius_alpha))
            grid = psi4.core.DFTGrid.build(
                self.basisset.molecule(), self.basisset, int_options, str_options
            )
        finally:
            saved_options.restore()

        points, weights, atom_index = [], [], []
        for block in grid.blocks():
            n_block = block.npoints()
            points.append(
                np.column_stack(
                    [np.asarray(v)[:n_block] for v in (block.x(), block.y(), block.z())]
                )
            )
            weights.append(np.asarray(block.w())[:n_block])
            atom_index.append(np.full(n_block, block.parent_atom(), dtype=int))

        atom_index = np.concatenate(atom_index)
        if np.any((atom_index < 0) | (atom_index >= len(self._charges))):
            raise RuntimeError("Psi4 returned grid blocks without a parent atom!")

        return np.concatenate(points), np.concatenate(weights), atom_index


def molecule_arrays(molecule: psi4.core.Molecule) -> tuple[np.ndarray, np.ndarray]:
    """
    Coordinates and nuclear charges of a Psi4 molecule, copied, read-only.

    Returns:
        tuple[np.ndarray, np.ndarray]: Coordinates in bohr, (natom, 3), and charges,
            (natom,), 0 for ghost atoms.
    """

    coordinates = np.array(molecule.geometry())
    charges = np.array([molecule.Z(atom) for atom in range(molecule.natom())])
    for array in (coordinates, charges):
        array.flags.writeable = False

    return coordinates, charges


def as_ao_basis(basisset: BasisLike) -> AOBasis:
    """
    The AO basis of an analysis function's `basisset` argument: an `AOBasis` as it is, a
    Psi4 basis set as a `Psi4Basis`.

    Raises:
        TypeError: If `basisset` is neither.
    """

    # first, so that no Psi4 is needed for another code's basis
    if isinstance(basisset, AOBasis):
        return basisset

    if isinstance(basisset, psi4.core.BasisSet):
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

    # first, so that no Psi4 is needed for another code's basis
    if isinstance(mol, AOBasis):
        return mol.coordinates, mol.charges

    if isinstance(mol, psi4.core.Molecule):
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
        basisset = psi4.core.Wavefunction.build(mol).basisset()

    return coordinates, charges, as_ao_basis(basisset)
