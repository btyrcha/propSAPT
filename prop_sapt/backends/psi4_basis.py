"""Psi4 basis sets as the AO basis of propSAPT's analysis functions, and as recorded in
density bundles.

The functions of `prop_sapt.evaluate`, `prop_sapt.partition`, `prop_sapt.cubes` and
`prop_sapt.forces` work from a `prop_sapt.backends.AOBasis`. They take a Psi4 basis set
as well: `prop_sapt.backends.ao_basis.as_ao_basis` makes a `Psi4Basis` of it.
`basis_fingerprint` is the Psi4 backend's `Backend.basis_fingerprint`.
"""

import hashlib
from collections.abc import Iterator

import numpy as np
import psi4
from psi4.driver.p4util import OptionsState

from .base import AOBasis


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
        """Values of the basis functions at `points`, see `AOBasis.values`."""

        for _, phi in self.value_blocks(points, max(len(points), 1)):
            return phi

        return np.zeros((0, self.nbf))

    def value_blocks(
        self, points: np.ndarray, block_size: int
    ) -> Iterator[tuple[slice, np.ndarray]]:
        """Values of the basis functions at blocks of `points`, see
        `AOBasis.value_blocks`. The Psi4 objects that compute them are made once per
        loop and shared by its blocks (rebuilding them per block makes the values about
        1.5 times slower). No other loop shares them, so loops in different threads do
        not interfere, and their memory is freed when the loop ends."""

        n_points = len(points)
        if n_points == 0:
            return

        nbf = self.nbf
        # delta = 0 switches the screening off, any positive cutoff zeroes distant
        # functions
        extents = psi4.core.BasisExtents(self.basisset, 0.0)
        # room for the largest block: Psi4 does not check it
        functions = psi4.core.BasisFunctions(
            self.basisset, min(block_size, n_points), nbf
        )

        for start in range(0, n_points, block_size):
            block_points = points[start : start + block_size]
            n_block = len(block_points)

            block = psi4.core.BlockOPoints(
                psi4.core.Vector.from_array(np.ascontiguousarray(block_points[:, 0])),
                psi4.core.Vector.from_array(np.ascontiguousarray(block_points[:, 1])),
                psi4.core.Vector.from_array(np.ascontiguousarray(block_points[:, 2])),
                psi4.core.Vector.from_array(
                    np.zeros(n_block)
                ),  # quadrature weights, unused
                extents,
            )
            functions.compute_functions(block)

            # values come for the block's local functions, scatter them into Psi4 AO
            # order
            local_to_global = np.asarray(block.functions_local_to_global(), dtype=int)
            phi = np.zeros((n_block, nbf))
            phi[:, local_to_global] = np.asarray(functions.basis_values()["PHI"])[
                :n_block, : local_to_global.size
            ]

            yield slice(start, start + n_block), phi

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


def option_basis(molecule: psi4.core.Molecule) -> Psi4Basis:
    """The basis set of the current `BASIS` option, built for a Psi4 molecule."""

    return Psi4Basis(psi4.core.Wavefunction.build(molecule).basisset())


def basis_fingerprint(basisset: psi4.core.BasisSet) -> dict:
    """
    Name, size and shell structure of a basis set, with a SHA-256 digest of its shells
    (centers, angular momenta, exponents and coefficients), as density bundles record
    it, see `prop_sapt.backends.Backend.basis_fingerprint`.
    """

    digest = hashlib.sha256()
    digest.update(f"puream={int(basisset.has_puream())}".encode())

    shells = []
    for index in range(basisset.nshell()):
        shell = basisset.shell(index)
        center = basisset.shell_to_center(index)
        nprimitive = shell.nprimitive
        shells.append([center, shell.am, nprimitive])

        digest.update(np.array([center, shell.am, nprimitive], dtype="<i8").tobytes())
        digest.update(
            np.array(
                [shell.exp(k) for k in range(nprimitive)]
                + [shell.original_coef(k) for k in range(nprimitive)],
                dtype="<f8",
            ).tobytes()
        )

    return {
        "name": basisset.name(),
        "blend": basisset.blend(),
        "puream": bool(basisset.has_puream()),
        "nbf": basisset.nbf(),
        "shells": shells,
        "sha256": digest.hexdigest(),
    }
