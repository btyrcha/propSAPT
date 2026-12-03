"""The s-Gaussian basis: a test double of the AO basis contract, not a basis option.

It implements `prop_sapt.backends.AOBasis` in NumPy for contracted s functions alone, as
STO-3G has on H and He, where every integral is a textbook formula. A code's basis is
what it stands in for: the analysis functions run on it with no call into Psi4, and its
numbers are independent of Psi4's. It has no molecular grid, the optional part of the
contract.
"""

import math
from dataclasses import dataclass

import numpy as np
import psi4

from prop_sapt.backends import AOBasis


@dataclass(frozen=True, eq=False)
class SShell:
    """A contracted s function, ``sum_k coefficients_k exp(-exponents_k |r - center|^2)``
    with the normalisation in the coefficients."""

    center: np.ndarray
    exponents: np.ndarray
    coefficients: np.ndarray


class SGaussianBasis(AOBasis):
    """
    Contracted s functions on atoms, see the module docstring; `record` makes one of a
    Psi4 basis set.

    Args:
        shells (Sequence[SShell]): The functions, in AO order.
        coordinates (np.ndarray): Coordinates of the atoms in bohr, (natom, 3).
        charges (np.ndarray): Nuclear charges of the atoms, 0 for ghost atoms.
    """

    def __init__(self, shells, coordinates, charges):
        self.shells = list(shells)
        self._coordinates = np.array(coordinates)
        self._charges = np.array(charges)

    @classmethod
    def record(cls, basisset: psi4.core.BasisSet) -> "SGaussianBasis":
        """
        The functions and atoms of a Psi4 basis set, copied.

        Raises:
            ValueError: If the basis set has functions other than s.
        """

        if basisset.max_am() > 0:
            raise ValueError("The s-Gaussian basis has s functions only.")

        molecule = basisset.molecule()
        coordinates = np.array(molecule.geometry())
        shells = []
        for index in range(basisset.nshell()):
            shell = basisset.shell(index)
            primitives = range(shell.nprimitive)
            shells.append(
                SShell(
                    center=coordinates[basisset.shell_to_center(index)],
                    exponents=np.array([shell.exp(k) for k in primitives]),
                    coefficients=np.array([shell.coef(k) for k in primitives]),
                )
            )

        return cls(
            shells, coordinates, [molecule.Z(a) for a in range(molecule.natom())]
        )

    @property
    def nbf(self):
        return len(self.shells)

    @property
    def coordinates(self):
        return self._coordinates

    @property
    def charges(self):
        return self._charges

    def values(self, points):
        values = np.zeros((len(points), self.nbf))
        for m, shell in enumerate(self.shells):
            r2 = np.sum((points - shell.center) ** 2, axis=1)
            values[:, m] = np.exp(-np.outer(r2, shell.exponents)) @ shell.coefficients

        return values

    def overlap(self):
        S = np.zeros((self.nbf, self.nbf))
        for m, n, p, K, _ in self._pairs():
            S[m, n] += K * (math.pi / p) ** 1.5

        return S

    def potential(self, dms, points):
        potential = np.zeros((len(dms), len(points)))
        for m, n, p, K, P in self._pairs():
            t = p * np.sum((P - points) ** 2, axis=1)
            integrals = 2 * math.pi / p * K * boys_0(t)
            potential -= np.outer(dms[:, m, n], integrals)

        return potential

    def field_integrals(self, origin):
        field = np.zeros((3, self.nbf, self.nbf))
        for m, n, p, K, P in self._pairs():
            t = p * np.sum((P - origin) ** 2)
            field[:, m, n] += 4 * math.pi * K * boys_1(t) * (P - origin)

        return list(field)

    def _pairs(self):
        """The products of the primitives of every two functions m and n, as Gaussians
        ``K exp(-p |r - P|^2)``: yields m, n, p, K and P."""

        for m, A in enumerate(self.shells):
            for n, B in enumerate(self.shells):
                separation = np.sum((A.center - B.center) ** 2)
                for a, c in zip(A.exponents, A.coefficients):
                    for b, d in zip(B.exponents, B.coefficients):
                        p = a + b
                        K = c * d * math.exp(-a * b / p * separation)
                        yield m, n, p, K, (a * A.center + b * B.center) / p


def boys_0(t):
    """Boys function F_0(t) = sqrt(pi / t) erf(sqrt(t)) / 2."""

    t = np.asarray(t, dtype=float)
    root = np.sqrt(np.maximum(t, 1e-8))
    erf = np.vectorize(math.erf, otypes=[float])(root)

    return np.where(t < 1e-8, 1 - t / 3, 0.5 * math.sqrt(math.pi) / root * erf)


def boys_1(t):
    """Boys function F_1(t) = (F_0(t) - exp(-t)) / (2 t), by its series near 0."""

    t = np.asarray(t, dtype=float)
    series = 1 / 3 - t / 5 + t**2 / 14 - t**3 / 54 + t**4 / 264

    return np.where(
        t < 1e-3, series, (boys_0(t) - np.exp(-t)) / (2 * np.maximum(t, 1e-8))
    )
