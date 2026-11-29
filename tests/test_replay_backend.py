"""The replay backend (`tests/replay_backend.py`), a test double of the backend contract:
its operations against Psi4's on the same fitted integrals."""

import numpy as np
import pytest

from .replay_backend import ReplayBackend

# The replay redoes J/K and the Hessian products in NumPy, Psi4 in its DF J/K objects:
# on He-H2 the J/K agree to 6e-13 and the Hessian products to 1.1e-10 (on values up to
# 16, MemDFJK in `cphf_Hx` against DiskDFJK in `compute_jk`).
JK_ATOL = 1e-11
HESSIAN_ATOL = 1e-9


@pytest.fixture(scope="module")
def backends(matched_psi4_dimer, replay_dimer):
    return matched_psi4_dimer.backend, replay_dimer.backend


def test_replay_copies_the_recorded_arrays(backends):
    psi4_backend, replay = backends

    assert isinstance(replay, ReplayBackend)
    assert replay.reference == "RHF"
    assert replay.fragments is psi4_backend.fragments
    assert replay.nuclear_repulsion == psi4_backend.nuclear_repulsion

    recorded = [(replay.S, psi4_backend.S), (replay.Qpq, psi4_backend.Qpq)]
    for label in "AB":
        mine, theirs = replay.monomers[label], psi4_backend.monomers[label]
        assert (mine.ndocc, mine.energy) == (theirs.ndocc, theirs.energy)
        recorded += [(mine.C, theirs.C), (mine.eps, theirs.eps), (mine.V, theirs.V)]
    recorded += list(zip(replay.dipole_integrals(), psi4_backend.dipole_integrals()))
    recorded.append((replay.nuclear_dipole(), psi4_backend.nuclear_dipole()))

    for copy, original in recorded:
        np.testing.assert_array_equal(copy, original)
        assert not np.shares_memory(copy, original)


def test_compute_jk_matches_psi4(backends, matched_psi4_dimer):
    """J and K of the occupied orbitals and of a non-symmetric density."""

    psi4_backend, replay = backends
    mol = matched_psi4_dimer
    rng = np.random.default_rng(5)
    lefts = [mol.Co_A, mol.Co_B, rng.standard_normal((replay.nbf, 3))]
    rights = [mol.Co_A, mol.Co_B, rng.standard_normal((replay.nbf, 3))]

    J_psi4, K_psi4 = psi4_backend.compute_jk(lefts, rights)
    J_replay, K_replay = replay.compute_jk(lefts, rights)

    assert len(J_replay) == len(K_replay) == 3
    for mine, theirs in zip(J_replay + K_replay, J_psi4 + K_psi4):
        np.testing.assert_allclose(mine, theirs, rtol=0, atol=JK_ATOL)


@pytest.mark.parametrize("monomer", ["A", "B"])
def test_orbital_hessian_products_match_psi4(backends, monomer):
    psi4_backend, replay = backends
    reference = replay.monomers[monomer]
    rng = np.random.default_rng(11)
    vectors = [
        rng.standard_normal((reference.ndocc, reference.nmo - reference.ndocc))
        for _ in range(3)
    ]

    products = replay.orbital_hessian_product(monomer, vectors)

    assert len(products) == 3
    for mine, theirs in zip(
        products, psi4_backend.orbital_hessian_product(monomer, vectors)
    ):
        np.testing.assert_allclose(mine, theirs, rtol=0, atol=HESSIAN_ATOL)


def hessian_matrix(backend, monomer):
    """The orbital Hessian of `monomer`, from its products with the unit vectors."""

    reference = backend.monomers[monomer]
    shape = (reference.ndocc, reference.nmo - reference.ndocc)
    units = [unit.reshape(shape) for unit in np.eye(np.prod(shape))]

    return np.column_stack(
        [product.ravel() for product in backend.orbital_hessian_product(monomer, units)]
    )


@pytest.mark.parametrize("monomer", ["A", "B"])
def test_orbital_hessian_symmetric_positive(backends, monomer):
    """Symmetric for symmetric integrals, and positive definite. Psi4's `Qpq` is
    symmetric in p and q only to round-off (8e-13 on He-H2), which the diffuse virtual
    orbitals amplify in the Hessian to 2e-11, so the symmetry is checked on `Qpq`
    symmetrized."""

    _, replay = backends
    symmetrized = ReplayBackend(
        monomers=replay.monomers,
        S=replay.S,
        Qpq=0.5 * (replay.Qpq + replay.Qpq.transpose(0, 2, 1)),
        nuclear_repulsion=replay.nuclear_repulsion,
        fragments=replay.fragments,
        dipole_integrals=replay.dipole_integrals(),
        nuclear_dipole=replay.nuclear_dipole(),
    )

    hessian = hessian_matrix(symmetrized, monomer)
    np.testing.assert_allclose(hessian, hessian.T, rtol=0, atol=1e-11)

    hessian = hessian_matrix(replay, monomer)
    assert np.linalg.eigvalsh(0.5 * (hessian + hessian.T)).min() > 0


def test_orbital_hessian_product_of_nothing(backends):
    _, replay = backends

    assert replay.orbital_hessian_product("A", []) == []
