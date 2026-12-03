"""The AO basis contract, `prop_sapt.backends.AOBasis`, and Psi4's, against Psi4 itself."""

import sys
import threading

import numpy as np
import psi4
import pytest

from prop_sapt.backends import AOBasis
from prop_sapt.backends.ao_basis import as_ao_basis, atoms_and_basis, atoms_of
from prop_sapt.backends.psi4_basis import Psi4Basis, molecule_arrays

HE_POSITION = np.array([-2.5, 0.0, 0.0])  # bohr, as in `prepare_dimer`


@pytest.fixture(scope="module")
def basis(prepare_dimer):
    """The dimer's basis, as its backend gives it."""

    return prepare_dimer.backend.basis


@pytest.fixture(scope="module")
def points():
    """Random points around the He-H2 dimer, in bohr."""

    rng = np.random.default_rng(11)
    return rng.uniform([-6.0, -3.0, -3.0], [6.0, 3.0, 3.0], size=(40, 3))


@pytest.fixture(scope="module")
def phi_ref(basis, points):
    """Basis function values from Psi4's per-point `compute_phi`."""

    return np.array(
        [np.asarray(basis.basisset.compute_phi(*p)).reshape(-1) for p in points]
    )


def test_basis_of_the_psi4_backend(prepare_dimer, basis):
    """The backend's basis is the dimer basis set, on the dimer's atoms and in the AO
    order of the backend's arrays."""

    backend = prepare_dimer.backend

    assert isinstance(basis, Psi4Basis)
    assert backend.basis is basis
    assert basis.nbf == backend.nbf
    np.testing.assert_array_equal(basis.coordinates, backend.fragments.coordinates)
    np.testing.assert_array_equal(basis.charges, [2.0, 1.0, 1.0])
    np.testing.assert_allclose(basis.overlap(), backend.S, rtol=0, atol=1e-14)


def test_values_match_compute_phi(basis, points, phi_ref):
    """The values of any number of points at once, whatever the calls before: fewer
    points, more points, none."""

    fresh = Psi4Basis(basis.basisset)
    for stop in (7, 40, 1, 40, 0, 13):
        values = fresh.values(points[:stop])
        assert values.shape == (stop, basis.nbf)
        np.testing.assert_allclose(values, phi_ref[:stop], rtol=0, atol=1e-14)


def test_values_are_kept_by_the_caller(basis, points, phi_ref):
    """A later call does not overwrite the values of an earlier one."""

    values = basis.values(points[:5])
    basis.values(points[20:40])

    np.testing.assert_allclose(values, phi_ref[:5], rtol=0, atol=1e-14)


@pytest.mark.parametrize("block_size", [1, 7, 40, 100])
def test_value_blocks(basis, points, phi_ref, block_size):
    """Blocks of at most `block_size` points, in order, the last one shorter, as the
    contract's default makes them of `values`."""

    blocks = list(basis.value_blocks(points, block_size))
    default = list(AOBasis.value_blocks(basis, points, block_size))

    assert [chunk for chunk, _ in blocks] == [chunk for chunk, _ in default]
    assert all(0 < chunk.stop - chunk.start <= block_size for chunk, _ in blocks)
    np.testing.assert_allclose(
        np.concatenate([values for _, values in blocks]), phi_ref, rtol=0, atol=1e-14
    )
    assert list(basis.value_blocks(points[:0], block_size)) == []


@pytest.fixture
def frequent_thread_switches():
    """Python changes threads as often as it can."""

    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    yield
    sys.setswitchinterval(interval)


def test_values_in_two_threads(basis, points, phi_ref, frequent_thread_switches):
    """Two threads that share a basis, as the calls on one dimer do, each get the values
    at their own points."""

    blocks = [slice(0, 20), slice(20, 40)]
    start = threading.Barrier(len(blocks))
    wrong = [0, 0]
    failures = []

    def evaluate(thread):
        try:
            start.wait()
            for _ in range(1000):
                values = basis.values(points[blocks[thread]])
                error = np.max(np.abs(values - phi_ref[blocks[thread]]))
                wrong[thread] += error > 1e-12
        except Exception as error:
            failures.append(error)

    threads = [threading.Thread(target=evaluate, args=(thread,)) for thread in (0, 1)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert failures == []
    assert wrong == [0, 0]


def test_values_of_any_memory_layout(basis, points, phi_ref):
    """Points as a strided view and in Fortran order."""

    np.testing.assert_allclose(
        basis.values(points[::2]), phi_ref[::2], rtol=0, atol=1e-14
    )
    np.testing.assert_allclose(
        basis.values(np.asfortranarray(points)), phi_ref, rtol=0, atol=1e-14
    )


def test_potential_matches_potential_integrals(basis, points):
    """Tr(D V) with the integrals V = -<1/|r - R|> of an electron and a unit charge at
    the point, of Psi4's `ExternalPotential`."""

    rng = np.random.default_rng(3)
    dms = rng.standard_normal((2, basis.nbf, basis.nbf))
    dms = dms + dms.transpose(0, 2, 1)

    potential = basis.potential(dms, points[:6])

    assert potential.shape == (2, 6)
    for i, point in enumerate(points[:6]):
        external = psi4.core.ExternalPotential()
        external.addCharge(1.0, *point)
        integrals = np.asarray(external.computePotentialMatrix(basis.basisset))
        np.testing.assert_allclose(
            potential[:, i], np.einsum("Mij,ij->M", dms, integrals), rtol=1e-9
        )


def test_potential_of_non_symmetric_matrices(basis, points):
    """Tr(D V) takes all elements of D, not one triangle: the potential of a matrix that
    is not symmetric is that of its symmetric part, V being symmetric."""

    rng = np.random.default_rng(17)
    dm = rng.standard_normal((basis.nbf, basis.nbf))
    parts = [dm, dm.T, 0.5 * (dm + dm.T)]
    triangles = [np.tril(dm) + np.tril(dm, -1).T, np.triu(dm) + np.triu(dm, 1).T]

    potential = basis.potential(np.stack(parts + triangles), points[:6])

    np.testing.assert_allclose(potential[1], potential[0], rtol=0, atol=1e-11)
    np.testing.assert_allclose(potential[2], potential[0], rtol=0, atol=1e-11)
    for triangle in potential[3:]:
        assert np.max(np.abs(triangle - potential[0])) > 0.1


def test_potential_of_no_points(basis):
    potential = basis.potential(np.zeros((3, basis.nbf, basis.nbf)), np.zeros((0, 3)))

    assert potential.shape == (3, 0)


def test_field_is_the_gradient_of_the_potential(basis):
    """Tr(D <(r - R)/|r - R|^3>) is minus the gradient of the electrons' potential with
    respect to R, by central differences."""

    rng = np.random.default_rng(5)
    dm = rng.standard_normal((basis.nbf, basis.nbf))
    dm = dm + dm.T
    origin = np.array([0.3, -0.4, 0.8])
    step = 1e-3

    displaced = np.array(
        [origin + sign * step * axis for axis in np.eye(3) for sign in (1, -1)]
    )
    plus_minus = basis.potential(dm[None], displaced)[0].reshape(3, 2)
    gradient = (plus_minus[:, 0] - plus_minus[:, 1]) / (2 * step)

    field = [np.sum(dm * component) for component in basis.field_integrals(origin)]

    np.testing.assert_allclose(field, -gradient, rtol=1e-4)


def test_ghost_atoms_have_no_charge(prepare_dimer):
    """Monomer A's basis set is on all atoms of the dimer, the H atoms as ghosts."""

    basis = Psi4Basis(prepare_dimer.wfnA.basisset())

    assert basis.nbf == prepare_dimer.nbf
    assert basis.coordinates.shape == (3, 3)
    np.testing.assert_array_equal(basis.coordinates[0], HE_POSITION)
    np.testing.assert_array_equal(basis.charges, [2.0, 0.0, 0.0])


@pytest.mark.parametrize("attribute", ["coordinates", "charges"])
def test_atoms_are_read_only_copies(basis, attribute):
    with pytest.raises(ValueError, match="read-only"):
        getattr(basis, attribute)[0] = 0.0


def test_psi4_basis_of_something_else(prepare_dimer):
    with pytest.raises(TypeError, match="psi4.core.BasisSet"):
        Psi4Basis(prepare_dimer.get_psi4_molecule())


def test_as_ao_basis(basis):
    wrapped = as_ao_basis(basis.basisset)

    assert as_ao_basis(basis) is basis
    assert isinstance(wrapped, Psi4Basis)
    assert wrapped.basisset is basis.basisset
    for other in (None, "aug-cc-pvtz", basis.basisset.molecule()):
        with pytest.raises(TypeError, match="`basisset` should be of type"):
            as_ao_basis(other)


def test_atoms_and_basis(prepare_dimer, basis, he_h2_settings):
    """`mol` sets the atoms and `basisset` the basis functions. An AO basis is both."""

    mol = prepare_dimer.get_psi4_molecule()
    ghosts = prepare_dimer.wfnA.basisset()

    coordinates, charges, of_basis = atoms_and_basis(basis, None)
    assert of_basis is basis
    assert coordinates is basis.coordinates and charges is basis.charges

    # the atoms of the molecule, all real, with another basis set's functions
    coordinates, charges, of_ghosts = atoms_and_basis(mol, ghosts)
    assert of_ghosts.basisset is ghosts
    np.testing.assert_array_equal(coordinates, basis.coordinates)
    np.testing.assert_array_equal(charges, [2.0, 1.0, 1.0])

    # the atoms of an AO basis, with another basis set's functions
    coordinates, charges, of_ghosts = atoms_and_basis(basis, ghosts)
    assert of_ghosts.basisset is ghosts
    np.testing.assert_array_equal(charges, [2.0, 1.0, 1.0])

    # without a basis set, the one of the `BASIS` option
    _, _, from_option = atoms_and_basis(mol, None)
    assert from_option.nbf == basis.nbf


def test_atoms_of_updates_the_geometry(prepare_dimer, monkeypatch):
    """As `Molecule.to_arrays`, the geometry of a molecule is updated first, so that
    changes the user made to it count."""

    mol = prepare_dimer.get_psi4_molecule()
    update = psi4.core.Molecule.update_geometry
    updated = []

    def recorded(molecule):
        updated.append(molecule)
        update(molecule)

    monkeypatch.setattr(psi4.core.Molecule, "update_geometry", recorded)

    coordinates, charges = atoms_of(mol)
    assert updated == [mol]

    expected, _, _, elements, _ = mol.to_arrays()
    np.testing.assert_array_equal(coordinates, expected)
    np.testing.assert_array_equal(charges, elements)


@pytest.mark.parametrize(
    "atoms, basis_name, charges",
    [
        ("Xe 0.0 0.0 0.0\nHe 6.0 0.0 0.0", "def2-svp", [54 - 28, 2]),
        ("He 0.0 0.0 0.0\n@Ne 6.0 0.0 0.0\n@He 3.0 0.0 0.0", "cc-pvdz", [2, 0, 0]),
    ],
    ids=["ecp", "ghosts"],
)
def test_charges_of_ecp_and_ghost_atoms(atoms, basis_name, charges):
    """The charges are those of `Molecule.to_arrays`, which the analysis functions took
    before: an ECP reduces the charge of its atom once the basis set has been built, and
    ghost atoms have none."""

    molecule = psi4.core.Molecule.from_string(
        f"symmetry c1\nno_com\nno_reorient\nunits bohr\n0 1\n{atoms}"
    )
    molecule.update_geometry()
    basisset = psi4.core.BasisSet.build(molecule, "ORBITAL", basis_name)

    expected, _, _, elements, _ = molecule.to_arrays()
    np.testing.assert_array_equal(elements, charges)
    for arrays in (molecule_arrays(molecule), atoms_of(Psi4Basis(basisset))):
        np.testing.assert_array_equal(arrays[0], expected)
        np.testing.assert_array_equal(arrays[1], elements)


def test_atoms_and_basis_of_something_else(prepare_dimer, basis):
    mol = prepare_dimer.get_psi4_molecule()

    with pytest.raises(TypeError, match="`mol` should be of type"):
        atoms_and_basis(prepare_dimer, None)
    for atoms in (mol, basis):
        with pytest.raises(TypeError, match="`basisset` should be of type"):
            atoms_and_basis(atoms, "aug-cc-pvtz")


def test_no_molecular_grid_by_default(basis):
    """The grid is the one optional part of the contract."""

    class NoGrid(Psi4Basis):
        molecular_grid = AOBasis.molecular_grid

    with pytest.raises(NotImplementedError, match="NoGrid has no molecular quadrature"):
        NoGrid(basis.basisset).molecular_grid(20, 110, "TREUTLER", 1.0)


def test_basis_needs_the_operations():
    class NoOperations(AOBasis):
        pass

    with pytest.raises(TypeError, match="abstract"):
        NoOperations()
