"""The analysis functions on a basis that is not Psi4's, the s-Gaussian test double of
`tests/s_gaussian_basis.py`, and those of a dimer on the replay backend with it: against
Psi4's numbers, with no call into Psi4."""

import numpy as np
import psi4
import pytest
from psi4.driver.p4util import OptionsState

from prop_sapt import (
    Dimer,
    calc_densities,
    checks,
    cubes,
    forces,
    partition,
)
from prop_sapt.backends.psi4_basis import Psi4Basis

from .he_h2 import HE_H2, OPTIONS
from .replay_backend import ReplayBackend, no_psi4_calls
from .s_gaussian_basis import SGaussianBasis

# NumPy's s-Gaussian formulas against Psi4's integrals on He-H2: 2e-15
ATOL = 1e-12
# the density matrices of the two dimers, in the cubes `calc_densities` saves
DENSITY_CUBES_ATOL = 1e-9


@pytest.fixture(scope="module")
def psi4_dimer():
    """He-H2 in STO-3G, s functions alone, with Psi4's J/K fitted in the `DF_BASIS_SAPT`
    basis as the replay backend's are. The options it changes are restored afterwards.
    """

    psi4.core.set_output_file("output.dat", True)
    saved = OptionsState(["BASIS"], ["SCF_TYPE"], ["DF_BASIS_SCF"], ["DF_BASIS_SAPT"])
    try:
        psi4.set_options(OPTIONS)
        psi4.set_options(
            {
                "basis": "sto-3g",
                "scf_type": "df",
                "df_basis_scf": OPTIONS["DF_BASIS_SAPT"],
            }
        )
        return Dimer(HE_H2)
    finally:
        saved.restore()


@pytest.fixture(scope="module")
def s_basis(psi4_dimer):
    return SGaussianBasis.record(psi4_dimer.get_psi4_basisset())


@pytest.fixture(scope="module")
def s_dimer(psi4_dimer, s_basis):
    """The replay of `psi4_dimer`'s calculation, on the s-Gaussian basis."""

    return Dimer.from_backend(ReplayBackend.record(psi4_dimer.backend, basis=s_basis))


@pytest.fixture(scope="module")
def densities(psi4_dimer):
    """Monomer density matrices."""

    return {
        "A": 2 * psi4_dimer.Co_A @ psi4_dimer.Co_A.T,
        "B": 2 * psi4_dimer.Co_B @ psi4_dimer.Co_B.T,
    }


@pytest.fixture(scope="module")
def points():
    """Random points around the dimer, and its He nucleus, in bohr."""

    rng = np.random.default_rng(13)
    points = rng.uniform([-6.0, -3.0, -3.0], [6.0, 3.0, 3.0], size=(30, 3))
    points[4] = [-2.5, 0.0, 0.0]

    return points


@pytest.fixture(scope="module")
def grid(psi4_dimer):
    """Psi4's quadrature grid, for the s-Gaussian basis, which has none."""

    return partition.molecular_grid(psi4_dimer.basis)


def assert_close(actual, expected, atol=ATOL):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=atol)


def test_s_gaussian_basis_matches_psi4(psi4_dimer, s_basis, densities, points):
    """Every operation of the contract, so its conventions hold in two codes."""

    psi4_basis = psi4_dimer.basis
    dms = np.stack(list(densities.values()))

    assert isinstance(psi4_basis, Psi4Basis)
    assert not isinstance(s_basis, Psi4Basis)
    assert s_basis.nbf == psi4_basis.nbf == 3
    assert_close(s_basis.coordinates, psi4_basis.coordinates)
    assert_close(s_basis.charges, psi4_basis.charges)
    assert_close(s_basis.overlap(), psi4_dimer.S)
    assert_close(s_basis.values(points), psi4_basis.values(points))
    assert_close(s_basis.potential(dms, points), psi4_basis.potential(dms, points))
    for point in points:
        assert_close(s_basis.field_integrals(point), psi4_basis.field_integrals(point))


def test_potential_of_non_symmetric_matrices(psi4_dimer, s_basis, points):
    """Both codes take all elements of a matrix that is not symmetric."""

    rng = np.random.default_rng(19)
    dms = rng.standard_normal((2, s_basis.nbf, s_basis.nbf))
    assert np.max(np.abs(dms - dms.transpose(0, 2, 1))) > 0.1

    assert_close(
        s_basis.potential(dms, points), psi4_dimer.basis.potential(dms, points)
    )


def test_s_gaussian_basis_of_p_functions(prepare_dimer):
    with pytest.raises(ValueError, match="s functions only"):
        SGaussianBasis.record(prepare_dimer.get_psi4_basisset())


def test_point_values(psi4_dimer, s_dimer, densities, points):
    dms = list(densities.values())
    coeffs = psi4_dimer.C_A

    with no_psi4_calls():
        rho = s_dimer.evaluate_density(dms, points, chunk_size=7)
        psi = s_dimer.evaluate_orbital(coeffs, points)
        esp = s_dimer.evaluate_esp(dms, points, nuclei=True)

    assert_close(rho, psi4_dimer.evaluate_density(dms, points))
    assert_close(psi, psi4_dimer.evaluate_orbital(coeffs, points))
    assert_close(esp, psi4_dimer.evaluate_esp(dms, points, nuclei=True))


def test_cubes(psi4_dimer, s_dimer, densities, tmp_path):
    matrices = [densities["A"], psi4_dimer.C_B[:, 0], densities["B"]]
    settings = {"obj_type": ["density", "orbital", "esp"], "grid_step": 0.8}

    with no_psi4_calls():
        on_s = s_dimer.make_cube(matrices, esp_nuclei=True, **settings)
        standalone = cubes.make_cube(s_dimer.basis, matrices, **settings)
        s_dimer.save_cube(densities["A"], filename=tmp_path / "rho.cube", grid_step=0.8)

    expected = psi4_dimer.make_cube(matrices, esp_nuclei=True, **settings)
    for cube, reference in zip(on_s, expected, strict=True):
        assert_close(cube.volumetric_data, reference.volumetric_data)
        assert_close(cube.origin, reference.origin)
        for atom, other in zip(cube.atoms, reference.atoms, strict=True):
            assert atom[:2] == other[:2]
            assert_close(atom[2], other[2])
    # the ESP cube above has the nuclei too, the others are the same
    assert_close(standalone[0].volumetric_data, expected[0].volumetric_data)
    assert (tmp_path / "rho.cube").exists()


@pytest.mark.parametrize("weights", ["becke", "hirshfeld"])
def test_fragment_operators(psi4_dimer, s_dimer, densities, grid, weights):
    with no_psi4_calls():
        ops = s_dimer.fragment_operators(weights, grid=grid)
        population = ops.population("A", densities["A"])

    expected = psi4_dimer.fragment_operators(weights, grid=grid)
    for fragment in ("A", "B"):
        assert_close(ops.overlap(fragment), expected.overlap(fragment))
        assert_close(ops.first_moment(fragment), expected.first_moment(fragment))
    assert_close(ops.ao_overlap, expected.ao_overlap)
    assert_close(population, expected.population("A", densities["A"]))


def test_partition_check(s_basis, grid):
    """The check of the fragment weights, which warns when they do not sum to 1."""

    with no_psi4_calls(), pytest.warns(checks.InvariantWarning, match="do not sum"):
        defect = checks.check_partition_of_unity(
            grid.points, grid.weights, {"A": 0.5 * np.ones_like(grid.weights)}, s_basis
        )

    assert defect == pytest.approx(0.5, abs=1e-3)


def test_forces(psi4_dimer, s_basis, densities):
    dms = list(densities.values())

    for atom in range(3):
        with no_psi4_calls():
            on_s = forces.calc_force_at_nuc(s_basis, dms, atom)
            nuclear = forces.calc_force_nuc_nuc(s_basis, atom)

        assert_close(on_s, forces.calc_force_at_nuc(psi4_dimer.basis, dms, atom))
        assert_close(nuclear, forces.calc_force_nuc_nuc(psi4_dimer.basis, atom))


def test_density_cubes_of_calc_densities(psi4_dimer, s_dimer, tmp_path):
    """From a backend's arrays to the cube files of the density changes."""

    with no_psi4_calls():
        calc_densities(
            s_dimer,
            save_cubes=True,
            cubes_dir=str(tmp_path / "s"),
        )
    calc_densities(psi4_dimer, save_cubes=True, cubes_dir=str(tmp_path / "psi4"))

    names = sorted(path.name for path in (tmp_path / "psi4").iterdir())
    assert names and names == sorted(path.name for path in (tmp_path / "s").iterdir())
    for name in names:
        values, expected = (
            cubes.read_cube_file(tmp_path / code / name).volumetric_data
            for code in ("s", "psi4")
        )
        assert np.max(np.abs(expected)) > 100 * DENSITY_CUBES_ATOL
        assert_close(values, expected, DENSITY_CUBES_ATOL)


def test_no_molecular_grid(s_dimer):
    """The grid is optional: without one, the caller's grid is needed."""

    with (
        no_psi4_calls(),
        pytest.raises(NotImplementedError, match="SGaussianBasis has no molecular"),
    ):
        s_dimer.fragment_operators("becke")


@pytest.mark.parametrize(
    "change, message",
    [
        ("order", "not on the dimer's atoms"),
        ("size", "has 2 functions, but its matrices 3"),
    ],
)
def test_basis_of_other_atoms_or_functions(psi4_dimer, s_basis, grid, change, message):
    """A dimer refuses a backend's basis on its atoms in another order, which would
    swap the fragments' weights without an error, or with other functions."""

    if change == "order":
        basis = SGaussianBasis(
            s_basis.shells, s_basis.coordinates[::-1], s_basis.charges[::-1]
        )
    else:
        basis = SGaussianBasis(s_basis.shells[:2], s_basis.coordinates, s_basis.charges)
    dimer = Dimer.from_backend(ReplayBackend.record(psi4_dimer.backend, basis=basis))

    for analyse in (
        lambda: dimer.basis,
        lambda: dimer.fragment_operators("becke", grid=grid),
    ):
        with pytest.raises(ValueError, match=message):
            analyse()


@pytest.mark.parametrize(
    "analyse",
    [
        lambda dimer: dimer.basis,
        lambda dimer: dimer.make_cube(np.eye(dimer.nbf)),
        lambda dimer: dimer.evaluate_density(np.eye(dimer.nbf), np.zeros((1, 3))),
        lambda dimer: dimer.evaluate_orbital(np.ones(dimer.nbf), np.zeros((1, 3))),
        lambda dimer: dimer.evaluate_esp(np.eye(dimer.nbf), np.zeros((1, 3))),
        lambda dimer: dimer.fragment_operators("becke"),
    ],
    ids=["basis", "make_cube", "density", "orbital", "esp", "fragment_operators"],
)
def test_backend_without_a_basis(replay_dimer, analyse):
    """The analysis of a dimer whose backend has no basis says so."""

    with (
        no_psi4_calls(),
        pytest.raises(NotImplementedError, match="ReplayBackend has no `basis`"),
    ):
        analyse(replay_dimer)
