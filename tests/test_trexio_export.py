"""Tests of the TREXIO export of the density changes (`prop_sapt.trexio_export`).

The files are read back with trexio and evaluated by `tests.trexio_spec`, which follows the
TREXIO specification and is independent of Psi4. The tests that write files need trexio
and skip without it.
"""

import importlib.util
import sys

import numpy as np
import psi4
import pytest

import prop_sapt.densities as densities_module
from prop_sapt import (
    DENSITY_COMPONENTS,
    calc_densities,
    load_densities,
    reset_propsapt_options,
)
from prop_sapt.artifacts import (
    DENSITIES_FILENAME,
    density_file_names,
    save_densities,
)
from prop_sapt.cli import main
from prop_sapt.evaluate import evaluate_basis_functions
from prop_sapt.fragments import DimerFragments
from prop_sapt.natural_orbitals import NaturalOrbitals, density_natural_orbitals
from prop_sapt.trexio_export import (
    DEFAULT_RELATIVE_CUTOFF,
    ENCODING,
    TrexioExportError,
    _system_arrays,
    _write_file,
    export_trexio,
    import_trexio,
)

from . import trexio_spec
from .he_h2 import OPTIONS

needs_trexio = pytest.mark.skipif(
    importlib.util.find_spec("trexio") is None, reason="trexio not installed"
)

WATER_HE = """
0 1
O   0.000000   0.000000   0.117300
H   0.000000   0.757200  -0.469200
H   0.000000  -0.757200  -0.469200
--
0 1
He  0.000000   0.000000   3.200000
symmetry c1
no_com
no_reorient
"""


@pytest.fixture(autouse=True, scope="module")
def restore_psi4_state():
    """Restores the global Psi4 and propSAPT state for the test modules after this one,
    as the tests here build molecules and basis sets of their own."""

    threads = psi4.core.get_num_threads()

    yield

    psi4.core.clean_options()
    psi4.set_options(OPTIONS)
    psi4.set_memory("2 GB")
    psi4.set_num_threads(threads)
    psi4.core.set_output_file("output.dat", True)
    reset_propsapt_options()


@pytest.fixture
def restore_puream():
    """A test setting the puream option leaves it to the basis sets again."""

    yield
    psi4.core.revoke_global_option_changed("PUREAM")


def _points(molecule, count=400, seed=7):
    rng = np.random.default_rng(seed)
    centers = np.asarray(molecule.geometry())
    return centers[rng.integers(0, len(centers), count)] + rng.normal(
        scale=0.9, size=(count, 3)
    )


def _write_aos(path, molecule, basisset):
    """A file whose orbitals are the AOs of `basisset`, one by one."""

    trexio = import_trexio()
    nbf = basisset.nbf()
    system = _system_arrays(DimerFragments.from_molecule(molecule), basisset)
    aos = NaturalOrbitals(np.ones(nbf), np.eye(nbf), np.full(nbf, "A"))
    _write_file(trexio, path, system, aos, "AOs")


@needs_trexio
@pytest.mark.parametrize(
    "basis, puream",
    [("cc-pvqz", None), ("cc-pvqz", False), ("6-31gss", None), ("sto-3g", None)],
)
def test_aos_are_psi4s(tmp_path, restore_puream, basis, puream):
    """The AOs written, evaluated as the TREXIO specification defines them, are Psi4's:
    spherical (up to g) and Cartesian shells, in Psi4's order and normalisation."""

    psi4.core.set_output_file("output.dat", True)
    if puream is not None:
        psi4.set_options({"puream": puream})
    molecule = psi4.geometry(WATER_HE)
    molecule.update_geometry()
    basisset = psi4.core.BasisSet.build(molecule, "ORBITAL", basis)
    path = tmp_path / "aos.h5"

    _write_aos(path, molecule, basisset)

    data = trexio_spec.read_file(path)
    assert data["cartesian"] == (0 if basisset.has_puream() else 1)
    points = _points(molecule)
    np.testing.assert_allclose(
        trexio_spec.orbital_values(data, points),
        evaluate_basis_functions(points, basisset),
        rtol=0,
        atol=1e-12,
    )


@needs_trexio
def test_nuclei_ghosts_and_ecps():
    """Ghost atoms are nuclei of charge 0 labelled "X"; an ECP reduces the charge."""

    psi4.core.set_output_file("output.dat", True)
    molecule = psi4.geometry("""
0 1
I  0.0 0.0 0.0
H  0.0 0.0 1.6
--
0 1
He 0.0 0.0 5.0
--
0 1
@Ne 0.0 3.0 0.0
symmetry c1
no_com
no_reorient
units bohr
""")
    molecule.update_geometry()
    basisset = psi4.core.BasisSet.build(molecule, "ORBITAL", "def2-svp")

    system = _system_arrays(DimerFragments.from_molecule(molecule), basisset)

    assert system.labels == ["I", "H", "He", "X"]
    np.testing.assert_array_equal(system.charges, [53 - 28, 1, 2, 0])
    np.testing.assert_allclose(system.coordinates, np.asarray(molecule.geometry()))


@needs_trexio
def test_shells_above_g_warn():
    """VIAMD reads shells up to g: a basis set with h shells warns."""

    psi4.core.set_output_file("output.dat", True)
    molecule = psi4.geometry("""
0 1
Ne 0.0 0.0 0.0
--
0 1
He 0.0 0.0 6.0
symmetry c1
no_com
no_reorient
units bohr
""")
    molecule.update_geometry()
    basisset = psi4.core.BasisSet.build(molecule, "ORBITAL", "cc-pv5z")

    with pytest.warns(UserWarning, match="VIAMD reads shells up to l = 4"):
        _system_arrays(DimerFragments.from_molecule(molecule), basisset)


def test_mixed_shells_are_refused():
    """A basis set of spherical and Cartesian shells cannot be written."""

    class Shell:
        def __init__(self, am, pure):
            self.am = am
            self._pure = pure

        def is_pure(self):
            return self._pure

    class Basis:
        shells = [Shell(0, True), Shell(2, True), Shell(2, False)]

        def nshell(self):
            return len(self.shells)

        def shell(self, index):
            return self.shells[index]

        def name(self):
            return "MIXED"

    with pytest.raises(TrexioExportError, match="mixes spherical and Cartesian"):
        _system_arrays(None, Basis())


# the He-H2 densities, computed once


@pytest.fixture(scope="module")
def he_h2_densities(prepare_dimer):
    return calc_densities(prepare_dimer)


@needs_trexio
def test_files_hold_the_densities(tmp_path, prepare_dimer, he_h2_densities):
    """Every file's alpha - beta density is the total density change (twice the one-spin
    matrix): as a matrix, and at points as the specification evaluates it."""

    paths = export_trexio(
        he_h2_densities, tmp_path, dimer=prepare_dimer, relative_cutoff=0.0
    )

    assert [path.name for path in paths] == list(
        density_file_names(he_h2_densities, ".h5").values()
    )
    points = _points(prepare_dimer.get_psi4_molecule(), count=300)
    for key, path in zip(he_h2_densities, paths):
        data = trexio_spec.read_file(path)
        signs = np.where(data["mo_spin"] == 0, 1.0, -1.0)
        coefficients = data["mo_coefficient"].T
        rebuilt = (coefficients * (signs * data["mo_occupation"])) @ coefficients.T
        np.testing.assert_allclose(
            rebuilt, 2 * he_h2_densities[key], rtol=0, atol=1e-12, err_msg=key
        )
        if key in ("total", "pol_A", "Disp_B"):
            np.testing.assert_allclose(
                trexio_spec.difference_density(data, points),
                prepare_dimer.evaluate_density(2 * he_h2_densities[key], points),
                rtol=0,
                atol=1e-14,
                err_msg=key,
            )


@needs_trexio
def test_file_contents(tmp_path, prepare_dimer, he_h2_densities):
    """The orbitals of a file: alpha for the positive occupations by decreasing n, beta for
    the negative ones by decreasing |n|, without the numerically zero ones; the nuclei, the
    description and the orbital type."""

    (path,) = export_trexio(
        he_h2_densities, tmp_path, dimer=prepare_dimer, keys=["Ind"]
    )

    data = trexio_spec.read_file(path)
    orbitals = density_natural_orbitals(he_h2_densities, prepare_dimer, keys=["Ind"])
    n = orbitals["Ind"].occupations
    n = n[np.abs(n) > DEFAULT_RELATIVE_CUTOFF * np.abs(n).max()]
    expected = 2 * np.concatenate([n[n > 0], -n[n < 0][::-1]])

    np.testing.assert_allclose(data["mo_occupation"], expected, rtol=0, atol=0)
    np.testing.assert_array_equal(
        data["mo_spin"], [0] * np.sum(n > 0) + [1] * np.sum(n < 0)
    )
    assert len(n) < 2 * prepare_dimer.nmo  # the numerically zero ones were dropped
    assert data["mo_type"] == "Natural"
    assert "'Ind' of the dimer (A + B)" in data["description"]
    assert ENCODING in data["description"]
    assert list(data["label"]) == ["He", "H", "H"]
    np.testing.assert_array_equal(data["charge"], [2.0, 1.0, 1.0])


@needs_trexio
def test_export_needs_a_dimer():
    with pytest.raises(TypeError, match="`dimer` is needed"):
        export_trexio({"pol_A": np.zeros((2, 2))})


@pytest.mark.parametrize("cutoff", [-1e-12, 1.0, 2.0, float("nan"), float("inf")])
def test_relative_cutoff_is_checked(tmp_path, cutoff):
    """A negative cutoff would keep the orbitals of zero occupation, and one of 1 or
    more, or not a number, would leave out every orbital: they are refused before
    anything else."""

    with pytest.raises(ValueError, match="`relative_cutoff` should be at least 0"):
        export_trexio(
            {"pol_A": np.zeros((2, 2))}, tmp_path / "out", relative_cutoff=cutoff
        )

    assert not (tmp_path / "out").exists()


@needs_trexio
def test_file_names_that_differ_only_in_case_are_refused(
    tmp_path, prepare_dimer, he_h2_densities
):
    """Keys whose file names differ only in case are refused before anything is
    written: a case-insensitive file system would write one file over the other."""

    matrix = he_h2_densities["ind_A"]
    with pytest.raises(ValueError, match="differ only in case"):
        export_trexio(
            {"ind_A": matrix, "IND_A": matrix}, tmp_path / "out", dimer=prepare_dimer
        )

    assert not (tmp_path / "out").exists()


def test_missing_trexio_is_explained(monkeypatch):
    """Without trexio, writing a file says how to install it."""

    monkeypatch.setitem(sys.modules, "trexio", None)  # makes the import fail

    with pytest.raises(TrexioExportError, match="pip install trexio"):
        import_trexio()


def test_export_without_trexio_is_explained(monkeypatch, prepare_dimer, tmp_path):
    """Without trexio, the export of a Psi4 dimer's densities says how to install it,
    before writing anything."""

    monkeypatch.setitem(sys.modules, "trexio", None)  # trexio is not installed
    nbf = prepare_dimer.nbf

    with pytest.raises(TrexioExportError, match="pip install trexio"):
        export_trexio(
            {"pol_A": np.zeros((nbf, nbf))}, tmp_path / "out", dimer=prepare_dimer
        )

    assert not (tmp_path / "out").exists()


# calc_densities(save_trexio=True), reusing the He-H2 components


@pytest.fixture
def cached_components(monkeypatch, prepare_dimer, he_h2_densities):
    """Makes `calc_densities` reuse the He-H2 components instead of computing them, in
    the AO basis or in the MO basis of their monomer (C^T S rho S C)."""

    orbitals = {"A": prepare_dimer.C_A, "B": prepare_dimer.C_B}
    overlap = prepare_dimer.S

    def cached(mol, monomer, orbital_basis="AO"):
        components = {}
        for component in DENSITY_COMPONENTS:
            rho = he_h2_densities[f"{component}_{monomer}"]
            if orbital_basis == "MO":
                C = orbitals[monomer]
                rho = C.T @ overlap @ rho @ overlap @ C
            components[component] = rho.copy()
        return components

    monkeypatch.setattr(densities_module, "calc_density_matrix", cached)


@needs_trexio
def test_calc_densities_saves_trexio_files(
    tmp_path, prepare_dimer, he_h2_densities, cached_components
):
    """`save_trexio` writes a file per density, and the bundle lists them."""

    rho = calc_densities(
        prepare_dimer,
        save_matrices=True,
        matrices_dir=str(tmp_path),
        save_trexio=True,
        trexio_dir=str(tmp_path / "trexio"),
    )

    names = list(density_file_names(rho, ".h5").values())
    assert sorted(path.name for path in (tmp_path / "trexio").iterdir()) == sorted(
        names
    )
    assert load_densities(tmp_path).metadata["trexio"] == {
        "files": [f"trexio/{name}" for name in names],
        "encoding": ENCODING,
    }

    data = trexio_spec.read_file(tmp_path / "trexio" / "delta_dm_total.h5")
    signs = np.where(data["mo_spin"] == 0, 1.0, -1.0)
    coefficients = data["mo_coefficient"].T
    np.testing.assert_allclose(
        (coefficients * (signs * data["mo_occupation"])) @ coefficients.T,
        2 * he_h2_densities["total"],
        rtol=0,
        atol=1e-12,
    )


@needs_trexio
def test_calc_densities_in_the_mo_basis_saves_ao_densities(
    tmp_path, prepare_dimer, he_h2_densities, cached_components
):
    """In the MO basis the files hold the monomers' densities, transformed to the AO
    basis: there is no dimer key, as for the cubes."""

    calc_densities(
        prepare_dimer, orbital_basis="MO", save_trexio=True, trexio_dir=str(tmp_path)
    )

    names = {path.name for path in tmp_path.iterdir()}
    keys = [
        f"{component}_{monomer}"
        for component in DENSITY_COMPONENTS
        for monomer in ("A", "B")
    ]
    assert names == set(density_file_names(keys, ".h5").values())
    data = trexio_spec.read_file(tmp_path / "delta_dm_disp-total_B.h5")
    signs = np.where(data["mo_spin"] == 0, 1.0, -1.0)
    coefficients = data["mo_coefficient"].T
    np.testing.assert_allclose(
        (coefficients * (signs * data["mo_occupation"])) @ coefficients.T,
        2 * he_h2_densities["Disp_B"],
        rtol=0,
        atol=1e-12,
    )


def test_calc_densities_checks_for_trexio_first(monkeypatch, prepare_dimer):
    """Without trexio, `save_trexio` fails before the calculation, not after it."""

    def calculation(*args, **kwargs):
        raise AssertionError("the densities were calculated")

    monkeypatch.setattr(densities_module, "calc_density_matrix", calculation)
    monkeypatch.setitem(sys.modules, "trexio", None)  # trexio is not installed

    with pytest.raises(TrexioExportError, match="pip install trexio"):
        calc_densities(prepare_dimer, save_trexio=True)


# export from a densities.npz bundle, also through `prop-sapt export trexio`


@pytest.fixture
def bundle(tmp_path, prepare_dimer, he_h2_densities):
    """A bundle of the He-H2 densities."""

    return save_densities(
        tmp_path / "run" / DENSITIES_FILENAME, he_h2_densities, prepare_dimer
    )


EXPORT_KEYS = ["total", "pol_A", "Disp_B"]


def _assert_same_files(first, second):
    for path_1, path_2 in zip(first, second, strict=True):
        assert path_1.name == path_2.name
        data_1, data_2 = trexio_spec.read_file(path_1), trexio_spec.read_file(path_2)
        for name in ("coord", "charge", "shell_am", "exponent", "coefficient"):
            np.testing.assert_array_equal(data_1[name], data_2[name], err_msg=name)
        np.testing.assert_allclose(
            data_1["shell_factor"], data_2["shell_factor"], rtol=1e-14, atol=0
        )
        assert list(data_1["label"]) == list(data_2["label"])
        assert data_1["description"] == data_2["description"]
        for data in (data_1, data_2):
            signs = np.where(data["mo_spin"] == 0, 1.0, -1.0)
            coefficients = data["mo_coefficient"].T
            data["density"] = (coefficients * (signs * data["mo_occupation"])) @ (
                coefficients.T
            )
        np.testing.assert_allclose(
            data_1["density"], data_2["density"], rtol=0, atol=1e-12
        )


@needs_trexio
def test_export_from_a_bundle(tmp_path, prepare_dimer, he_h2_densities, bundle):
    """A bundle, by path or read, gives the files the dimer gives: its basis set is
    rebuilt by Psi4 and its orbitals come from its monomer wavefunctions."""

    from_dimer = export_trexio(
        he_h2_densities, tmp_path / "dimer", dimer=prepare_dimer, keys=EXPORT_KEYS
    )
    from_path = export_trexio(bundle, tmp_path / "path", keys=EXPORT_KEYS)
    from_set = export_trexio(
        load_densities(bundle.parent), tmp_path / "set", keys=EXPORT_KEYS
    )

    _assert_same_files(from_dimer, from_path)
    _assert_same_files(from_dimer, from_set)


@needs_trexio
def test_cli_export_trexio(tmp_path, capsys, prepare_dimer, he_h2_densities, bundle):
    """`prop-sapt export trexio` writes the files next to the bundle by default."""

    status = main(["export", "trexio", str(bundle), "--keys", *EXPORT_KEYS])

    assert status == 0
    expected = export_trexio(
        he_h2_densities, tmp_path / "dimer", dimer=prepare_dimer, keys=EXPORT_KEYS
    )
    _assert_same_files(expected, [bundle.parent / path.name for path in expected])
    output = capsys.readouterr().out
    assert "Wrote 3 TREXIO file(s)" in output
    assert "spin Difference" in output

    status = main(
        ["export", "trexio", str(bundle.parent), "--output-dir", str(tmp_path / "out")]
    )
    assert status == 0
    assert len(list((tmp_path / "out").iterdir())) == len(he_h2_densities)


@needs_trexio
def test_cli_export_trexio_errors(tmp_path, capsys, bundle):
    assert main(["export", "trexio", str(bundle), "--keys", "polarisation"]) == 2
    assert "No density matrix 'polarisation'" in capsys.readouterr().err

    assert main(["export", "trexio", str(tmp_path / "missing.npz")]) == 2
    assert "prop-sapt: error:" in capsys.readouterr().err

    assert main(["export", "trexio", str(bundle), "--relative-cutoff", "nan"]) == 2
    assert "`relative_cutoff` should be at least 0" in capsys.readouterr().err


def test_cli_export_trexio_needs_trexio(tmp_path, capsys, monkeypatch):
    """Without trexio the command says how to install it, before reading the bundle."""

    monkeypatch.setitem(sys.modules, "trexio", None)  # trexio is not installed

    assert main(["export", "trexio", str(tmp_path / "missing.npz")]) == 2
    assert "pip install trexio" in capsys.readouterr().err
