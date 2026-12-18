"""The replay backend (`tests/replay_backend.py`), a test double of the backend contract:
its operations against Psi4's on the same fitted integrals, and the calculations of a
dimer on it, which call nothing in Psi4, and what still needs a Psi4 backend."""

import logging
import sys
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import psi4
import pytest

from prop_sapt import (
    artifacts,
    calc_densities,
    calc_property,
    calc_sapt_energy,
    density_natural_orbitals,
    densities,
    export_trexio,
    load_densities,
    runner,
)
from prop_sapt.artifacts import ArtifactError
from prop_sapt.backends.psi4_backend import Psi4Backend
from prop_sapt.log import install_handler

from .replay_backend import ReplayBackend, no_psi4_calls
from .test_trexio_export import needs_trexio

# The replay redoes J/K and the Hessian products in NumPy, Psi4 in its DF J/K objects:
# on He-H2 the J/K agree to 6e-13 and the Hessian products to 1.1e-10 (on values up to
# 16, MemDFJK in `cphf_Hx` against DiskDFJK in `compute_jk`).
JK_ATOL = 1e-11
HESSIAN_ATOL = 1e-9
# What that leaves in the results, on He-H2: 5e-13 in the induction amplitudes, 3e-15
# in the SAPT energies, 5e-14 in the properties and 4.4e-11 in the AO density matrices.
AMPLITUDES_ATOL = 1e-11
ENERGIES_ATOL = 1e-12
PROPERTIES_ATOL = 1e-12
DENSITIES_ATOL = 1e-9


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


@pytest.fixture(scope="module")
def results(matched_psi4_dimer, replay_dimer, tmp_path_factory):
    """The calculations of the Psi4 dimer and of its replay, the replay's with every
    call into Psi4 blocked: one that is made fails them all, naming the call."""

    csv = str(tmp_path_factory.mktemp("replay") / "results.csv")
    x_dipole = matched_psi4_dimer.backend.dipole_integrals()[0]

    def calculate(dimer):
        return {
            "cpscf_ra": dimer.get_cpscf_ra(),
            "cpscf_sb": dimer.get_cpscf_sb(),
            "sapt": calc_sapt_energy(dimer, results=False, response="both"),
            "dipole": calc_property(dimer, "dipole", response="both", results=csv),
            "matrix": calc_property(dimer, x_dipole, results=csv),
            "densities": calc_densities(dimer),
        }

    psi4_results = calculate(matched_psi4_dimer)
    with no_psi4_calls():
        replay_results = calculate(replay_dimer)

    return psi4_results, replay_results


@pytest.mark.parametrize("amplitudes", ["cpscf_ra", "cpscf_sb"])
def test_induction_amplitudes_match_psi4(results, amplitudes):
    psi4_results, replay_results = results

    np.testing.assert_allclose(
        replay_results[amplitudes],
        psi4_results[amplitudes],
        rtol=0,
        atol=AMPLITUDES_ATOL,
    )


def test_sapt_energies_match_psi4(results):
    """All terms, coupled and uncoupled."""

    psi4_results, replay_results = results

    pd.testing.assert_series_equal(
        replay_results["sapt"], psi4_results["sapt"], rtol=0, atol=ENERGIES_ATOL
    )


@pytest.mark.parametrize("prop", ["dipole", "matrix"])
def test_properties_match_psi4(results, prop):
    """The induced dipole, and a property of an AO matrix (its x component)."""

    psi4_results, replay_results = results

    pd.testing.assert_frame_equal(
        replay_results[prop], psi4_results[prop], rtol=0, atol=PROPERTIES_ATOL
    )


def test_densities_match_psi4(results):
    psi4_results, replay_results = results

    assert replay_results["densities"].keys() == psi4_results["densities"].keys()
    for key, density in replay_results["densities"].items():
        np.testing.assert_allclose(
            density,
            psi4_results["densities"][key],
            rtol=0,
            atol=DENSITIES_ATOL,
            err_msg=key,
        )


def test_no_psi4_calls_blocks_psi4():
    """The guard of the calculations above blocks Psi4's functions and classes,
    `print_out` included, takes the Psi4 backend's log handler off the `prop_sapt`
    logger, so that a record goes nowhere near Psi4, and gives all back afterwards."""

    logger = logging.getLogger("prop_sapt")
    install_handler(Psi4Backend.log_handler())
    handlers = list(logger.handlers)
    get_option = psi4.core.get_global_option
    with no_psi4_calls():
        with pytest.raises(AssertionError, match="called psi4.core.get_global_option"):
            psi4.core.get_global_option("BASIS")
        with pytest.raises(AssertionError, match="called psi4.core.Matrix"):
            psi4.core.Matrix(2, 2)
        with pytest.raises(AssertionError, match="called psi4.energy"):
            psi4.energy("scf")
        with pytest.raises(AssertionError, match="called psi4.core.print_out"):
            psi4.core.print_out("")
        logger.info("not into Psi4's output file")

    assert psi4.core.get_global_option is get_option
    assert logger.handlers == handlers


def test_record_rejects_rks():
    with pytest.raises(ValueError, match="replays RHF calculations, not RKS"):
        ReplayBackend.record(SimpleNamespace(reference="RKS"))


def test_no_cpscf_jk_objects(replay_dimer):
    """The replay has no CPSCF J/K types: the `cpscf_type` option must stay None."""

    reference = replay_dimer.backend.monomers["A"]
    vector = np.zeros((reference.ndocc, reference.nmo - reference.ndocc))
    with pytest.raises(ValueError, match="no CPSCF J/K objects"):
        replay_dimer.backend.orbital_hessian_product("A", [vector], cpscf_jk=object())

    for cpscf_type in ["DIRECT", "DF"]:
        with pytest.raises(NotImplementedError, match="ReplayBackend has no CPSCF J/K"):
            with replay_dimer.use_cpscf_type(cpscf_type):
                pass
    assert replay_dimer._cpscf_key is None


# The Psi4-only extras: each raises this error for a dimer or a bundle of another
# backend, before any work.
PSI4_ONLY = "needs the psi4 backend, but this one is replay"


@pytest.fixture
def zero_densities(replay_dimer, monkeypatch):
    """`calc_densities` with the density matrices stubbed out as zeros, to reach its
    saving paths at no cost."""

    nbf = replay_dimer.nbf
    monkeypatch.setattr(
        densities,
        "calc_density_matrix",
        lambda dimer, monomer, orbital_basis: {"pol": np.zeros((nbf, nbf))},
    )

    return {key: np.zeros((nbf, nbf)) for key in ["pol_A", "pol_B", "pol"]}


def test_bundles_of_the_replay_backend(
    replay_dimer, matched_psi4_dimer, zero_densities, tmp_path
):
    """A replay dimer saves bundles without calling Psi4: they record the replay backend
    and the fingerprint of the recorded basis set, and hold no wavefunctions. They load
    without any backend, and check against dimers of the replay backend only."""

    with no_psi4_calls():
        path = artifacts.save_densities(
            tmp_path / "densities.npz", zero_densities, replay_dimer
        )
        densities = load_densities(path, replay_dimer)

    metadata = densities.metadata
    assert densities.backend == "replay"
    assert metadata["backend"] == {"name": "replay", "version": None}
    assert metadata["ao_order"] == "replay"
    assert metadata["basis"] == matched_psi4_dimer.backend.basis_fingerprint()
    assert metadata["wavefunctions"] == []
    for key, matrix in zero_densities.items():
        np.testing.assert_array_equal(densities.matrices[key], matrix)

    with pytest.raises(
        ArtifactError,
        match="written with the replay backend, but the dimer's backend is psi4",
    ):
        densities.check(dimer=matched_psi4_dimer)
    with pytest.raises(KeyError, match="No wavefunction of monomer 'A'"):
        densities.wavefunction_data("A")
    with pytest.raises(
        NotImplementedError, match="needs the psi4 backend, but this one is replay"
    ):
        densities.wavefunction("A")


def test_calc_densities_saves_a_replay_bundle(replay_dimer, zero_densities, tmp_path):
    with no_psi4_calls():
        calc_densities(replay_dimer, save_matrices=True, matrices_dir=str(tmp_path))

    densities = load_densities(tmp_path, replay_dimer)
    assert densities.backend == "replay"
    assert list(densities.matrices) == list(zero_densities)


@pytest.fixture
def no_densities(monkeypatch):
    """`calc_densities` failing if it calculates any density matrix."""

    def calculate(dimer, monomer, orbital_basis):
        raise AssertionError("calculated a density matrix")

    monkeypatch.setattr(densities, "calc_density_matrix", calculate)


@pytest.mark.parametrize(
    "settings",
    [
        {"save_matrices": True, "matrix_format": "npy"},
        pytest.param({"save_trexio": True}, marks=needs_trexio),
    ],
    ids=["npy", "trexio"],
)
def test_psi4_only_outputs_fail_before_the_calculation(
    replay_dimer, no_densities, tmp_path, settings
):
    """The deprecated .npy files come with Psi4's wavefunction files, and the TREXIO
    files take Psi4's basis set."""

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)  # matrix_format="npy"
        with pytest.raises(NotImplementedError, match=PSI4_ONLY):
            calc_densities(
                replay_dimer,
                matrices_dir=str(tmp_path),
                trexio_dir=str(tmp_path),
                **settings,
            )

    assert list(tmp_path.iterdir()) == []


def test_calc_densities_needs_psi4_before_trexio(
    replay_dimer, no_densities, tmp_path, monkeypatch
):
    """Without trexio, `save_trexio` with a dimer of another backend says that the
    export needs Psi4, not to install trexio first."""

    monkeypatch.setitem(sys.modules, "trexio", None)  # trexio is not installed

    with pytest.raises(NotImplementedError, match="TREXIO export " + PSI4_ONLY):
        calc_densities(replay_dimer, save_trexio=True, trexio_dir=str(tmp_path))

    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "attribute, value, error, message",
    [
        ("name", None, NotImplementedError, "ReplayBackend has no `name`"),
        (
            "_basis_fingerprint",
            None,
            NotImplementedError,
            "ReplayBackend has no `basis_fingerprint`",
        ),
        (
            "_basis_fingerprint",
            {"nbf": np.int64(1), "sha256": "0"},
            TypeError,
            r"basis_fingerprint\(\)\['nbf'\] cannot be stored",
        ),
    ],
    ids=["no-name", "no-fingerprint", "numpy-nbf"],
)
def test_a_backend_that_cannot_save_fails_before_the_calculation(
    replay_dimer, no_densities, monkeypatch, tmp_path, attribute, value, error, message
):
    """Whether the backend can save the bundle is checked before the calculation, which
    would otherwise be lost: the bundle is written first, the cubes after it."""

    monkeypatch.setattr(replay_dimer.backend, attribute, value)

    with pytest.raises(error, match=message):
        calc_densities(
            replay_dimer,
            save_matrices=True,
            matrices_dir=str(tmp_path / "matrices"),
            save_cubes=True,
            cubes_dir=str(tmp_path / "cubes"),
        )

    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "settings",
    [{"cubes": True, "fchk": False}, {"cubes": False, "fchk": True}],
    ids=["cubes", "fchk"],
)
def test_runner_monomer_references_need_psi4(replay_dimer, tmp_path, settings):
    """The runner's monomer cubes and .fchk files are of the Psi4 wavefunctions."""

    config = SimpleNamespace(method_tag="hf", reference="RHF")
    with pytest.raises(
        NotImplementedError, match="The monomer references " + PSI4_ONLY
    ):
        runner._task_monomer_references(replay_dimer, config, tmp_path, settings)


@pytest.fixture
def replay_bundle(replay_dimer, zero_densities, tmp_path):
    """A bundle of zero densities of the replay dimer."""

    return load_densities(
        artifacts.save_densities(
            tmp_path / "densities.npz", zero_densities, replay_dimer
        )
    )


@needs_trexio
def test_trexio_export_needs_psi4(
    replay_dimer, zero_densities, replay_bundle, tmp_path
):
    """The TREXIO files take Psi4's basis set, of the dimer or rebuilt from the bundle."""

    for densities, dimer in [(zero_densities, replay_dimer), (replay_bundle, None)]:
        with pytest.raises(NotImplementedError, match="TREXIO export " + PSI4_ONLY):
            export_trexio(densities, tmp_path / "trexio", dimer=dimer)

    assert not (tmp_path / "trexio").exists()


def test_trexio_export_needs_psi4_before_trexio(
    replay_dimer, zero_densities, replay_bundle, tmp_path, monkeypatch
):
    """Without trexio, a dimer or a bundle of another backend is told that the export
    needs Psi4, not to install trexio first."""

    monkeypatch.setitem(sys.modules, "trexio", None)  # trexio is not installed

    for densities, dimer in [
        (zero_densities, replay_dimer),
        (replay_bundle, None),
        (replay_bundle.path, None),
    ]:
        with pytest.raises(NotImplementedError, match="TREXIO export " + PSI4_ONLY):
            export_trexio(densities, tmp_path / "trexio", dimer=dimer)

    assert not (tmp_path / "trexio").exists()


def test_natural_orbitals_of_a_bundle_need_psi4(
    replay_dimer, zero_densities, replay_bundle
):
    """A bundle's orbitals are read from Psi4's wavefunction data; with the dimer, the
    replay backend's own orbitals give the natural orbitals."""

    with pytest.raises(NotImplementedError, match="Natural orbitals of a bundle"):
        density_natural_orbitals(replay_bundle)

    orbitals = density_natural_orbitals(zero_densities, replay_dimer)
    assert set(orbitals) == set(zero_densities)
