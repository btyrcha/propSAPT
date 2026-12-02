import logging
import warnings

import numpy as np
import psi4
import pytest
from psi4.driver.p4util import OptionsState

from .he_h2 import HE_H2
from prop_sapt import Dimer, get_propsapt_options
from prop_sapt.backends.psi4_backend import jk_memory_doubles, warn_of_ecps

HE_H = """
symmetry c1
no_com
no_reorient
units bohr
0 {mult_A}
{atom_A}  0.0  0.0  0.0
--
0 {mult_B}
{atom_B}  0.0  0.0  5.0
"""


@pytest.mark.parametrize("reference", ["RHF", "RKS"])
@pytest.mark.parametrize(
    "monomers, open_shell",
    [
        ({"atom_A": "H", "mult_A": 2, "atom_B": "He", "mult_B": 1}, "A"),
        ({"atom_A": "He", "mult_A": 1, "atom_B": "H", "mult_B": 2}, "B"),
    ],
    ids=["A-doublet", "B-doublet"],
)
def test_open_shell_monomer_rejected(monomers, open_shell, reference):
    """A non-singlet monomer is rejected up front, before any SCF is run."""

    with pytest.raises(ValueError, match=f"Monomer {open_shell} has multiplicity 2"):
        Dimer(HE_H.format(**monomers), reference=reference)


@pytest.fixture
def reset_freeze_core():
    yield
    psi4.set_options({"freeze_core": "false"})
    psi4.core.revoke_global_option_changed("FREEZE_CORE")


@pytest.mark.parametrize("freeze_core", [True, -1, "POLICY"])
def test_frozen_core_rejected(reset_freeze_core, freeze_core):
    """Frozen core is rejected up front, not ignored: propSAPT is all-electron."""

    psi4.set_options({"freeze_core": freeze_core})
    with pytest.raises(ValueError, match="does not support frozen core"):
        Dimer(HE_H.format(atom_A="He", mult_A=1, atom_B="He", mult_B=1))


@pytest.mark.parametrize("freeze_core", [False, "false", 0])
def test_frozen_core_off_accepted(reset_freeze_core, freeze_core):
    """Frozen core off passes, whether Psi4 stores it as "FALSE" or "0" (`False`).

    The open-shell monomer then stops the dimer, before any SCF is run.
    """

    psi4.set_options({"freeze_core": freeze_core})
    with pytest.raises(ValueError, match="Monomer A has multiplicity 2"):
        Dimer(HE_H.format(atom_A="H", mult_A=2, atom_B="He", mult_B=1))


def test_ecps_warn(caplog):
    """A basis set with effective core potentials warns where the dimer is made, and in
    the log, once, also when the ECP is on monomer B."""

    psi4.core.set_output_file("output.dat", True)
    saved = OptionsState(["BASIS"], ["DF_BASIS_SAPT"], ["SCF_TYPE"])
    try:
        psi4.set_options(
            {
                "basis": "def2-svp",
                "df_basis_sapt": "def2-svp-ri",
                "scf_type": "df",
            }
        )
        with (
            pytest.warns(UserWarning, match=r"\(ECPs\), on Xe\.") as caught,
            caplog.at_level(logging.WARNING, logger="prop_sapt"),
        ):
            Dimer(HE_H.format(atom_A="He", mult_A=1, atom_B="Xe", mult_B=1))
    finally:
        saved.restore()

    ecp_warnings = [w for w in caught if "ECPs" in str(w.message)]
    assert [w.filename for w in ecp_warnings] == [__file__]
    assert [r.levelname for r in caplog.records if "ECPs" in r.message] == ["WARNING"]


def test_no_ecp_warning_without_ecps():
    """def2 basis sets have ECPs from Rb on: lighter atoms, and ghosts of heavy ones,
    have none."""

    psi4.core.set_output_file("output.dat", True)
    molecule = psi4.core.Molecule.from_string(
        HE_H.format(atom_A="Kr", mult_A=1, atom_B="@Xe", mult_B=1)
    )
    molecule.update_geometry()
    basisset = psi4.core.BasisSet.build(molecule, "ORBITAL", "def2-svp")

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warn_of_ecps(basisset)


def test_jk_memory_follows_psi4_memory(monkeypatch):
    """Without `memory`, the JK object gets Psi4's memory times SCF_MEM_SAFETY_FACTOR, in
    doubles (8 bytes each), as Psi4's SCF gives its own JK object."""

    monkeypatch.setattr(psi4, "get_memory", lambda: 2_000_000_000)
    factor = psi4.core.get_global_option("SCF_MEM_SAFETY_FACTOR")

    assert jk_memory_doubles() == int(2e9 * factor / 8)


def test_jk_memory_of_memory_argument_in_doubles():
    """The deprecated `memory` in GB becomes doubles: 8 GB are 1e9 doubles, not 8e9."""

    assert jk_memory_doubles(8) == 1_000_000_000


def test_memory_argument_deprecated():
    """`Dimer(memory=...)` warns before any SCF; the open-shell monomer then stops it."""

    with pytest.warns(FutureWarning, match="psi4.set_memory"):
        with pytest.raises(ValueError, match="Monomer A has multiplicity 2"):
            Dimer(HE_H.format(atom_A="H", mult_A=2, atom_B="He", mult_B=1), memory=2)


@pytest.fixture
def reset_save_jk():
    yield
    psi4.set_options({"save_jk": False})
    psi4.core.revoke_global_option_changed("SAVE_JK")


def test_dimer_keeps_jk_without_save_jk(prepare_dimer, he_h2_settings, reset_save_jk):
    """With SAVE_JK off, the dimer still keeps the monomer JK objects that CPSCF needs,
    and leaves the option off."""

    psi4.set_options({"save_jk": False})
    dimer = Dimer(HE_H2)

    assert not psi4.core.get_global_option("SAVE_JK")
    assert not psi4.core.get_option("SCF", "SAVE_JK")

    # the induction energy does not depend on how degenerate orbitals are rotated
    _, ind_A = dimer.cpscf("A", ind=True)
    _, ind_A_fixture = prepare_dimer.cpscf("A", ind=True)
    assert ind_A == pytest.approx(ind_A_fixture, abs=1e-9)


@pytest.mark.parametrize("string", ["ab", "ba", "ar", "ra", "aa"])
def test_overlap_of_empty_block(prepare_dimer, monkeypatch, string):
    """An empty occupied block gives an overlap block of the matching, empty, shape.

    No closed-shell monomer has an empty block, so one is made by hand; the case is the
    singly occupied block of a closed-shell monomer under an open-shell reference.
    """

    mol = prepare_dimer
    monkeypatch.setitem(mol.orbitals, "a", mol.orbitals["a"][:, :0])
    monkeypatch.setitem(mol.sizes, "a", 0)

    expected = tuple(mol.sizes[index] for index in string)

    assert mol.s(string).shape == expected


class CountedProducts:
    """Wraps the orbital-Hessian products of a backend, recording how many vectors each
    call gets."""

    def __init__(self, product):
        self.product = product
        self.calls = []

    def __call__(self, monomer, vectors, cpscf_jk=None):
        self.calls.append(len(vectors))
        return self.product(monomer, vectors, cpscf_jk)


def random_perturbations(mol, monomer, count):
    occ, vir = ("a", "r") if monomer == "A" else ("b", "s")
    rng = np.random.default_rng(11)
    return [rng.standard_normal((mol.sizes[occ], mol.sizes[vir])) for _ in range(count)]


@pytest.mark.parametrize("monomer", ["A", "B"])
def test_cpscf_batch_matches_single_solves(prepare_dimer, monomer):
    """Perturbations solved together give the amplitudes of separate solves."""

    perturbations = random_perturbations(prepare_dimer, monomer, 3)

    batch = prepare_dimer.cpscf_batch(monomer, perturbations)
    single = [prepare_dimer.cpscf(monomer, perturbation=p) for p in perturbations]

    assert len(batch) == 3
    for x_batch, x_single in zip(batch, single):
        assert x_batch.shape == x_single.shape
        np.testing.assert_allclose(x_batch, x_single, rtol=0, atol=1e-12)


@pytest.mark.parametrize("monomer", ["A", "B"])
def test_cpscf_batch_builds_products_together(prepare_dimer, monkeypatch, monomer):
    """The batch takes one Hessian-product call per iteration for all unconverged
    vectors: as many calls as its slowest vector alone, the first with every vector."""

    perturbations = random_perturbations(prepare_dimer, monomer, 3)
    backend = prepare_dimer.backend
    counted = CountedProducts(backend.orbital_hessian_product)
    monkeypatch.setattr(backend, "orbital_hessian_product", counted)

    single_calls = []
    for p in perturbations:
        counted.calls.clear()
        prepare_dimer.cpscf(monomer, perturbation=p)
        single_calls.append(len(counted.calls))

    counted.calls.clear()
    prepare_dimer.cpscf_batch(monomer, perturbations)

    assert counted.calls[0] == 3
    assert len(counted.calls) == max(single_calls)


def test_cpscf_batch_of_nothing(prepare_dimer):
    assert prepare_dimer.cpscf_batch("A", []) == []


def test_cpscf_rejects_unknown_monomer(prepare_dimer):
    with pytest.raises(ValueError, match="not a valid monomer for CPSCF"):
        prepare_dimer.cpscf_batch("C", [])


@pytest.mark.parametrize("monomer", ["A", "B"])
def test_cpscf_amplitudes_solve_their_equations(prepare_dimer, monomer):
    """The amplitudes t of a perturbation omega solve H t = -omega, with H the orbital
    Hessian, to the convergence threshold (with room for the difference between the
    solver's updated residual and the recomputed one)."""

    perturbations = random_perturbations(prepare_dimer, monomer, 2)

    amplitudes = prepare_dimer.cpscf_batch(monomer, perturbations)
    products = prepare_dimer.orbital_hessian_product(monomer, [t.T for t in amplitudes])

    r_convergence = get_propsapt_options()["r_convergence"]
    for product, omega in zip(products, perturbations):
        residual = np.linalg.norm(product + omega) / np.linalg.norm(omega)
        assert residual < 10 * r_convergence


@pytest.mark.parametrize("monomer", ["A", "B"])
def test_orbital_hessian_symmetric_positive(prepare_dimer, monomer):
    """The orbital Hessian, the one part of a CPSCF solve that the quantum-chemistry
    code does, is symmetric and positive: u.Hv = v.Hu and v.Hv > 0."""

    u, v = random_perturbations(prepare_dimer, monomer, 2)

    Hu, Hv = prepare_dimer.orbital_hessian_product(monomer, [u, v])

    assert np.vdot(u, Hv) == pytest.approx(np.vdot(v, Hu), rel=1e-10)
    assert np.vdot(u, Hu) > 0
    assert np.vdot(v, Hv) > 0


def test_orbital_hessian_product_of_nothing(prepare_dimer):
    assert prepare_dimer.orbital_hessian_product("A", []) == []


class RecordedJK:
    """Wraps the J/K builds of a backend, recording the pairs of each call."""

    def __init__(self, compute_jk):
        self.compute_jk = compute_jk
        self.calls = []

    def __call__(self, lefts, rights):
        self.calls.append([(Cl.shape[1], Cr.shape[1]) for Cl, Cr in zip(lefts, rights)])
        return self.compute_jk(lefts, rights)


def test_compute_jk_fills_in_empty_pairs(prepare_dimer, monkeypatch):
    """A pair with no columns on a side gets zero matrices without reaching the backend;
    the other pairs keep their places."""

    mol = prepare_dimer
    recorded = RecordedJK(mol.backend.compute_jk)
    monkeypatch.setattr(mol.backend, "compute_jk", recorded)
    empty = mol.Co_A[:, :0]

    J, K = mol.compute_jk([mol.Co_A, empty, mol.Co_B], [mol.Co_A, mol.Co_B, mol.Co_B])

    assert recorded.calls == [[(mol.ndocc_A, mol.ndocc_A), (mol.ndocc_B, mol.ndocc_B)]]
    np.testing.assert_allclose(J[0], mol.J_A, rtol=0, atol=1e-12)
    np.testing.assert_allclose(K[2], mol.K_B, rtol=0, atol=1e-12)
    assert not J[1].any() and not K[1].any()
    assert J[1].shape == (mol.nbf, mol.nbf)


def test_compute_jk_of_empty_pairs_only(prepare_dimer, monkeypatch):
    mol = prepare_dimer
    recorded = RecordedJK(mol.backend.compute_jk)
    monkeypatch.setattr(mol.backend, "compute_jk", recorded)
    empty = mol.Co_A[:, :0]

    J, K = mol.compute_jk(empty, mol.Co_B)

    assert recorded.calls == []
    assert J.shape == K.shape == (mol.nbf, mol.nbf)
    assert not J.any() and not K.any()


@pytest.mark.parametrize("side", ["left", "right"])
def test_compute_jk_folds_in_the_tensor(prepare_dimer, side):
    """D = C_left M C_right^T, whichever side M is folded into (the one with fewer
    columns): J and K are those of D itself, given to the backend as D I^T."""

    mol = prepare_dimer
    M = np.random.default_rng(5).standard_normal((mol.ndocc_A, mol.nvirt_A))
    if side == "left":
        Cl, Cr = mol.Co_A, mol.Cv_A
    else:
        Cl, Cr, M = mol.Cv_A, mol.Co_A, M.T
    assert (Cl.shape[1] < Cr.shape[1]) == (side == "left")

    J, K = mol.compute_jk(Cl, Cr, tensor=M)
    (J_ref,), (K_ref,) = mol.backend.compute_jk([Cl @ M @ Cr.T], [np.eye(mol.nbf)])

    np.testing.assert_allclose(J, J_ref, rtol=0, atol=1e-12)
    np.testing.assert_allclose(K, K_ref, rtol=0, atol=1e-12)
    # K tells D from its transpose
    assert np.abs(K - K.T).max() > 1e-3


def test_cpscf_rejects_wrong_shape(prepare_dimer):
    with pytest.raises(ValueError, match="right-hand side of shape"):
        prepare_dimer.cpscf_batch("A", [np.ones((2, 2))])


def test_basisset_is_the_dimers(prepare_dimer):
    """The dimer's basis set is the one it was built with, not the one the `BASIS`
    option names now: cubes, point evaluation and fragment operators use it."""

    saved_options = psi4.p4util.OptionsState(["BASIS"])
    try:
        psi4.set_options({"basis": "cc-pvdz"})
        assert prepare_dimer.get_psi4_basisset().nbf() == prepare_dimer.nbf
        wavefunction = prepare_dimer.get_psi4_wavefunction()
        assert wavefunction.basisset().nbf() == prepare_dimer.nbf
        assert prepare_dimer.basis.nbf == prepare_dimer.nbf
    finally:
        saved_options.restore()


def test_basis_is_the_backends(prepare_dimer):
    """The basis the analysis methods use is the backend's, in the AO order of the
    dimer's matrices."""

    assert prepare_dimer.basis is prepare_dimer.backend.basis
    np.testing.assert_allclose(
        prepare_dimer.basis.overlap(), prepare_dimer.S, rtol=0, atol=1e-14
    )
