"""Fixtures shared by the test modules."""

import psi4
import pytest
from psi4.driver.p4util import OptionsState

from prop_sapt import Dimer

from .he_h2 import HE_H2, OPTIONS
from .replay_backend import ReplayBackend


def _apply_he_h2_settings(append: bool):
    psi4.set_memory("2 GB")
    psi4.core.set_output_file("output.dat", append)
    psi4.set_options(OPTIONS)


@pytest.fixture(scope="session")
def prepare_dimer():
    """The He-H2 dimer, built once per test session."""

    _apply_he_h2_settings(append=False)

    return Dimer(HE_H2)


@pytest.fixture
def he_h2_settings():
    """Applies the Psi4 settings of `prepare_dimer`, for tests that build their own
    He-H2 dimers: the shared one is built only once, so other test modules may have
    changed the settings since."""

    _apply_he_h2_settings(append=True)


@pytest.fixture(scope="session")
def matched_psi4_dimer():
    """The He-H2 dimer with Psi4's J/K fitted in the `DF_BASIS_SAPT` basis, built once
    per test session: its SCFs, J/K builds and orbital-Hessian products all use the
    fitted integrals that `Qpq` factors, as the replay backend's do. The options it
    changes are restored afterwards."""

    _apply_he_h2_settings(append=True)
    saved = OptionsState(["SCF_TYPE"], ["DF_BASIS_SCF"])
    try:
        psi4.set_options({"scf_type": "df", "df_basis_scf": OPTIONS["DF_BASIS_SAPT"]})
        return Dimer(HE_H2)
    finally:
        saved.restore()


@pytest.fixture(scope="session")
def replay_dimer(matched_psi4_dimer):
    """A dimer on the replay backend of `matched_psi4_dimer`'s calculation."""

    return Dimer.from_backend(ReplayBackend.record(matched_psi4_dimer.backend))
