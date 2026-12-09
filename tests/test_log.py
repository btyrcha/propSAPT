"""The `prop_sapt` logger, and the Psi4 backend's handler writing into Psi4's output
file."""

import importlib
import logging
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import psi4
import pytest

import prop_sapt.log
from prop_sapt import (
    Dimer,
    calc_densities,
    calc_density_matrix,
    calc_property,
    calc_sapt_energy,
    finite_field_sapt,
)
from prop_sapt.backends.psi4_backend import Psi4Backend, Psi4OutputHandler
from prop_sapt.log import install_handler
from prop_sapt.properties import calc_induced_dipole

from .replay_backend import ReplayBackend
from .test_cpscf_solver import DenseHessian, right_hand_sides, solve


@pytest.fixture
def output_file(tmp_path):
    """Psi4's output file for one test; returns a function reading it. The test session's
    `output.dat` is reopened in append mode afterwards, as `conftest.py` opens it."""

    path = tmp_path / "output.dat"
    psi4.core.set_output_file(str(path), False)

    def read() -> str:
        psi4.core.flush_outfile()
        return path.read_text()

    yield read

    psi4.core.set_output_file("output.dat", True)


@pytest.fixture
def psi4_output(output_file):
    """`output_file`, with the Psi4 backend's handler on the `prop_sapt` logger, as
    after any Psi4 calculation."""

    install_handler(Psi4Backend.log_handler())
    return output_file


@pytest.fixture
def without_psi4_handler(monkeypatch):
    """The `prop_sapt` logger without the Psi4 backend's handler for one test, as in a
    session with no Psi4 calculation yet; its handlers are given back afterwards."""

    logger = logging.getLogger("prop_sapt")
    monkeypatch.setattr(
        logger, "handlers", [h for h in logger.handlers if h not in _handlers()]
    )
    return logger


@pytest.fixture
def prop_sapt_handlers(monkeypatch):
    """The `prop_sapt` logger, whose handlers are given back after the test."""

    logger = logging.getLogger("prop_sapt")
    monkeypatch.setattr(logger, "handlers", list(logger.handlers))
    return logger


@pytest.fixture
def prop_sapt_level():
    """Restores the level of the `prop_sapt` logger after a test."""

    logger = logging.getLogger("prop_sapt")
    level = logger.level
    yield logger
    logger.setLevel(level)


def _handlers():
    """The Psi4 backend's handlers on the `prop_sapt` logger."""

    return [
        handler
        for handler in logging.getLogger("prop_sapt").handlers
        if getattr(handler, "_prop_sapt_output", None) == "psi4"
    ]


def _kinds() -> list[str]:
    """The kinds of the backends' handlers on the `prop_sapt` logger."""

    return [
        handler._prop_sapt_output
        for handler in logging.getLogger("prop_sapt").handlers
        if hasattr(handler, "_prop_sapt_output")
    ]


def test_module_records_go_to_the_psi4_output_file(psi4_output):
    """A record of a module logger lands in Psi4's output file, one line per message."""

    logging.getLogger("prop_sapt.cpscf_solver").info("solver message")
    logging.getLogger("prop_sapt").info("first line\nsecond line")

    assert psi4_output().endswith("solver message\nfirst line\nsecond line\n")


def test_warnings_carry_their_level(psi4_output):
    logging.getLogger("prop_sapt.checks").warning("not symmetric")

    assert psi4_output().endswith("Warning: not symmetric\n")


def test_level_quiets_the_output(psi4_output, prop_sapt_level):
    prop_sapt_level.setLevel(logging.WARNING)
    logging.getLogger("prop_sapt.densities").info("quiet")
    logging.getLogger("prop_sapt.densities").warning("loud")

    text = psi4_output()
    assert "quiet" not in text
    assert text.endswith("Warning: loud\n")


def test_info_is_logged_by_default():
    assert logging.getLogger("prop_sapt").getEffectiveLevel() == logging.INFO


def test_a_handler_is_installed_once(psi4_output):
    """`install_handler` adds one handler of each kind, also when a reload of the
    handler's module has made its class again, and a reload of `prop_sapt.log` keeps
    the handlers and the level."""

    assert len(_handlers()) == 1

    install_handler(Psi4Backend.log_handler())
    remade = type(
        "Psi4OutputHandler", (logging.Handler,), {"_prop_sapt_output": "psi4"}
    )
    install_handler(remade())
    importlib.reload(prop_sapt.log)

    assert len(_handlers()) == 1
    assert logging.getLogger("prop_sapt").getEffectiveLevel() == logging.INFO
    logging.getLogger("prop_sapt").info("once")
    assert psi4_output().count("once") == 1


def test_one_backends_handler_at_a_time(prop_sapt_handlers):
    """A backend's handler takes the place of another backend's, and None (a backend
    without one) takes them off; other handlers, e.g. the user's, stay. A handler that
    does not name its kind is given its class's name."""

    users = logging.NullHandler()
    prop_sapt_handlers.addHandler(users)
    install_handler(Psi4Backend.log_handler())

    other = logging.NullHandler()
    other._prop_sapt_output = "other"
    install_handler(other)
    assert _kinds() == ["other"]

    install_handler(None)
    assert _kinds() == []

    install_handler(logging.StreamHandler())
    install_handler(logging.StreamHandler())
    assert _kinds() == ["logging.StreamHandler"]

    assert users in prop_sapt_handlers.handlers


#: Imports the package in a Python of its own, and fails if the `prop_sapt` logger has
#: any handler.
IMPORT_ONLY = """
import logging
import prop_sapt

handlers = logging.getLogger("prop_sapt").handlers
assert prop_sapt.log.logger.level == logging.INFO
assert handlers == [], handlers
"""


def test_importing_the_package_installs_no_handler():
    """Where the records go is the backend's choice, made when a calculation starts:
    importing propSAPT sends them nowhere."""

    package_parent = str(Path(prop_sapt.__file__).parent.parent)
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [package_parent] + [p for p in [env.get("PYTHONPATH")] if p]
    )
    result = subprocess.run(
        [sys.executable, "-c", IMPORT_ONLY], capture_output=True, text=True, env=env
    )

    assert result.returncode == 0, result.stderr


def test_dimer_sends_its_first_records_to_psi4(without_psi4_handler, output_file):
    """`Dimer` installs the Psi4 backend's handler before it logs anything, so that its
    first lines are in Psi4's output file, also when building it fails."""

    with pytest.raises(ValueError, match="Found 1 fragments"):
        Dimer("He 0.0 0.0 0.0")

    assert len(_handlers()) == 1
    assert "Initializing Dimer object..." in output_file()


def test_finite_field_sends_its_records_to_psi4(without_psi4_handler, output_file):
    """The finite field calculations are Psi4's: they install its handler first."""

    with pytest.raises(ValueError):
        finite_field_sapt("He 0 0 0\n--\nHe 0 0 3", prop="no such property")

    assert len(_handlers()) == 1
    assert "FINITE FIELD SAPT PROPERTY CALCULATIONS" in output_file()


class _LoggingReplay(ReplayBackend):
    """A replay backend with a handler of its own."""

    @classmethod
    def log_handler(cls):
        handler = logging.NullHandler()
        handler._prop_sapt_output = "replay"
        return handler


def test_the_handler_follows_the_dimers_backend(prop_sapt_handlers, matched_psi4_dimer):
    """After a Psi4 calculation, a dimer of another backend takes Psi4's handler off
    and installs its backend's, if any; a calculation on the Psi4 dimer puts Psi4's
    back."""

    install_handler(Psi4Backend.log_handler())

    Dimer.from_backend(ReplayBackend.record(matched_psi4_dimer.backend))
    assert _kinds() == []

    Dimer.from_backend(_LoggingReplay.record(matched_psi4_dimer.backend))
    assert _kinds() == ["replay"]

    with pytest.raises(ValueError, match="not implemented"):
        calc_property(matched_psi4_dimer, "no such property")
    assert _kinds() == ["psi4"]


class _Installed(Exception):
    """Raised by the backend of `_probe` when its handler is asked for."""


def _probe():
    """Stands for a dimer whose backend raises `_Installed` for its handler."""

    def log_handler():
        raise _Installed

    return SimpleNamespace(backend=SimpleNamespace(log_handler=log_handler))


@pytest.mark.parametrize(
    "calculation",
    [
        calc_sapt_energy,
        calc_property,
        calc_induced_dipole,
        calc_densities,
        calc_density_matrix,
        Dimer.make_cube,
    ],
)
def test_calculations_install_the_dimers_handler_first(calculation):
    with pytest.raises(_Installed):
        calculation(_probe())


def _solver_records(caplog):
    return [
        record for record in caplog.records if record.name == "prop_sapt.cpscf_solver"
    ]


def test_cpscf_progress_is_logged(caplog):
    """The CPSCF table is made of INFO records of the `prop_sapt.cpscf_solver` logger,
    which reach `caplog` by propagation, each without blank lines around it."""

    with caplog.at_level(logging.INFO, logger="prop_sapt"):
        solve(DenseHessian(), right_hand_sides(2))

    records = _solver_records(caplog)
    messages = [record.getMessage() for record in records]
    assert "CPSCF: preconditioned conjugate gradient" in messages[0]
    assert {record.levelno for record in records} == {logging.INFO}
    assert not [m for m in messages if m.startswith("\n") or m.endswith("\n")]


def test_unconverged_solve_logs_a_warning(caplog):
    with (
        pytest.warns(RuntimeWarning),
        caplog.at_level(logging.INFO, logger="prop_sapt"),
    ):
        solve(DenseHessian(), right_hand_sides(2), maxiter=2)

    warned = [r for r in _solver_records(caplog) if r.levelno == logging.WARNING]
    assert len(warned) == 1
    assert "did not converge" in warned[0].getMessage()


def _calls(pattern: str) -> list[str]:
    """The `path:line` of every line of the package's modules containing `pattern`."""

    root = Path(prop_sapt.log.__file__).parent
    found = []
    for path in sorted(root.rglob("*.py")):
        for number, line in enumerate(path.read_text().splitlines(), start=1):
            if pattern in line:
                found.append(f"{path.relative_to(root).as_posix()}:{number}")
    return found


def test_only_the_psi4_backend_writes_to_psi4_output():
    """The modules log instead of calling `psi4.core.print_out`, which only the Psi4
    backend's handler calls, so a backend other than Psi4 needs only another handler.
    The `print_out` methods of Psi4 objects (in `cubes` and `forces`) are not counted.
    """

    calls = _calls("psi4.core.print_out(")
    assert [call.split(":")[0] for call in calls] == ["backends/psi4_backend.py"]


def test_the_psi4_handler_is_the_backends():
    assert isinstance(Psi4Backend.log_handler(), Psi4OutputHandler)


def test_psi4_scratch_cleaned_only_by_the_backend():
    """Psi4's scratch files are cleaned by the Psi4 backend, at the end of jobs
    (`clean_scratch`), not before raising an error."""

    files = [call.split(":")[0] for call in _calls("psi4.core.clean()")]
    assert files == ["backends/psi4_backend.py"]
    assert len(_calls(".clean_scratch()")) == 3
