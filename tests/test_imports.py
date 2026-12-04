"""Checks of how the package imports itself, and Psi4."""

import ast
import re
import subprocess
import sys
from pathlib import Path

import pytest

import prop_sapt

ABSOLUTE_IMPORT = re.compile(r"^\s*(?:from|import)\s+prop_sapt\b", re.MULTILINE)

#: The modules that may import Psi4: its backend, and those not yet working through the
#: backend contract (bundles, runner, configuration and finite field). The SAPT core and
#: the analysis modules are not among them.
PSI4_MODULES = {
    "artifacts.py",
    "backends/ao_basis.py",  # for type annotations only
    "backends/psi4_backend.py",
    "backends/psi4_basis.py",
    "basis_fetch.py",
    "basis_overrides.py",
    "cli.py",
    "finite_field/core.py",
    "finite_field/utils.py",
    "fragments.py",
    "molecule.py",
    "runner.py",
    "trexio_export.py",
}


def test_package_imports_itself_relatively():
    """Modules import the package relatively (`from ..molecule import Dimer`). An
    absolute import resolves to whichever `prop_sapt` is on `sys.path`, and
    `from prop_sapt import Dimer` inside the package works only while `__init__`
    happens to import `molecule` first."""

    root = Path(prop_sapt.__file__).parent
    absolute = []
    for path in sorted(root.rglob("*.py")):
        text = path.read_text()
        for match in ABSOLUTE_IMPORT.finditer(text):
            line = text.count("\n", 0, match.start()) + 1
            absolute.append(f"{path.relative_to(root)}:{line}")

    assert absolute == []


def test_term_packages_export_their_functions():
    """Every `*_terms` package re-exports the functions of its modules."""

    root = Path(prop_sapt.__file__).parent
    packages = sorted(root.glob("*_components/*_terms"))
    assert len(packages) == 3

    for package in packages:
        init = (package / "__init__.py").read_text()
        for module in sorted(package.glob("*.py")):
            if module.name == "__init__.py":
                continue
            for name in re.findall(r"^def (\w+)\(", module.read_text(), re.MULTILINE):
                assert f'"{name}"' in init, f"{package.name} does not export {name}"


def _imports_psi4(path: Path) -> bool:
    """Whether a module imports Psi4 anywhere, functions included."""

    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names = [node.module]
        else:
            continue
        if any(name.split(".")[0] == "psi4" for name in names):
            return True

    return False


def test_only_psi4_facing_modules_import_psi4():
    """The SAPT core (`helper_SAPT`, the contractions, the energy, property and density
    drivers, CPSCF) and the analysis modules do not import Psi4: their calculations
    reach Psi4 through the backend, so another backend can take its place. The list of Psi4 modules is exact:
    it shrinks as modules move onto the backend contract.

    Only imports are checked. The density driver still uses Psi4 objects of the dimer
    for some of its output: the monomer wavefunctions of the deprecated
    ``matrix_format="npy"`` (`wfnA.to_file`)."""

    root = Path(prop_sapt.__file__).parent
    importing = {
        path.relative_to(root).as_posix()
        for path in sorted(root.rglob("*.py"))
        if _imports_psi4(path)
    }

    assert sorted(importing - PSI4_MODULES) == []
    assert sorted(PSI4_MODULES - importing) == []


#: Imports a module of the package where Psi4 cannot be imported, in a Python of its own.
#: The package's `__init__`, which loads Psi4 through `Dimer`, is left out.
IMPORT_WITHOUT_PSI4 = """
import importlib, sys, types

directory, module = sys.argv[1:3]
package = types.ModuleType("prop_sapt")
package.__path__ = [directory]
sys.modules["prop_sapt"] = package
sys.modules["psi4"] = None
importlib.import_module(f"prop_sapt.{module}")
"""

#: Without Psi4, arguments that are no AO basis are of the wrong type.
WRONG_ARGUMENTS_WITHOUT_PSI4 = """
from prop_sapt.backends.ao_basis import as_ao_basis, atoms_and_basis

for call in (lambda: as_ao_basis("aug-cc-pvtz"), lambda: atoms_and_basis(None, None)):
    try:
        call()
    except TypeError:
        continue
    raise AssertionError("no TypeError")
"""


def _run_without_psi4(module: str, code: str = "") -> subprocess.CompletedProcess:
    """Imports `module` of the package, and runs `code`, without Psi4."""

    directory = Path(prop_sapt.__file__).parent
    return subprocess.run(
        [sys.executable, "-c", IMPORT_WITHOUT_PSI4 + code, str(directory), module],
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize(
    "module",
    [
        "backends",
        "log",
        "cpscf_solver",
        "helper_SAPT_DF",
        "options",
        "checks",
        "cubes",
        "evaluate",
        "forces",
        "partition",
    ],
)
def test_import_without_psi4(module):
    """The SAPT core and the analysis modules load without Psi4: neither they nor the
    modules they import need it, so another backend could replace it."""

    result = _run_without_psi4(module)

    assert result.returncode == 0, result.stderr


def test_wrong_arguments_without_psi4():
    """The analysis functions take only AO bases where Psi4 is not installed, and say
    so for anything else."""

    result = _run_without_psi4("backends.ao_basis", WRONG_ARGUMENTS_WITHOUT_PSI4)

    assert result.returncode == 0, result.stderr
