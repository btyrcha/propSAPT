"""The `prop_sapt` logger, and where its records go.

Every module of the package logs through `logging.getLogger(__name__)`, a child of the
`prop_sapt` logger, which logs INFO and above unless its level was set before the
package was imported. Where the records go is the backend's choice: each backend may
supply a handler (`prop_sapt.backends.Backend.log_handler`), which `install_handler`
adds when a calculation with that backend starts. Psi4's
(`prop_sapt.backends.psi4_backend.Psi4OutputHandler`) writes them into Psi4's output
file, like propSAPT's output always has; it is installed by `Dimer`, by `Psi4Backend`,
by `finite_field_sapt` and by the runner's Psi4 setup. Before that, the records follow
Python's logging defaults (warnings and errors on stderr).

The standard `logging` calls quiet or redirect them, e.g.
`logging.getLogger("prop_sapt").setLevel(logging.WARNING)` keeps only the warnings, and
`logging.getLogger("prop_sapt.cpscf_solver")` is the logger of the CPSCF iterations.
"""

import logging

logger = logging.getLogger("prop_sapt")

# names the kind of a backend's handler, e.g. "psi4", so that it is added once
_HANDLER_KEY = "_prop_sapt_output"


def install_handler(handler: logging.Handler | None) -> None:
    """
    Send the `prop_sapt` records also to `handler`, unless a handler of its kind (its
    class attribute ``_prop_sapt_output``, e.g. "psi4") is there already, also from
    before a reload of its module.

    Args:
        handler (logging.Handler | None): A backend's handler, see
            `prop_sapt.backends.Backend.log_handler`; None does nothing.
    """

    if handler is None:
        return

    key = getattr(handler, _HANDLER_KEY, None)
    if key is not None and any(
        getattr(installed, _HANDLER_KEY, None) == key for installed in logger.handlers
    ):
        return

    logger.addHandler(handler)


if logger.level == logging.NOTSET:
    logger.setLevel(logging.INFO)
