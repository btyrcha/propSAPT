"""The `prop_sapt` logger, and where its records go.

Every module of the package logs through `logging.getLogger(__name__)`, a child of the
`prop_sapt` logger, which logs INFO and above unless its level was set before the
package was imported. Where the records go is the backend's choice: each backend may
supply a handler (`prop_sapt.backends.Backend.log_handler`), which `install_handler`
puts on the logger in place of another backend's. Psi4's
(`prop_sapt.backends.psi4_backend.Psi4OutputHandler`) writes them into Psi4's output
file, like propSAPT's output always has; it is installed by `Dimer`, by `Psi4Backend`,
by `finite_field_sapt` and by the runner's Psi4 setup. `Dimer.from_backend` installs
its backend's, and the calculations on a dimer (`into_backend_output`) its dimer's
backend's, so that a Psi4 dimer used after a dimer of another backend writes into
Psi4's output again. Before any of them, and with a backend that has no handler, the
records follow Python's logging defaults (warnings and errors on stderr).

The standard `logging` calls quiet or redirect them, e.g.
`logging.getLogger("prop_sapt").setLevel(logging.WARNING)` keeps only the warnings, and
`logging.getLogger("prop_sapt.cpscf_solver")` is the logger of the CPSCF iterations.
Handlers added that way stay when the backend changes.
"""

import logging
from functools import wraps

logger = logging.getLogger("prop_sapt")

# names the kind of a backend's handler, e.g. "psi4", so that it is added once
_HANDLER_KEY = "_prop_sapt_output"


def install_handler(handler: logging.Handler | None) -> None:
    """
    Send the `prop_sapt` records to `handler`, a backend's, in place of the handler of
    another backend. A backend's handler names its kind in the class attribute
    ``_prop_sapt_output``, e.g. "psi4" (one without is given its class's name): the
    handlers of other kinds are taken off the logger, and `handler` is added unless one
    of its kind is there already, also from before a reload of its module. Handlers
    without a kind, e.g. the user's, stay.

    Args:
        handler (logging.Handler | None): A backend's handler, see
            `prop_sapt.backends.Backend.log_handler`; None, for a backend without one,
            takes the other backends' off.
    """

    key = None
    if handler is not None:
        key = getattr(handler, _HANDLER_KEY, None)
        if key is None:
            key = f"{type(handler).__module__}.{type(handler).__qualname__}"
            setattr(handler, _HANDLER_KEY, key)

    for installed in list(logger.handlers):
        kind = getattr(installed, _HANDLER_KEY, None)
        if kind is not None and kind != key:
            logger.removeHandler(installed)

    if handler is None or any(
        getattr(installed, _HANDLER_KEY, None) == key for installed in logger.handlers
    ):
        return

    logger.addHandler(handler)


def into_backend_output(func):
    """Installs the handler of the backend of the dimer, `func`'s first argument, before
    `func` runs, see `install_handler`: the records of a calculation on a dimer go where
    its backend says, also when a dimer of another backend was used in between."""

    @wraps(func)
    def wrapper(dimer, *args, **kwargs):
        backend = getattr(dimer, "backend", None)
        if backend is not None:
            install_handler(backend.log_handler())
        return func(dimer, *args, **kwargs)

    return wrapper


if logger.level == logging.NOTSET:
    logger.setLevel(logging.INFO)
