"""Program and MolPy identities for transfer PBE0 labels.

Frozen labels predate the MolPy implementation. Keep their original calculator
identity. A replay uses the same geometry and panel hash, and records both the
new calculator and the extension that computed its nuclear potential.
"""

from pathlib import Path

ARCHIVED = "c96f86f2f084f8273259e9a7219563746984cae154edc65ef2cfb83a46b82954"
MOLPY = "4a51bf2d41fdf9fb1a3404296092a2c52bf3164ea20b1930cfb589823f0b3049"
EXTENSION = "2a69b87256bd529c036e0c17ded4a6d2a960ba0ad9427aa0ec81415ea1703750"


def writer(qm):
    """Check the live calculator before scheduling a new signed calculation."""
    if qm.digest(Path(qm.__file__)) != MOLPY or qm.runtime() != EXTENSION:
        raise ValueError("Different PBE0 program or MolPy extension")
    return MOLPY


def calculator(ref, expected=None):
    """Read one recorded identity, enforcing any enclosing catalog's identity."""
    source = str(ref["calculator"])
    if expected is not None and source != expected:
        raise ValueError("PBE0 label disagrees with its catalog")
    if source == ARCHIVED and "molpy_sha256" not in ref:
        return source
    if source == MOLPY and str(ref.get("molpy_sha256")) == EXTENSION:
        return source
    raise ValueError("Unregistered PBE0 program or MolPy extension")


def check_replay(ref, planned):
    """Allow a new calculation on a frozen input, never the reverse.

    Input plans and output catalogs serve different purposes. Callers check
    the exact plan hash in each result. A sealed output catalog still requires
    the exact file hashes and producer used for that run.
    """
    actual = calculator(ref)
    if actual != planned and (planned, actual) != (ARCHIVED, MOLPY):
        raise ValueError("PBE0 result does not match the registered input plan")
