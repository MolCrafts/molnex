"""Shared file formats for the offline compiler, renderers and validation tools."""

from __future__ import annotations

import hashlib
import json
import tempfile
from contextlib import contextmanager
from pathlib import Path

ELEMENTS = (1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53)


def require(ok, why: str) -> None:
    if not ok:
        raise ValueError(why)


def numbers(value, shape):
    import numpy as np

    a = np.asarray(value)
    require(
        a.dtype.kind in "iuf" and a.shape == shape and np.isfinite(a).all(),
        "Expected finite coefficients of the indicated shape",
    )
    return a


def digest(path: str | Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def unique(pairs: list[tuple]) -> dict:
    """Do not silently discard duplicate template names or repeated fields."""
    result = dict(pairs)
    require(len(result) == len(pairs), "Duplicate JSON key")
    return result


def _nonfinite(value):
    raise ValueError(f"Unexpected JSON value {value}")


def decode(raw):
    return json.loads(raw, object_pairs_hook=unique, parse_constant=_nonfinite)


def encode(data) -> bytes:
    """Use the exact table serialization used by the research release."""
    return (
        json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode()


def read(path: str | Path, stamp: str | None = None):
    """Verify and parse the same bytes, even if the file changes on disk."""
    raw = Path(path).read_bytes()
    if stamp is not None:
        require(hashlib.sha256(raw).hexdigest() == stamp, f"Changed {path}")
    return decode(raw)


def load(path: str | Path):
    return read(path)


@contextmanager
def publish(target: Path):
    """Build an output tree on the destination filesystem, then publish it together."""

    def unoccupied():
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"Output already exists at {target}")

    unoccupied()
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".molnex-", dir=target.parent) as temp:
        root = Path(temp) / "result"
        yield root
        unoccupied()
        root.rename(target)
