"""The immutable parameter and panel choices, checked before new benchmark evaluations."""

from __future__ import annotations

from nonbonded.identity import digest, read
from nonbonded.selection import choose

LOCK = "23ac97f436c787bf3e07e46b0bde11fc116f24e27087e5aaec6f1e2d917932b4"
OUT = "875bf236b0a42301628d5f8ab8eda662a646125e6c82ed3646ecd35d1640bbd2"
HISTORY = "cbf5a9e05179f96a4f8e6d19207f7db51b0457279b966ef7e66f8241adb2a5f5"
REPLAY = "5b79eceebaeaeea4c572bf46cf9a2b0a0c43879b3f6f50f346dabadd4640ef1a"
EXTERNAL = "c2c405e6c37f2ef03a0e5a439de3e1321739a73628bcd9d6f1323a992c61558d"


def require(root):
    if (
        digest(root / "evidence/freeze.md") != LOCK
        or digest(root / "results/selected.json") != OUT
        or digest(root / "results/history.json") != HISTORY
        or read(root / "results/replay.json", REPLAY)["selection"] != OUT
    ):
        raise ValueError("No sealed selection")
    result = choose(root)
    if (result["static"]["step"], result["mutual"]["step"]) != (3584, 3328):
        raise ValueError("Unexpected selection steps")
    return result
