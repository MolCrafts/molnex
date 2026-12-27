"""Byte-for-byte prefix and thermo checks for the interrupted third water box."""

from __future__ import annotations

import argparse
from pathlib import Path

from nonbonded.identity import digest, read, save
from polar_liquid import recovery

PLAN = "30fea94f910bd1767f3317549a784a1e33f7ab6ce8d51ca13987b00c531e3a12"
BEFORE = "f035efac4c85d881794f4182d1c7c4b4be3c7f1d1646ac36c34a621419e49cb9"
OTHER = "b871bd1154704268eaab266be52c0ed6838c9fac29a8ace9895a6c5033ae1d34"


def review(root):
    folder = root / "evidence"
    archived = root / "interrupted-2321"
    listing = folder / "interrupted-2321.sha"
    verified = read(folder / "identical.json", OTHER)
    if (
        digest(listing) != BEFORE
        or digest(folder / "last-seed.md") != PLAN
        or digest(Path(recovery.__file__)) != verified["program"]
        or "137-36" in verified["cases"]
    ):
        raise ValueError("Replay plan mismatch")
    for line in listing.read_text().splitlines():
        key, file = line.split("  ", 1)
        if digest(archived / file) != key:
            raise ValueError("Old file changed")
    result = recovery.check(archived / "137-36", root / "trial/matched/137-36", 7168)
    print(result)
    print(
        save(
            folder / "replay-seed.json",
            dict(
                program=digest(Path(__file__)),
                others=OTHER,
                plan=PLAN,
                before=BEFORE,
                result=result,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    review(p.parse_args().root)
