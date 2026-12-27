"""Standalone LAMMPS example from the actual 34 input and completed pilot."""

from __future__ import annotations

import argparse
import hashlib
import zipfile
from pathlib import Path

from liquid_check import system
from liquid_check.structure import CHECK
from nonbonded.identity import digest, read


def build(root, output):
    cert = read(root / "evidence/check.json", CHECK)
    log = read(root / "records/trial.json", cert["results"])
    h = system.reference(root, log["decks"])
    if not cert["passed"]:
        raise ValueError("No preflight")
    trial = "spline-pilot"
    main = "spline-137"
    paths = {
        k: root / "simulation" / main / k for k in ("system.in", "system.table", "system.data")
    }
    for k, f in paths.items():
        if digest(f) != h["cases"][main]["files"][k]:
            raise ValueError("Live deck mismatch")
        if k != "system.in" and digest(f) != h["cases"][trial]["files"][k]:
            raise ValueError("Trial used different input")
    paths["pilot.in"] = root / "trial" / trial / "system.in"
    paths["reference/pilot.log"] = root / "trial" / trial / "log.lammps"
    if (
        digest(paths["pilot.in"]) != h["cases"][trial]["files"]["system.in"]
        or digest(paths["reference/pilot.log"]) != log["details"][trial]["files"]["log.lammps"]
    ):
        raise ValueError("Pilot mismatch")
    paths["README.md"] = Path(__file__).with_name("RUN.md")
    paths["reference/charges.tsv"] = root / "decks" / main / "charges.tsv"
    files = {k: f.read_bytes() for k, f in paths.items()}
    files["SHA256SUMS"] = "".join(
        hashlib.sha256(v).hexdigest() + "  " + k + "\n" for k, v in sorted(files.items())
    ).encode()
    with zipfile.ZipFile(output, "w") as out:
        for k, v in sorted(files.items()):
            out.writestr(
                zipfile.ZipInfo(k, (2026, 12, 13, 20, 44, 0)),
                v,
                compress_type=zipfile.ZIP_DEFLATED,
                compresslevel=9,
            )
    with zipfile.ZipFile(output) as check:
        if check.testzip() or any(check.read(k) != v for k, v in files.items()):
            raise ValueError("Incomplete package")
    print(digest(output))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    build(**vars(p.parse_args()))
