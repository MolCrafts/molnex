"""Build a standalone native case from the exact live files, including the short run."""

from __future__ import annotations

import argparse
import hashlib
import zipfile
from pathlib import Path

import numpy as np

from nonbonded.identity import digest, read
from polar_liquid import matched, timing, validation


def build(root, output, runner):
    h = matched.inputs(root)
    short = read(root / "evidence/smoke.json", matched.SMOKE)
    pilot = validation.source(root, "smoke", short["source"])
    with np.load(root / "records/geometry.npz") as coords:
        m, *_ = validation.read_trial(root, pilot, short["source"], "137", matched.MESH, coords)
    if m["status"] != short["trials"]["36"]["status"] or pilot["steps"] != 256:
        raise ValueError("Different reference trajectory")
    sample = root / "trial/smoke/137-36"
    cases = root / "trial/matched"
    main = cases / "137-36"
    files = {}
    for k, c in h["cases"].items():
        path = cases / f"{k}-36"
        for name, stamp in (c["files"] | {"system.key": h["grids"]["36"]}).items():
            if digest(path / name) != stamp or (
                name != "system.data" and digest(main / name) != stamp
            ):
                raise ValueError("Different inputs")
            if k == "137":
                files[name] = main / name
                if name != "system.in" and digest(sample / name) != stamp:
                    raise ValueError("Pilot input changed")
            elif name == "system.data":
                files[f"velocities/{k}.data"] = path / name
    if digest(root / "evidence/pressure.json") != timing.PRESSURE:
        raise ValueError("Different calibration")
    files["pilot.in"] = sample / "system.in"
    files["reference/pilot.log"] = sample / "log.lammps"
    files["reference/pressure.json"] = root / "evidence/pressure.json"
    if runner.name != "run_liquid_pilot.py":
        raise ValueError("Unexpected driver")
    files[runner.name] = runner
    files["README.md"] = Path(__file__).with_name("RUN.md")
    payload = {k: p.read_bytes() for k, p in files.items()}
    payload["SHA256SUMS"] = "".join(
        hashlib.sha256(v).hexdigest() + "  " + k + "\n" for k, v in sorted(payload.items())
    ).encode()
    with zipfile.ZipFile(output, "w") as z:
        for name, body in sorted(payload.items()):
            z.writestr(
                zipfile.ZipInfo(name, (2026, 12, 13, 21, 55, 0)),
                body,
                compress_type=zipfile.ZIP_DEFLATED,
                compresslevel=9,
            )
    with zipfile.ZipFile(output) as z:
        if (
            z.testzip()
            or set(z.namelist()) != set(payload)
            or any(z.read(k) != v for k, v in payload.items())
        ):
            raise ValueError("Failed package check")
    print(digest(output))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("runner", type=Path)
    build(**vars(p.parse_args()))
