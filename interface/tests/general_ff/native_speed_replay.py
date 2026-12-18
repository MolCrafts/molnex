"""Replay the selected 48 inputs as distributed, without the original working tree."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

from native_water_mpi import LMP, MPX
from nonbonded.identity import digest, read
from rank_speed import audit, comparison


def run(root, lmp, mpx):
    prefix = mpx.parent.resolve().parent
    if digest(lmp) != LMP or digest(mpx) != MPX:
        raise ValueError("Unexpected MPI binary")
    report = read(root / "evidence/time2.json", comparison.ROUNDS[1])
    runs = read(root / "evidence/inputs.json", report["index"])
    checked = []
    for key, row in runs["records"].items():
        t = row["trial"]
        if t["seed"] != 137 or t["ranks"] != 4 or t["config"] != report["choice"][t["mode"]]:
            continue
        folder = root / key
        if any(digest(folder / f) != h for f, h in row["inputs"].items()):
            raise ValueError("Changed input")
        if (folder / "frames.dump").exists():
            raise FileExistsError(folder)
        env = dict(
            PATH=f"{prefix}/bin:/usr/bin:/bin",
            HOME=str(folder.resolve()),
            LD_LIBRARY_PATH=f"{lmp.parent}:{prefix}/lib",
            OMP_NUM_THREADS="1",
        )
        subprocess.run(
            [mpx, "-n", "4", lmp, "-in", "system.in", "-screen", "none"],
            cwd=folder,
            env=env,
            check=True,
            timeout=300,
        )
        x, _, _ = audit.readout(folder, t)
        if len(x) != 5 or digest(folder / "frames.dump") != row["dump"]:
            raise ValueError("Different trajectory")
        checked.append(t["mode"])
        print(key, len(x), flush=True)
    if set(checked) != set(report["choice"]):
        raise ValueError("Incomplete replay")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "lmp", "mpx"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
