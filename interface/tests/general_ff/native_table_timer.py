"""One-shot Linux timer for MolPy. No per-step code or changes to LAMMPS."""

from __future__ import annotations

import json
import resource
import subprocess
import sys
import time
from pathlib import Path

if __name__ == "__main__":
    args = sys.argv[1:]
    if (
        args[1:] != ["-in", "system.in", "-log", "log.lammps", "-screen", "none"]
        or Path(args[0]).name != "lmp"
    ):
        raise ValueError("Expected the native LAMMPS command")
    start = time.perf_counter()
    subprocess.run(args, check=True)
    elapsed = time.perf_counter() - start
    used = resource.getrusage(resource.RUSAGE_CHILDREN)
    Path("elapsed.json").write_text(
        json.dumps(
            dict(native=elapsed, rss_kib=used.ru_maxrss, user=used.ru_utime, system=used.ru_stime)
        )
        + "\n"
    )
