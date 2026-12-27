"""Count calls inside a locally launched LAMMPS binary for the water-dimer fixtures."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def profile(folder, gdb, lmp, library_path, tools, *, rank_zero_only=False):
    script = Path(__file__).with_name("amoeba_calls.gdb")
    result = {}
    hashes = {
        row["label"]: row["hash"]
        for row in json.loads((folder / "catalogue.json").read_text())["cases"]
    }
    for rank in range(1 if rank_zero_only else 3):
        for on in (0, 1):
            mode = f"r{rank}-p{on}"
            label = f"water2/{mode}/base"
            source = folder / label
            if sha(source / "manifest.json") != hashes[label]:
                raise ValueError("Input manifest changed")
            book = json.loads((source / "manifest.json").read_text())
            with tempfile.TemporaryDirectory() as tmp:
                work = Path(tmp)
                for name in book["engine_files"]:
                    if name not in ("system.data", "system.in", "system.prm", "system.key"):
                        raise ValueError("Unexpected dependency")
                    if sha(source / name) != book["files"][name]:
                        raise ValueError("Input changed")
                    shutil.copyfile(source / name, work / name)
                env = dict(PATH="/usr/bin:/bin", HOME=tmp, OMP_NUM_THREADS="1")
                if library_path:
                    env["LD_LIBRARY_PATH"] = library_path
                cmd = [gdb, "-batch", "-nx", "-iex", "set auto-load off"]
                if tools:
                    env["PYTHONHOME"] = str(tools)
                    cmd.extend(["-data-directory", tools / "share/gdb"])
                proc = subprocess.run(
                    [*cmd, "-x", script, lmp],
                    env=env,
                    cwd=work,
                    capture_output=True,
                    timeout=90,
                    text=True,
                )
                out = proc.stdout
                if proc.returncode or "exited normally" not in out:
                    raise ValueError((out + proc.stderr)[-900:])
                matches = re.findall(r"^AMOEBA calls (\d+) (\d+) (\d+)$", out, re.M)
                if len(matches) != 1:
                    raise ValueError("Missing profile")
                counts = list(map(int, matches[0]))
                if counts != [6 if rank or on else 0, 6 * on, 6 * on]:
                    raise ValueError((mode, counts))
                result[mode] = dict(counts=counts, input=hashes[label], status="normal")
                print(mode, counts, flush=True)
    return dict(
        order=["multipole", "induce", "polar"],
        results=result,
        engine=sha(lmp),
        profiler=sha(gdb),
        script=sha(script),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("folder", "gdb", "lmp", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--library-path")
    p.add_argument("--rank-zero-only", action="store_true", help="Check a monopole-only catalogue")
    p.add_argument("--tools", type=Path, help="Optional unpacked debugger usr directory")
    args = p.parse_args()
    result = profile(
        args.folder,
        args.gdb.resolve(),
        args.lmp.resolve(),
        args.library_path,
        args.tools,
        rank_zero_only=args.rank_zero_only,
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
