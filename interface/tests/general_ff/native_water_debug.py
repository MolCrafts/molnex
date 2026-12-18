"""Reproduce a native library termination on a separate diagnostic copy. No production output."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def launch(a):
    start = time.monotonic()
    mpi = a.mpx.resolve().parent.parent
    meta = json.loads((a.src / "status.json").read_bytes())
    assert not meta["pass_native"] and meta["exit"] == 6 and meta["trial"]["steps"] == 65536
    assert set(a.cores) <= os.sched_getaffinity(0) and len(set(a.cores)) == len(a.cores)
    assert sha(a.mpx) == meta["native"][2] and sha(mpi / "lib/libmpi.so.12") == meta["native"][3]
    assert sha(a.binary) == a.token
    a.dest.mkdir(parents=True)
    for k, v in meta["inputs"].items():
        dst = a.dest / k
        shutil.copyfile(a.src / k, dst)
        assert sha(dst) == v
    code = a.dest / "system.in"
    text = code.read_text()
    assert text.endswith("run 65536\n")
    code.write_text(text.removesuffix("run 65536\n") + f"run {a.steps}\n")
    opts = dict(
        PATH=f"{mpi}/bin:/usr/bin:/bin",
        HOME=str(a.dest),
        OMP_NUM_THREADS="1",
        LD_LIBRARY_PATH=f"{a.binary.parent}:{mpi}/lib",
        ASAN_OPTIONS=f"detect_leaks=0:halt_on_error=1:log_path={a.dest}/asan",
    )
    cmd = [str(a.mpx), "-launcher", "fork", "-bind-to", "none"]
    for j, core in enumerate(a.cores):
        if j:
            cmd.append(":")
        cmd.extend(
            [
                "-n",
                "1",
                "/usr/bin/taskset",
                "-c",
                str(core),
                str(a.binary),
                "-in",
                "system.in",
                "-screen",
                "none",
            ]
        )
    payload = dict(
        source=sha(a.src / "status.json"),
        program=sha(Path(__file__)),
        executable=a.token,
        command=cmd,
        schedule=sha(code),
        steps=a.steps,
        diagnostic=True,
    )
    (a.dest / "debug.json").write_text(json.dumps(payload) + "\n")
    with (a.dest / "stdout").open("xb") as out, (a.dest / "stderr").open("xb") as err:
        p = subprocess.run(cmd, cwd=a.dest, env=opts, stdout=out, stderr=err)
    report = dict(
        exit=p.returncode,
        elapsed=time.monotonic() - start,
        files={f.name: sha(f) for f in a.dest.iterdir() if f.is_file()},
    )
    (a.dest / "exit.json").write_text(json.dumps(report) + "\n")
    print(a.dest, p.returncode, report["elapsed"])
    raise SystemExit(p.returncode)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("src", "dest", "binary", "mpx"):
        p.add_argument(k, type=Path)
    p.add_argument("token")
    p.add_argument("steps", type=int, choices=(0, 16, 64, 256, 1024, 4096, 8192, 16384, 65536))
    p.add_argument("cores", nargs="+", type=int)
    launch(p.parse_args())
