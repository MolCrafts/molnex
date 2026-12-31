"""Run the three fixed point-charge tables with two independent MD engines."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

DATA = "cdcaf93bdfa76672e071ba9a0cb28f53789ccaf0e8f93e9f9d6f036360108160"
DECK = {
    "system.data": DATA,
    "system.in": "7da023d11d495a631a40e979d498302058dfa41f4f4e50dfe4fce5393251575f",
    "system.in.settings": "58329bfb5e3fc0dc561e4ae6e22d3168a06c8e55e6f902a379c482b3d2e88ea6",
}
PROGRAMS = {
    "run_inside_molpy.py": "074f3e70c1f2474c309bc5234aafb3c299d716e5cf45d7335469f5547fa50de8",
    "compare.py": "5e186d75a270298bc751705f1463c05e26abaae92749e63215be6a15b2c93242",
}
BINARY = "e7f9f0675b63d0ec9014ce93f8ae90f3794df40c8c9ffac26bae06601f9e69af"
LIBRARY = "561f7f126f3d059ac83d395a9a1f9bcb5e86fdb9bca05fd911295aa67dfed4da"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(folder, *cmd):
    return subprocess.run(list(cmd), cwd=folder, check=True, timeout=300, capture_output=False)


def verify(kit, session, base, binary, out):
    if (
        sha(binary) != BINARY
        or sha(binary.parent / "liblammps.so") != LIBRARY
        or any(sha(base / "inputs" / k) != v for k, v in DECK.items())
        or any(sha(base / k) != v for k, v in PROGRAMS.items())
    ):
        raise ValueError("Base deck, engine or MD program changed")
    for name in ("OMP_NUM_THREADS", "RAYON_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "1"
    out.mkdir()
    records = {}
    py = [sys.executable, "-S", "-u"]
    for name in ("R1", "physical", "24A"):
        src = session / name
        check = json.loads((src / "check.json").read_bytes())
        if (
            check["model"] != name
            or check["inputs"] != sha(kit / "requests/box-charges.json")
            or any(sha(src / "isolated" / k) != h for k, h in check["outputs"].items())
        ):
            raise ValueError(("Wrong charge table", name))
        job = out / name
        inp = job / "inputs"
        inp.mkdir(parents=True)
        for target in ("system.in", "system.in.settings"):
            shutil.copyfile(base / "inputs" / target, inp / target)
        run(
            job,
            *py,
            kit / "src/bind_charges.py",
            src / "isolated",
            base / "inputs/system.data",
            kit / "examples/types.json",
            inp / "system.data",
        )
        stamp = sha(inp / "system.data")
        template = (base / "run_inside_molpy.py").read_text()
        if template.count(DATA) != 1:
            raise ValueError("Unexpected input declaration")
        code = template.replace(DATA, stamp).replace(
            "flexible R1 system", f"flexible {name} system"
        )
        (job / "run_inside_molpy.py").write_text(code)
        shutil.copyfile(base / "compare.py", job / "compare.py")
        shutil.copytree(inp, job / "lammps")
        run(job / "lammps", binary, "-in", "system.in", "-screen", "none")
        for step in ("0", "64"):
            run(job, *py, "run_inside_molpy.py", "inputs", "mp" + step, "--steps", step)
        run(job, *py, "compare.py", "lammps", "mp0", "mp64", "comparison.json")
        r = json.loads((job / "comparison.json").read_bytes())
        records[name] = dict(
            data=stamp,
            driver=sha(job / "run_inside_molpy.py"),
            check=sha(src / "check.json"),
            report=r,
            outputs={
                p: sha(job / p)
                for p in (
                    "lammps/log.lammps",
                    "lammps/states.dump",
                    "mp0/summary.json",
                    "mp0/state.npy",
                    "mp64/summary.json",
                    "mp64/state.npy",
                    "comparison.json",
                )
            },
        )
        print(name, "passed", flush=True)
    target = out / "index.json"
    target.write_text(
        json.dumps(
            dict(
                source=sha(Path(__file__)),
                inputs=DECK,
                engine=BINARY,
                library=LIBRARY,
                drivers=PROGRAMS,
                records=records,
            ),
            sort_keys=True,
            allow_nan=False,
        )
        + "\n"
    )
    print(sha(target))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("kit", "session", "base", "binary", "out"):
        p.add_argument(k, type=Path)
    verify(**{k: v.resolve() for k, v in vars(p.parse_args()).items()})
