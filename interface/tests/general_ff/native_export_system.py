"""Launch the kit examples unchanged from isolated, native-only directories."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import subprocess
import tempfile
from pathlib import Path


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def run(path, engine, libs):
    info = json.loads((path / "export.json").read_bytes())
    source = path / "native"
    actual = {p.relative_to(source).as_posix(): digest(p) for p in source.rglob("*") if p.is_file()}
    if actual != info["native"]:
        raise ValueError("Unmatched export")
    inherited = info["scope"] == "inherited system"
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        shutil.copytree(source, work, dirs_exist_ok=True)
        env = dict(PATH="/usr/bin:/bin", HOME=str(work), OMP_NUM_THREADS="1")
        if libs:
            env["LD_LIBRARY_PATH"] = libs
        p = subprocess.run(
            [engine, "-in", "system.in", "-screen", "none"],
            cwd=work,
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
        )
        log = work / "log.lammps"
        text = log.read_text() if log.exists() else ""
        warnings = [v.strip() for v in text.splitlines() if "WARNING:" in v]
        if (
            p.returncode
            or "ERROR:" in text
            or not text.startswith("LAMMPS (22 Jul 2025 - Update 4)")
            or any(
                not (
                    inherited
                    and "No fixes with time integration" in w
                    and (work / "system.in").read_text().strip().endswith("run 0")
                )
                for w in warnings
            )
        ):
            raise ValueError((path, warnings, (text + p.stderr)[-490:]))
        lines = text.splitlines()
        (pos,) = [
            i
            for i, t in enumerate(lines)
            if t.split()[:2] == ["Step", "Atoms" if inherited else "PotEng"]
        ]
        steps = 1 if inherited or info["variant"] == "spherical" else 6
        terms = [list(map(float, line.split())) for line in lines[pos + 1 : pos + 1 + steps]]
        if (
            len(terms) != steps
            or [v[0] for v in terms] != list(range(steps))
            or not all(math.isfinite(x) for v in terms for x in v)
            or inherited
            and terms[0][1] != 7800
        ):
            raise ValueError("Unexpected run length, energy or atom count")
        for k, d in actual.items():
            if digest(work / k) != d:
                raise ValueError("Engine modified an input")
        return dict(inputs=actual, header=lines[pos].split(), thermo=terms, warnings=warnings)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("root", "engine", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--library-path", default="")
    p.add_argument(
        "--medium", action="store_true", help="Replay the 11 self-contained Medium examples"
    )
    args = p.parse_args()
    medium = {
        "effective",
        "point",
        "cloud",
        "compact",
        "dipole",
        "quadrupole",
        "neutral",
        "response",
        "water-point",
        "water-cloud",
        "water-fixed",
    }
    if args.medium and (
        digest(args.engine.resolve())
        != "e7f9f0675b63d0ec9014ce93f8ae90f3794df40c8c9ffac26bae06601f9e69af"
        or digest(args.engine.resolve().with_name("liblammps.so"))
        != "561f7f126f3d059ac83d395a9a1f9bcb5e86fdb9bca05fd911295aa67dfed4da"
    ):
        raise ValueError("Unrecognized reference LAMMPS build")
    result = {}
    for d in sorted(args.root.iterdir()):
        if d.is_dir() and (d / "export.json").is_file():
            if args.medium and d.name not in medium:
                item = json.loads((d / "export.json").read_bytes())
                if item["variant"] == "charge_table" and set(item["native"]) == {"charges.in"}:
                    continue
                raise ValueError("Unexpected Medium run directory")
            result[d.name] = run(d, args.engine.resolve(), args.library_path)
            print(
                d.name, len(result[d.name]["thermo"]), len(result[d.name]["warnings"]), flush=True
            )
    if args.medium and set(result) != medium:
        raise ValueError("Expected all 11 Medium engine examples")
    if not args.medium and len(result) != 12:
        raise ValueError("Expected all 12 kit examples")
    args.out.write_text(
        json.dumps(dict(engine=digest(args.engine), results=result), indent=2, allow_nan=False)
        + "\n"
    )
