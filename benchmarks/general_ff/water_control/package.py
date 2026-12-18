"""Archive the exact full-length water inputs and independent 1024-step pilot evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

from liquid_check import structure, system
from nonbonded.identity import digest, read
from water_control import analysis, control


def pack(root, base, script, output):
    h, trial, old = analysis.inputs(root, base)
    original = system.reference(base, control.ORIGINAL)
    run = read(
        base / "records/trial.json", read(base / "evidence/check.json", structure.CHECK)["results"]
    )
    files = {
        "run_water_molpy.py": script.read_bytes(),
        "README.md": Path(__file__).with_name("RUN.md").read_bytes(),
    }

    def include(src, name, expected):
        if name in files or digest(src) != expected:
            raise ValueError(f"Missing proof {src}")
        files[name] = src.read_bytes()

    for mode in (*system.MODELS, *control.MODELS):
        source, book, proof = (base, original, run) if mode in system.MODELS else (root, h, trial)
        for seed in system.SEEDS:
            k = f"{mode}-{seed}"
            case = book["cases"][k].copy()
            if case["steps"] != 262144 or case["seed"] != seed or case["name"] != mode:
                raise ValueError(k)
            for f, v in case["files"].items():
                include(source / "decks" / k / f, k + "/" + f, v)
                if digest(source / "simulation" / k / f) != v:
                    raise ValueError("Trajectory used different inputs")
            if seed == 137:
                pilot = mode + "-pilot"
                c = book["cases"][pilot]
                truth = proof["details"][pilot]["files"]
                if (
                    c["steps"] != 1024
                    or c["seed"] != 137
                    or any(c["files"][f] != v for f, v in case["files"].items() if f != "system.in")
                ):
                    raise ValueError("Pilot input differs")
                include(
                    source / "trial" / pilot / "system.in", k + "/pilot.in", c["files"]["system.in"]
                )
                include(
                    source / "trial" / pilot / "log.lammps",
                    k + "/reference.log",
                    truth["log.lammps"],
                )
                case["pilot"] = dict(program=c["files"]["system.in"], outputs=truth)
            files[k + "/case.json"] = (json.dumps(case, indent=2, sort_keys=True) + "\n").encode()
    files["sources.json"] = (
        json.dumps(
            dict(
                static=control.ORIGINAL,
                controls=analysis.INPUT,
                preflight=[old["preflight"], analysis.CHECK],
                engine=trial["binary"],
                library=trial["library"],
                script=digest(script),
                package=digest(Path(__file__)),
            ),
            sort_keys=True,
            indent=2,
        )
        + "\n"
    ).encode()
    files["SHA256SUMS"] = "".join(
        hashlib.sha256(b).hexdigest() + "  " + k + "\n" for k, b in sorted(files.items())
    ).encode()
    with zipfile.ZipFile(output, "x") as z:
        for key, data in sorted(files.items()):
            z.writestr(
                zipfile.ZipInfo(key, (2026, 12, 14, 1, 55, 0)),
                data,
                compress_type=zipfile.ZIP_DEFLATED,
                compresslevel=9,
            )
    with zipfile.ZipFile(output) as z:
        if (
            z.testzip()
            or set(z.namelist()) != set(files)
            or any(z.read(k) != b for k, b in files.items())
        ):
            raise ValueError("Archive mismatch")
    print(len(files), output.stat().st_size, digest(output))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "base", "script", "output"):
        p.add_argument(key, type=Path)
    pack(**vars(p.parse_args()))
