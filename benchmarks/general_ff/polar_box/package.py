"""Distribute plain periodic PME inputs separately from the optional compiler."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from medium.bundle import Bundle
from native_release import package
from nonbonded.identity import digest, read
from polar_box import audit, export, pins

LOCAL = Path(__file__).resolve().parent


def bundle(root, r1, native):
    b = Bundle()
    b.add("LICENSE", LOCAL.parents[2] / "LICENSE")
    b.add("README.md", LOCAL / ("NATIVE.md" if native else "README.md"))
    b.add("proof/spec.md", root / "evidence/spec.md", export.SPEC)
    b.add("proof/mesh.md", root / "evidence/mesh.md", audit.CRITERIA)
    b.add("proof/pilots.json", root / "records/pilot-pilot5.json", audit.CALIBRATION)
    physical_inputs = {}
    for version, stamp in pins.PROOFS.items():
        d = root / "cases" / version / "check"
        report = read(d / "direct.json", stamp)
        if (
            report["version"] != version
            or not report["passed"]
            or report["exporter"] != digest(Path(export.__file__))
            or report["criteria"] != audit.CRITERIA
            or report["calibration"] != audit.CALIBRATION
            or any(not c["passed"] for c in report["cases"].values())
        ):
            raise ValueError(f"Unverified version {version}")
        b.add(f"proof/{version}.json", d / "direct.json", stamp)
        for name in ("water", "mix"):
            src = d / name
            proof = report["cases"][name]
            info = read(src / "inference.json", proof["deck"])
            deck = read(src / "deck.json", info["deck"])
            if (
                set(deck["files"]) != set(export.FILES)
                or info["signed"] != export.weights.SEALED[version]
                or digest(src / "direct.npz") != proof["archive"]
            ):
                raise ValueError("Unverified table")
            if name in physical_inputs and physical_inputs[name] != info["request"]:
                raise ValueError("Inputs differ")
            physical_inputs[name] = info["request"]
            if native:
                prefix = f"{version}/{name}/"
                for k, v in deck["files"].items():
                    b.add(prefix + k, src / k, v)
                b.add(prefix + "deck.json", src / "deck.json", info["deck"])
                b.add(prefix + "inference.json", src / "inference.json", proof["deck"])
                record = dict(proof, deck=info["deck"], inference=proof["deck"])
                b.add(
                    prefix + "report.json",
                    json.dumps(record, sort_keys=True, indent=2, allow_nan=False).encode() + b"\n",
                )
                b.add(prefix + "parameters.json", src / "parameters.json", deck["parameters"])
                b.add(prefix + "charges.tsv", src / "charges.tsv", deck["charges"])
                b.add(prefix + "reference.log", src / "direct.log", proof["log"])
                b.add(prefix + "molpy.log", src / "mp/log.lammps", proof["mp_log"])
                b.add(prefix + "request.json", src / "request.json", info["request"])
            elif f"requests/{name}.json" not in b.items:
                b.add(f"requests/{name}.json", src / "request.json", info["request"])
    if not pins.PROOFS:
        raise ValueError("No verified periodic arm")
    if native:
        return b
    b.add("NATIVE.md", LOCAL / "NATIVE.md")
    b.add(
        "polar.py",
        (package.LOCAL / "standalone.py")
        .read_bytes()
        .replace(b"native_release.export", b"polar_box.export"),
    )
    refs = {s[66:]: s[:64] for s in (r1 / "SHA256SUMS").read_text().splitlines()}
    for stem in package.R1:
        name = f"src/{stem}.py"
        b.add(name, r1 / name, refs[name])
    programs = package.NEW | package.EXTRA | {"polar_box": ("export", "pins")}
    for mod, files in programs.items():
        for item in files:
            n = f"{mod}/{item}.py"
            b.add("src/" + n, LOCAL.parent / n)
    return b


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "r1", "out"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    for native, name in ((True, "lammps"), (False, "compiler")):
        bundle(a.root, a.r1, native).write(a.out / f"general-ff-37-{name}.zip")
