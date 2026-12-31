"""Validated rigid periodic multipoles. Keep the parameterizer out of the MD package."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from medium.bundle import Bundle
from nonbonded.identity import digest, read
from rank_box import audit, export, fixtures, standalone

LOCAL = Path(__file__).resolve().parent
PROOFS = {
    "proof1": "d64875a40e0528c2fd4b9dd4223ced9b92680bfbd733827b645cf80b16e36cad",
    "proofFFT": "1f6a2c4f49957b7dd5f5352838e1a4532d51c8b48cd918872e5c3ccfd42db348",
    "confirm1": "621fb26b0bf35b4addc85319940506af8594d9bd4350bc9a5023fbf254a5d88b",
}
NATIVE = "4fbd8648320cb55fefbd98ccbc8f858b43590ce90ee9c7140354bde27676b97c"
PILOT = "d8519bd1b19408309105fa71bc33023dfee2d1354459dde0f60549a3a433170e"


def build(root, parent, previous, output):
    if digest(parent / "SHA256SUMS") != standalone.PARENT:
        raise ValueError("Changed parent")
    compiler, native = Bundle(), Bundle()
    observations, idx = audit.coverage(root, "test1", "direct2", NATIVE)
    for kit in (native, compiler):
        kit.add("LICENSE", LOCAL.parents[2] / "LICENSE")
        kit.add("RESULTS.md", LOCAL / "RESULTS.md")
        kit.add("proof/spec.md", root / "evidence/spec.md", export.SPEC)
        kit.add("proof/mesh.md", root / "evidence/mesh.md", audit.LOCK)
        for file, stamp in PROOFS.items():
            path = root / "evidence" / (file + ".json")
            proof = read(path, stamp)
            if (
                proof["program"] != digest(Path(audit.__file__))
                or proof["spec"] != export.SPEC
                or not all(t["passed"] for t in proof["records"].values())
                or proof["frames"] != (10 if file == "proof1" else 100)
            ):
                raise ValueError("Unevaluated build")
            kit.add("proof/" + file + ".json", path, stamp)
        kit.add("proof/cases.json", root / "cases/test1/index.json", audit.TEST)
        kit.add("proof/direct.json", root / "records/direct2/index.json", NATIVE)
        kit.add("proof/pilot.json", root / "records/fftw1/index.json", PILOT)
        final = read(root / "evidence/confirm1.json", PROOFS["confirm1"])
        if final["source"] != NATIVE or set(final["compare"]) != {"fftw2", "molpy2"}:
            raise ValueError("Missing cross checks")
        for method, sha in final["compare"].items():
            audit.coverage(root, "test1", method, sha)
            kit.add("proof/" + method + ".json", root / "records" / method / "index.json", sha)
    native.add("README.md", LOCAL / "NATIVE.md")
    native.add(
        "run_with_molpy.py",
        LOCAL.parents[2] / "interface/tests/general_ff/run_with_molpy.py",
        observations["wrapper"],
    )
    compiler.add("README.md", LOCAL / "README.md")
    compiler.add("NATIVE.md", LOCAL / "NATIVE.md")
    compiler.add("box.py", LOCAL / "standalone.py")
    for mod in (export, export.cell, export.cell.pins):
        file = Path(mod.__file__)
        compiler.add(
            "src/" + mod.__name__.replace(".", "/") + ".py", file, idx["modules"].get(mod.__name__)
        )
    for mod in (export.selection, export.finite, export.frames, export.periodic):
        path = parent / "src" / (mod.__name__.replace(".", "/") + ".py")
        if digest(path) != idx["modules"][mod.__name__]:
            raise ValueError("Different released dependency")
    for label, sha in idx["cases"].items():
        src = root / "cases/test1" / label
        meta = read(src / "inference.json", sha)
        deck, params, x = audit.inputs(root / "cases/test1", label, sha, previous, False)
        run = observations["records"][label]
        rec = final["records"][label]
        if (
            not rec["comparison"]["molpy2"]["identical_dump"]
            or rec["frames"] != 1 + deck["steps"] // deck["save_every"]
        ):
            raise ValueError("Missing reproducibility evidence")
        compiler.add("requests/" + label + ".json", src / "request.json", meta["request"])
        if not label.startswith(tuple(k + "-" for k in fixtures.DRY)):
            continue
        files = dict(deck["files"])
        files.update(
            {
                "parameters.json": deck["parameters"],
                "request.json": meta["request"],
                "inference.json": sha,
                "deck.json": meta["deck"],
                "charges.tsv": deck["charges"],
            }
        )
        for k, h in files.items():
            native.add(label + "/" + k, src / k, h)
        native.add(
            label + "/reference.log", root / "records/direct2" / label / "log.lammps", run["log"]
        )
        data = dict(deck=meta["deck"], log=run["log"], trajectory=run["dump"])
        native.add(label + "/report.json", (json.dumps(data, sort_keys=True) + "\n").encode())
    for kit, suffix in ((native, "lammps"), (compiler, "compiler")):
        kit.write(output / f"general-ff-44-{suffix}.zip")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "parent", "previous", "output"):
        p.add_argument(k, type=Path)
    build(**vars(p.parse_args()))
