"""Assemble the small optional readout and the two checked native examples."""

from __future__ import annotations

import argparse
import shutil
import tempfile
import zipfile
from pathlib import Path

from bond_harmonics import apply, attach, export, inputs
from torsion_scan import common as c

PERIODIC = "b3193d8c6d1883c18372ac523c01d7f0aa77d1b31ed19982d7139a74d20f1d96"
SCORE = "593cef75c2cbda2b2f8ea6f5f155d57db54652ccf9d5c2b670a200004dbe8a86"
PREDICTIONS = "78d9358998ed641beb25f1c7b3b9ab99291348bc80f547baf682c7784c3e6138"


def build(root, existing, staged, work, output):
    here = Path(__file__).resolve().parent
    repo = here.parents[2]
    checks = repo / "interface/tests/general_ff"
    inputs.verify(root)
    methods = set()
    for fit in (True, False):
        _, rows = inputs.bundle(existing, staged, work, fit)
        for name, r in rows.items():
            p = r["params"]
            apply.check_host(p["templates"][name], p["harmonic"][name]["dihedrals"])
            methods.add(name)
    c.require(len(methods) == 7, "Expected seven tested host graphs")
    pred = c.read(root / "evidence/predictions.json", PREDICTIONS)
    m = c.read(root / "records/periodic.json", PERIODIC)
    data = c.read(root / "records/scores.json", SCORE)
    run = c.read(output.parent / "box2/status.json", m["run"])
    c.require(
        data["predictions"] == m["predictions"] == run["predictions"] == PREDICTIONS
        and pred["head"] == export.FIT
        and pred["export"] == c.digest(export.__file__)
        and run["driver"] == c.digest(checks / "native_bond_box.py")
        and run["attach"] == c.digest(attach.__file__),
        "Wrong native release",
    )
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "addon"
        stage.mkdir()

        def put(p, rel, h=None):
            target = stage / rel
            target.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(p, target)
            c.require(c.digest(target) == (h or c.digest(p)), "Input changed")

        put(repo / "LICENSE", "LICENSE")
        put(checks / "run_with_molpy.py", "run_with_molpy.py")
        put(here / "ADDON.md", "README.md")
        put(root / "records/fit.json", "fit.json", export.FIT)
        for k in ("apply", "attach", "head", "export", "inputs"):
            put(here / (k + ".py"), f"src/bond_harmonics/{k}.py")
        for k in ("intra_scale/plan.py", "torsion_scan/common.py"):
            put(here.parent / k, "src/" + k)
        for k, h in (("scores", SCORE), ("periodic", PERIODIC)):
            put(root / "records" / (k + ".json"), f"evidence/{k}.json", h)
        put(root / "evidence/spec.md", "evidence/spec.md", inputs.SPEC)
        put(output.parent / "box2/status.json", "evidence/native.json", m["run"])
        for mode in ("quick", "full"):
            case = run["cases"][mode]
            folder = output.parent / "box2" / mode
            src = folder / "input"
            doc = c.read(src / "inference.json", case["input"])
            deck = c.read(src / "deck.json", doc["deck"])
            files = dict(
                deck["files"],
                **{
                    "parameters.json": deck["parameters"],
                    "charges.tsv": deck["charges"],
                    "deck.json": doc["deck"],
                    "request.json": doc["request"],
                    "inference.json": case["input"],
                },
            )
            c.require(
                set(deck["files"]) == attach.FILES and case["steps"] == 256 and case["frames"] == 9,
                "Bad native run",
            )
            for k, h in files.items():
                put(src / k, f"examples/{mode}/{k}", h)
            for k in ("log.lammps", "frames.dump"):
                put(folder / "engine" / k, f"reference/{mode}/{k}", case["outputs"][k])
        hashes = {
            p.relative_to(stage).as_posix(): c.digest(p)
            for p in sorted(stage.rglob("*"))
            if p.is_file()
        }
        (stage / "SHA256SUMS").write_text("".join(f"{v}  {k}\n" for k, v in hashes.items()))
        with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
            for k in (*hashes, "SHA256SUMS"):
                z.writestr(
                    zipfile.ZipInfo(k, date_time=(2026, 12, 15, 0, 0, 0)),
                    (stage / k).read_bytes(),
                    compress_type=zipfile.ZIP_DEFLATED,
                    compresslevel=9,
                )
    print(sorted(methods), len(hashes), c.digest(output))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "existing", "staged", "work", "output"):
        p.add_argument(k, type=Path)
    build(**vars(p.parse_args()))
