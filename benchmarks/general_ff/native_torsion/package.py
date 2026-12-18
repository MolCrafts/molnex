"""Assemble the exact flexible native cases, trajectories and independent export extension."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from fixed_fit.contract import require
from native_torsion import audit, contract, export, fixtures
from nonbonded.identity import digest, read, save
from rank_delivery.stage import archive

HERE = Path(__file__).resolve().parent


def check(a):
    doc = read(a.root / "records/trajectories.json", a.stamp)
    require(
        len(a.stamp) == 64
        and doc["spec"] == export.SPEC
        and doc["analysis"] == digest(Path(audit.__file__))
        and doc["reader"] == digest(Path(audit.reader.__file__))
        and doc["prior"] == digest(Path(audit.prior.__file__))
        and doc["program"] == contract.sources(a.driver)
        and doc["limits"] == contract.LIMITS
        and doc["engine"] == contract.SERIAL
        and doc["gaff2"] == fixtures.stars.GAFF2
        and doc["refinement"] == audit.prior.refinement(doc["cases"])
        and not doc["failed"]
        and all(r["passed"] for r in doc["refinement"].values()),
        "Invalid MD proof",
    )
    common = dict(root=a.root, driver=a.driver)
    sources, control = audit.verify(
        argparse.Namespace(**common, permit=doc["permit"], trials=[a.md], hashes=doc["sources"])
    )
    points, _ = audit.verify(
        argparse.Namespace(
            **common, permit=None, trials=[a.strict, a.quick], hashes=control["sources"]
        )
    )
    require(
        control["selected"] == doc["selected"]
        and len(doc["selected"]) == len(contract.TAGS)
        and len(sources) == 22
        and len(points) == 88
        and set(doc["cases"]) == set(sources)
        and len(doc["refinement"]) == 2 * len(fixtures.ORGANIC),
        "Require every combination",
    )
    return doc, control, sources, points


def stage(a):
    doc, control, sources, points = check(a)
    kit = a.dest
    kit.mkdir()
    for name in ("src/native_flexible", "evidence", "requests", "native"):
        (kit / name).mkdir(parents=True)
    for k in ("export", "harmonic", "axes_native"):
        shutil.copyfile(
            HERE.parent / "native_flexible" / (k + ".py"), kit / "src/native_flexible" / (k + ".py")
        )
    (kit / "src/native_torsion").mkdir()
    for k in ("export.py", "topology.py"):
        shutil.copyfile(HERE / k, kit / "src/native_torsion" / k)
    for k in ("points.json", "trajectories.json"):
        shutil.copyfile(a.root / "records" / k, kit / "evidence" / k)
    shutil.copyfile(a.driver.with_name("run_with_molpy.py"), kit / "run_with_molpy.py")
    shutil.copyfile(HERE.parents[2] / "LICENSE", kit / "LICENSE")
    shutil.copyfile(HERE / "standalone.py", kit / "flex79.py")
    shutil.copyfile(HERE / "README.md", kit / "README.md")
    samples = {}
    for name in doc["selected"]:
        label = name + "-start-strict"
        path, record = points[label]
        src = path / "input"
        h = read(src / "inference.json", record["input"])
        require(
            digest(src / "request.json") == h["request"] and control["cases"][label]["passed"],
            "Unverified single point",
        )
        shutil.copyfile(src / "request.json", kit / "requests" / (name + "-point.json"))
        samples[name] = record["input"]
    tests = {}
    for label, (path, record) in sources.items():
        p, x, f, t, v, elapsed = audit.extract(label, path, record)
        row = doc["cases"][label]
        name, profile, _, mode, length = label.split("-")
        tag = f"{name}-{profile}-{length}"
        require(
            mode == doc["selected"][name + "-" + profile]
            and row["passed"]
            and not row["failed"]
            and set(row["errors"]) == set(contract.LIMITS)
            and all(row["errors"][k] < u for k, u in contract.LIMITS.items())
            and row["elapsed"] == elapsed
            and row["bond_change_A"] > 1e-4
            and row["angle_change_deg"] > 0.01
            and len(x) == len(f) == len(t) == row["frames"] == 9
            and len(v) == 2 * (len(fixtures.ORGANIC[name][1]) + 3)
            and row["proper_change_deg"] > 0.01
            and len(p["instances"]) == 4,
            "Missing physical validation",
        )
        src = path / "input"
        out = kit / "native" / tag
        shutil.copytree(src, out)
        hashes = {f.name: digest(f) for f in src.iterdir() if f.is_file()}
        shutil.copyfile(src / "request.json", kit / "requests" / (tag + ".json"))
        shutil.copyfile(path / "engine/log.lammps", out / "reference.log")
        shutil.copyfile(path / "engine/frames.dump", out / "reference.dump")
        r = dict(
            log=digest(out / "reference.log"),
            dump=digest(out / "reference.dump"),
            deck=hashes["deck.json"],
            errors=row["errors"],
            frames=row["frames"],
            elapsed=elapsed,
        )
        tests[tag] = dict(
            inputs=hashes, report=save(out / "report.json", r), label=label, quick=mode == "quick"
        )
    info = dict(
        version=export.SPEC,
        program=digest(Path(__file__)),
        native=doc["sources"],
        results=a.stamp,
        single=doc["permit"],
        engine=doc["engine"],
        measurements=dict(
            active14="permanent,penetration: 5/6, repulsion,dispersion: 1/2",
            points=len(points),
            motion=len(sources),
        ),
        cases=tests,
        points=samples,
    )
    save(kit / "index.json", info)
    result = archive(kit, a.out)
    print(len(tests), len(samples), result["bytes"], result["archive"])
    print(save(a.root / "records" / (kit.name + "-archive.json"), result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in "root driver strict quick md dest out".split():
        parser.add_argument(arg, type=Path)
    parser.add_argument("stamp")
    stage(parser.parse_args())
