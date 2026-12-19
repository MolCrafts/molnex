"""Stage the independent 74 extension, raw LAMMPS inputs and validation evidence."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from extended_box import approve, audit, export, fixtures, reference
from fixed_fit.contract import require
from nonbonded.identity import digest, read, save
from rank_delivery.stage import archive

HERE = Path(__file__).resolve().parent


def stage(a):
    s = read(a.root / "records/trajectories.json", a.stamp)
    signed = read(a.root / "evidence/permitted.json", s["permit"])
    static = read(a.root / "records/static.json", signed["static"])
    scope = approve.review(static)
    require(
        len(a.stamp) == len(s["permit"]) == len(signed["static"]) == 64
        and s["passed"]
        and not s["failed"]
        and s["spec"] == export.SPEC == signed["spec"] == static["spec"]
        and signed["cases"] == scope
        and signed["passed"]
        and signed["source"] == digest(Path(approve.__file__))
        and s["analysis"] == static["analysis"] == digest(Path(audit.__file__))
        and s["reference"] == static["reference"] == digest(Path(reference.__file__))
        and s["export"] == static["export"] == digest(Path(export.__file__))
        and set(s["maxima"]) == set(audit.LIMITS)
        and all(s["maxima"][k] < v for k, v in audit.LIMITS.items())
        and s["driver"] == static["driver"] == signed["driver"] == digest(a.driver),
        "Unverified native trajectory checks",
    )
    labels = [n + "-" + m for n in audit.MD for m in fixtures.SETTINGS]
    expected = {v + "-initial" for v in labels}
    record = audit.verify(a.trajectories, s["sources"][0], expected, 128, s["permit"], a.driver)
    require(len(s["sources"]) == 1 and set(s["cases"]) == expected, "Missing trajectories")
    base = audit.verify(
        a.static, static["sources"][0], {k + "-initial" for k in scope}, 0, None, a.driver
    )
    kit = a.dest
    kit.mkdir()
    for name in ("src/extended_box", "native", "requests", "evidence"):
        (kit / name).mkdir(parents=True)
    shutil.copyfile(HERE.parents[2] / "LICENSE", kit / "LICENSE")
    shutil.copyfile(HERE / "export.py", kit / "src/extended_box/export.py")
    shutil.copyfile(HERE / "standalone.py", kit / "box74.py")
    shutil.copyfile(HERE / "README.md", kit / "README.md")
    shutil.copyfile(a.driver.with_name("run_with_molpy.py"), kit / "run_with_molpy.py")
    for f in ("records/static.json", "records/trajectories.json", "evidence/permitted.json"):
        shutil.copyfile(a.root / f, kit / "evidence" / Path(f).name)
    for name in scope:
        case = name + "-initial"
        source = a.static / case / "input"
        h = read(source / "inference.json", base["cases"][case]["input"])
        require(digest(source / "request.json") == h["request"], "Changed example request")
        shutil.copyfile(source / "request.json", kit / "requests" / (name + "-point.json"))
    rows = {}
    for name in labels:
        case = name + "-initial"
        folder = a.trajectories / case
        src = folder / "input"
        out = kit / "native" / name
        r = record["cases"][case]
        h = read(src / "inference.json", r["input"])
        d = read(src / "deck.json", h["deck"])
        require(
            digest(src / "request.json") == h["request"]
            and digest(src / "parameters.json") == d["parameters"]
            and digest(src / "charges.tsv") == d["charges"]
            and all(digest(src / k) == v for k, v in d["files"].items())
            and d["network_calls_per_step"] == h["graph_calls_per_step"] == 0
            and h["graphs"] == 2
            and d["molecules"] == h["copies"] == 4
            and d["steps"] == 128
            and all(digest(folder / "engine" / k) == v for k, v in r["outputs"].items())
            and s["cases"][case]["passed"]
            and r["frames"] == s["cases"][case]["frames"] == 5,
            "Changed accepted native case",
        )
        out.mkdir()
        originals = {
            k: digest(src / k)
            for k in (
                *d["files"],
                "deck.json",
                "inference.json",
                "request.json",
                "parameters.json",
                "charges.tsv",
            )
        }
        for k in originals:
            shutil.copyfile(src / k, out / k)
        shutil.copyfile(src / "request.json", kit / "requests" / (name + ".json"))
        shutil.copyfile(folder / "engine/log.lammps", out / "reference.log")
        report = dict(
            deck=h["deck"],
            log=r["outputs"]["log.lammps"],
            dump=r["outputs"]["frames.dump"],
            binding=r["interaction"],
            inference=originals["inference.json"],
            errors=s["cases"][case]["errors"],
        )
        rows[name] = dict(
            inputs=originals, report=save(out / "report.json", report), summary=report
        )
    save(
        kit / "index.json",
        dict(
            cases=rows,
            version=export.SPEC,
            static=signed["static"],
            trajectories=a.stamp,
            sources=record["wrapper"],
            program=digest(Path(__file__)),
            maximum=s["maxima"],
            engine=audit.SERIAL,
        ),
    )
    doc = archive(kit, a.out)
    print(len(labels), len(scope), doc["bytes"], doc["archive"])
    print(save(a.root / "records" / (kit.name + "-archive.json"), doc))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in "root driver static trajectories dest out".split():
        p.add_argument(arg, type=Path)
    p.add_argument("stamp")
    stage(p.parse_args())
