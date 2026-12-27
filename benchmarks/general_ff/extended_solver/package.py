"""Assemble timings and only the qualified native inputs."""

from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

from extended_solver import audit, basis
from fixed_fit.contract import require
from nonbonded.identity import digest, read, save
from rank_delivery.stage import archive

HERE = Path(__file__).resolve().parent


def stage(a):
    results = a.root / "records"
    stats = read(results / "timings.json", a.stamp)
    a.permit = stats["permit"]
    rows, parents, _, proof = audit.sources(
        argparse.Namespace(**dict(vars(a), stamp=stats["native"]))
    )
    require(
        len(a.stamp) == 64
        and all(stats[k] == v for k, v in proof.items())
        and set(stats["cases"]) == set(basis.permitted(a.root, a.permit, a.driver)),
        "Wrong activation",
    )
    expected = {k: audit.pair_summary(v) for k, v in stats["cases"].items()}
    allow = [k for k, v in expected.items() if v["qualified"]]
    require(
        allow and stats["summary"] == expected and sorted(stats["accepted"]) == sorted(allow),
        "Different selection",
    )
    kit = a.kit
    kit.mkdir()
    for k in ("timings.json", "points.json"):
        shutil.copyfile(results / k, kit / k)
    shutil.copyfile(a.dest / "native.json", kit / "native.json")
    shutil.copyfile(a.driver.with_name("run_with_molpy.py"), kit / "run_with_molpy.py")
    shutil.copyfile(HERE.parents[2] / "LICENSE", kit / "LICENSE")
    shutil.copyfile(HERE / "README.md", kit / "README.md")
    with (kit / "timings.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["case", "rep", "strict_ms", "quick_ms", "speedup", "passed", "qualified"])
        for case in sorted(expected):
            r = expected[case]
            data = stats["cases"][case]
            for i in range(3):
                writer.writerow(
                    [
                        case,
                        i + 1,
                        data["strict"]["ms"][i],
                        data["quick"]["ms"][i],
                        r["ratio"][i],
                        r["passed"],
                        r["qualified"],
                    ]
                )
    labels = {}
    for case in sorted(allow):
        label = case.removesuffix("-initial")
        data = stats["cases"][case]["quick"]
        i = data["first"]
        trial = rows[i]
        require(
            trial["case"] == case and trial["variant"] == "quick" and trial["rep"] == 1,
            "Unexpected case",
        )
        audit.extract(a.dest, parents, trial, i)
        require(
            all(data["errors"][k] < v for k, v in proof["limits"].items())
            and data["hash"] == trial["record"]["outputs"]["frames.dump"],
            "Another reference",
        )
        path = a.dest / f"{i:03}-{case}-quick-1"
        out = kit / label
        shutil.copytree(path / "input", out)
        shutil.copyfile(path / "engine/log.lammps", out / "reference.log")
        save(
            out / "report.json",
            dict(
                deck=digest(out / "deck.json"),
                log=trial["record"]["outputs"]["log.lammps"],
                dump=data["hash"],
            ),
        )
        labels[label] = dict(
            inference=trial["record"]["input"],
            dump=data["hash"],
            timings=expected[case],
            stage=i,
            mesh=read(out / "deck.json")["mesh"],
        )
    save(
        kit / "index.json",
        dict(program=digest(Path(__file__)), spec=basis.SPEC, timings=a.stamp, cases=labels),
    )
    receipt = archive(kit, a.out)
    print(len(allow), receipt["archive"], receipt["bytes"])
    print(save(results / (kit.name + "-archive.json"), receipt))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in "root previous source driver dest kit out".split():
        p.add_argument(k, type=Path)
    p.add_argument("stamp")
    stage(p.parse_args())
