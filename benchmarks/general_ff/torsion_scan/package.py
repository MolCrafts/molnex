"""Package 24 native scans, measured gradients and an offline reader without model weights."""

from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

from rank_delivery.stage import archive
from torsion_scan import common as c
from torsion_scan import deck, score, viewer

HERE = Path(__file__).resolve().parent


def copy(src, dest, token=None):
    c.require(not dest.exists() and src.is_file() and not src.is_symlink(), "Noncanonical copy")
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dest)
    c.require(c.digest(dest) == (token or c.digest(src)), "Changed file " + src.name)


def write(path, rows):
    with path.open("x", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def tables(root, kit, h, systems, native, external):
    refs, qc, header = score.reference(root, systems, h["workers"])
    profiles, macro = score.measure(systems, native, external, refs)
    c.require(
        qc == h["quantum_checks"]
        and header == h["method"]
        and profiles == h["profiles"]
        and macro == h["macro"],
        "Score integrity",
    )
    metrics = []
    samples = []
    for k, curves in profiles.items():
        name = k.split("-")[0]
        rows = {m: native[name + "-" + m]["cases"][k] for m in score.FIELDS}
        rows["qm"] = refs[k]
        rows["host"] = rows["P2"]["host"]
        for method in ("ff", "pol"):
            rows[method] = external[k][method]["full"]
            rows["host_" + method] = score.plus(rows["host"], external[k][method]["nonbonded"])
        for m, curve in curves.items():
            metrics.append(
                dict(
                    scan=k,
                    method=m,
                    **{k: v for k, v in curve.items() if k not in ("energy", "torque")},
                )
            )
            for i in range(24):
                samples.append(
                    dict(
                        scan=k,
                        method=m,
                        degree=15 * i,
                        energy_kcal_mol=rows[m]["energy"][i],
                        centered_kcal_mol=curve["energy"][i],
                        torque_kcal_mol_rad=curve["torque"][i],
                        centered_error=curve["energy"][i] - curves["qm"]["energy"][i],
                        torque_error=curve["torque"][i] - curves["qm"]["torque"][i],
                    )
                )
    write(kit / "curves.csv", samples)
    write(kit / "axes.csv", metrics)
    write(kit / "macro.csv", [dict(method=k, **v) for k, v in macro.items()])


def assemble(a):
    r = a.root / "records"
    h = c.read(r / "scores.json", a.stamp)
    c.require(
        h["program"] == c.digest(score.__file__)
        and h["design"] == score.GEOMETRY
        and h["external"] == score.EXTERNAL
        and h["spec"] == c.SPEC,
        "Unknown comparison",
    )
    systems = c.design(a.root, h["design"])["systems"]
    ext = c.read(r / "external.json", h["external"])
    native = c.read(r / "native.json", h["native"])
    cases = c.read(a.src / "summary.json", native["run"])
    c.require(
        cases["source"] == c.digest(deck.__file__)
        and len(cases["records"]) == 24
        and native["code"] == c.digest(HERE / "audit.py")
        and ext["source"] == c.digest(HERE / "external.py"),
        "Changed native or external verification",
    )
    kit = a.kit
    kit.mkdir(parents=True)
    for name, token in cases["records"].items():
        p = a.src / name
        st = c.read(p / "engine/status.json", token)
        meta = c.read(p / "input/case.json", st["case"])
        c.require(
            st["driver"] == cases["driver"]
            and meta["source"] == cases["source"]
            and set(meta["files"]) == set(deck.SCAN_FILES)
            and meta["network_calls_per_frame"] == 0
            and set(st["outputs"]) == {"log.lammps", "frames.dump"},
            "Wrong native input or output",
        )
        for k, v in {**meta["files"], "case.json": st["case"]}.items():
            copy(p / "input" / k, kit / "native" / name / k, v)
        for k, v in {**st["outputs"], "status.json": token}.items():
            copy(p / "engine" / k, kit / "reference" / name / k, v)
        parent = c.read(p / "periodic/deck.json", meta["deck"])
        copy(
            p / "periodic/parameters.json",
            kit / "parameters" / (name + ".json"),
            parent["parameters"],
        )
    for name, token in {
        "scores": a.stamp,
        "geometry": h["design"],
        "native": h["native"],
        "external": h["external"],
    }.items():
        copy(r / (name + ".json"), kit / "evidence" / (name + ".json"), token)
    for i, token in enumerate(h["workers"]):
        path = r / f"worker-2-{i}.json"
        copy(path, kit / "evidence" / path.name, token)
        for name, stamp in c.read(path, token)["files"].items():
            copy(a.root / "qm" / name, kit / "qm" / name, stamp)
    copy(a.src / "summary.json", kit / "evidence/summary.json", native["run"])
    copy(a.root / "evidence/spec.md", kit / "evidence/spec.md", c.SPEC)
    copy(a.root / "evidence/pilot.json", kit / "evidence/pilot.json", score.PILOT)
    copy(HERE / "recheck.py", kit / "recheck.py")
    copy(HERE / "RUN.md", kit / "README.md")
    tables(a.root, kit, h, systems, native["records"], ext["results"])
    viewer.render(kit / "report.html", h, systems)
    receipt = archive(kit, a.out)
    print(
        receipt["bytes"],
        receipt["archive"],
        c.save(
            r / (kit.name + ".json"), dict(**receipt, program=c.digest(__file__), metrics=a.stamp)
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "src", "kit", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("stamp")
    assemble(p.parse_args())
