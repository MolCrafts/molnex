"""Bundle both native scripts for all sixteen pairs. Share identical files only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from directional_fit import freeze, native
from directional_release import attach55 as api
from directional_release import inputs
from medium.bundle import Bundle
from nonbonded.identity import digest, read

HERE = Path(__file__).resolve().parent
FIXTURES = "6255dcb817b2d40679b65ed48067a5584524126b501f3b856fecda0e527d8c41"
TABLES = "b0d2d866fea32d72762db50b2f0c304df22b06bf843107de8c8a5ee80df2bbe9"
VIEW = "cfad81cac152509f009d8acb5e8f70c26e60728e73e8f931dd91a3c894563d3a"
TESTS = dict(
    scan="9c27eeeb9da36dcea519a69f1cda34308d4be9272b164caa00dbba213c106a4a",
    nve="7b1a8a6c0290bf1403db449cc7ed144b24dc8dc8886b97db92cdbf9030b95d68",
    point="685d06d814308d854586574d5b89eba6cc0aa65635fecf8e790907fe0e378b0c",
)


def raw(values):
    return (json.dumps(values, sort_keys=True, allow_nan=False) + "\n").encode()


def build(study, src, tables, viewer, out):
    report = read(study / "evaluation/report.json", inputs.RESULTS)
    if (
        not report["verdict"]["joint_passed"]
        or report["overlay"] != inputs.PROFILE
        or report["release"] != api.RELEASE
        or len(report["ids"]) != 16
    ):
        raise ValueError("Not approved")
    signed, matrix = freeze.readout(study, api.RELEASE)
    for i, label in enumerate(native.ELEMENTS):
        if api.PARAMETERS[label] != native.coefficients(
            label, (0.0, 0.0), "element_4", matrix["element_4"][i]
        ):
            raise ValueError("Unmatched parameters")
    stage = read(tables / "sources.json", TABLES)
    package = Bundle()
    add = package.add
    for k in ("LICENSE", "run_with_molpy.py"):
        add(k, tables / k, stage["files"][k])
    add("README.md", HERE / "README.md")
    add("RESULTS.md", HERE.parent / "directional_fit/RESULTS.md")
    add("attach55.py", Path(api.__file__))
    add("general-ff-55.html", viewer / "general-ff-55.html", VIEW)
    add("sign-errors.csv", viewer / "sign-errors.csv")
    add("release/manifest.json", study / "release/manifest.json", api.RELEASE)
    add(
        "release/element_4.npy",
        study / "release/element_4.npy",
        signed["tables"]["element_4"]["sha256"],
    )
    add("energies.csv", study / "evaluation/energies.csv", report["csv"])
    add("evidence/confirmation.json", study / "evaluation/report.json", inputs.RESULTS)
    add("evidence/development.json", study / "results/replay.json", signed["replay"])
    add("evidence/freeze.md", study / "evidence/freeze.md", signed["freeze"])
    add("evidence/training.md", study / "evidence/training.md", signed["protocol"])
    add(
        "evidence/confirmation.md",
        study / "evidence/confirm.md",
        "b2ae230470b415b25f0e1215db7e7042bef63bab7198d8c8460dd2769c827aa5",
    )
    index = read(src / "inputs1/index.json", FIXTURES)
    add("evidence/inputs.json", src / "inputs1/index.json", FIXTURES)
    for group, sha in TESTS.items():
        root = src / (group + "1")
        ledger = read(root / "index.json", sha)
        if (
            len(ledger["records"]) != 32
            or ledger["plan"] != inputs.PLAN
            or ledger["test"] != inputs.RESULTS
            or ledger["wrapper"] != digest(Path(api.__file__))
            or ledger["inputs"] != FIXTURES
        ):
            raise ValueError("Deployment audit mismatch")
        add("evidence/" + group + ".json", root / "index.json", sha)
        for label in report["ids"]:
            folder = root / label
            off = ledger["records"][label + "/off"]
            on = ledger["records"][label + "/55A"]
            if group != "scan":
                file = f"{label}/{group}"
                req = src / "inputs1" / file / "request.json"
                add("requests/" + file + ".json", req, index["records"][file]["request"])
            if group == "point":
                continue
            dst = ("scans/" if group == "scan" else "nve/") + label + "/"
            for state, record in (("off", off), ("55A", on)):
                path = folder / state / "input"
                if group == "scan":
                    files = record["files"]
                else:
                    info = read(path / "inference.json", record["source"])
                    deck = read(path / "deck.json", info["deck"])
                    files = deck["files"]
                    if state == "55A":
                        add(dst + "deck.json", path / "deck.json", info["deck"])
                        add(
                            dst + "directional.json", path / "directional.json", info["directional"]
                        )
                        add(
                            dst + "reference.log",
                            folder / state / "engine/log.lammps",
                            record["outputs"]["log"],
                        )
                        add(
                            dst + "report.json",
                            raw(dict(deck=info["deck"], log=record["outputs"]["log"])),
                        )
                if state == "off":
                    base = files
                    add(dst + "baseline.in", path / "system.in", files["system.in"])
                else:
                    if set(base) != set(files) or files["system.in"] == base["system.in"]:
                        raise ValueError("Invalid overlay")
                    for name, h in files.items():
                        if name != "system.in" and base[name] != h:
                            raise ValueError("Changed base table")
                        add(dst + name, path / name, h)
    if out.exists():
        raise FileExistsError(out)
    package.write(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("study", "src", "tables", "viewer", "out"):
        p.add_argument(k, type=Path)
    build(**vars(p.parse_args()))
