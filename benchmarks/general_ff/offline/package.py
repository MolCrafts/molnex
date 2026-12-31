"""Assemble the two-engine charge checks and native finite and periodic examples."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import molpy as mp

from medium.bundle import Bundle, digest
from offline.tables import CHECK, STAGE, checked

LOCAL = Path(__file__).resolve().parent
SOURCES = dict(
    flexible="9d22af356c350ec01bc932e6a613b3efaac09708ffbd6f81adfeba53deaabe5d",
    periodic="ecff79f5c02d356ab087111d70ade5682c395cc1b46625ff2fb3c6bae7793ba5",
    static="5aec890a3ddf2c3fe062d26e02c2832c3eb5364fbbd087036ed746019366f039",
    finite="20ac56aed480676ff592dd9ef436bf0e4081cd29cd7c6c775136ab7d1ce1bba6",
    trajectories="f95d1360f61727fec937c4c1db75213141d36793b803277c438cc52e33f1c3f0",
    initial=CHECK,
)
REFERENCE_CLOUD = "1c5ffac618cee8bb1642a058c07a1ec11ea8889ba874b5a8701a53208375d07d"


def native(book, name, path, stamp, log, sha):
    info = checked(path / "inference.json", stamp)
    deck = checked(path / "deck.json", info["deck"])
    if deck["network_calls_per_step"] or info["graph_calls_per_step"]:
        raise ValueError("Network at runtime")
    book.add(name + "/deck.json", path / "deck.json", info["deck"])
    for k, v in deck["files"].items():
        book.add(name + "/" + k, path / k, v)
    book.add(name + "/reference.log", log, sha)
    book.add(name + "/report.json", payload(dict(deck=info["deck"], log=sha, export=stamp)))


def payload(data):
    return (json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def charges(path):
    a = mp.io.read_lammps_data(path, atom_style="full")["atoms"]
    q = {
        int(i): [int(m), int(t), float(v)]
        for i, m, t, v in zip(a["id"], a["mol_id"], a["type_id"], a["charge"], strict=True)
    }
    if len(q) != len(a["id"]):
        raise ValueError("Duplicate atom IDs")
    if sorted(q) != list(range(1, 7801)):
        raise ValueError("Different ID coverage")
    return q


def dual(book, source, flexible, isolated, tests):
    for k, r in flexible["records"].items():
        path = source / k
        prefix = f"charge/{k}/"
        job = isolated / k
        if (
            not r["report"]["passed"]
            or digest(job / "check.json") != r["check"]
            or tests[k]["bound"] != digest(job / "charged.data")
            or charges(job / "charged.data") != charges(path / "inputs/system.data")
        ):
            raise ValueError("Failed charge binding or dual control")
        for name, h in dict(flexible["inputs"], **{"system.data": r["data"]}).items():
            book.add(prefix + "inputs/" + name, path / "inputs" / name, h)
        book.add(prefix + "run_inside_molpy.py", path / "run_inside_molpy.py", r["driver"])
        book.add(prefix + "compare.py", path / "compare.py", flexible["drivers"]["compare.py"])
        book.add(
            prefix + "comparison.json",
            path / "comparison.json",
            r["outputs"]["comparison.json"],
        )


def rigid(book, folders, proofs, tests):
    def match(tag, root):
        if tests[tag]["outputs"] != {f.name: digest(f) for f in root.iterdir()}:
            raise ValueError(("CLI deck mismatch", tag))

    for k, r in proofs["trajectories"]["records"].items():
        src = folders["trajectories"] / k
        if k in {"p30r2", "p27r2", "s30r0"}:
            match(
                {"p30r2": "cluster-30A", "p27r2": "cluster-27A", "s30r0": "cluster-30A-static"}[
                    k
                ],
                src / "input",
            )
        native(
            book,
            "cluster/" + k,
            src / "input",
            r["inference"],
            src / "engine/log.lammps",
            r["outputs"]["log"],
        )
    for k, r in proofs["periodic"]["records"].items():
        if not k.startswith(("water-", "mix-")):
            continue
        src = folders["periodic"] / k
        if k in ("mix-r2-P", "water-r1-S"):
            match("box-30A" if k.startswith("mix") else "water-30A", src / "input")
        native(
            book, "box/" + k, src / "input", r["source"], src / "engine/log.lammps", r["log"]
        )
    for kind, prefix in (("box", "mix"), ("water", "water")):
        src = folders["static"] / kind
        key = kind + "-30A-static"
        match(key, src / "input")
        r = proofs["static"]["records"][key]
        if not r["passed"]:
            raise ValueError("Static Ewald discrepancy")
        native(
            book,
            "box/" + prefix + "-r0-S",
            src / "input",
            r["inference"],
            src / "reference.log",
            digest(src / "reference.log"),
        )
    for tag, dst in (("cloud-energy", "cloud/31B"), ("cluster-charge", "cluster/charge")):
        src = folders["initial"] / tag / "isolated"
        match(tag, src)
        log = folders["finite"] / tag / "log.lammps"
        h = proofs["finite"]["records"][tag]["checksums"]["log"]
        native(book, dst, src, tests[tag]["outputs"]["inference.json"], log, h)
    if (
        tests["cloud"]["outputs"]["sites.tsv"] != REFERENCE_CLOUD
        or sum(k.endswith("/deck.json") for k in book.items) != 26
    ):
        raise ValueError("Missing native example or changed static cloud")


def build(data, md, study, record, kit, archive, token, results, out):
    if out.exists():
        raise FileExistsError(out)
    stage = checked(record, STAGE)
    runs = checked(archive / "index.json", token)
    folders = dict(
        flexible=data / "dual2",
        periodic=data / "box1",
        static=data / "stat1",
        finite=data / "finite1",
        trajectories=md,
        initial=data / "check1",
    )
    proofs = {key: checked(folders[key] / "index.json", sha) for key, sha in SOURCES.items()}
    tests = proofs["initial"]["records"]
    if (
        runs["source"] != STAGE
        or runs["records"] != tests
        or len(tests) != 15
        or any(proofs[k]["check"] != CHECK for k in ("static", "finite"))
    ):
        raise ValueError("Unverified isolated replay")
    book = Bundle()
    book.add("README.md", LOCAL / "NATIVE.md")
    book.add("RESULTS.md", LOCAL.parent / "cluster_transfer/RESULTS.md")
    book.add("OFFLINE.md", LOCAL / "RESULTS.md")
    for name in ("LICENSE", "run_with_molpy.py"):
        book.add(name, kit / name, stage["files"][name])
    dual(book, folders["flexible"], proofs["flexible"], folders["initial"], tests)
    rigid(book, folders, proofs, tests)
    for k, h in SOURCES.items():
        book.add("evidence/" + k + ".json", folders[k] / "index.json", h)
    report = checked(study / "evidence/results.json", results)
    if report["md"] != SOURCES["trajectories"]:
        raise ValueError("Unmatched trajectory test")
    book.add("evidence/replay.json", archive / "index.json", token)
    book.add("evidence/results.json", study / "evidence/results.json", results)
    book.add("evidence/verified.json", study / "evidence/verified.json", report["audit"])
    book.add("evidence/metrics.csv", study / "records/metrics.csv", report["metrics"])
    book.write(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "md", "study", "record", "kit", "archive"):
        p.add_argument(k, type=Path)
    p.add_argument("token")
    p.add_argument("results")
    p.add_argument("out", type=Path)
    build(**vars(p.parse_args()))
