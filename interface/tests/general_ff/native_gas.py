"""Check both signed 27A single-point tables without cutting through any contact."""

from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import torch

import native_shef
from contact_check import coverage
from native_release import export, reference
from native_shef_full import PLAN
from nonbonded.identity import digest, read, save

GRID = "5710bb025b6f6f33793284b126e1c6be6c426bd730eeabdacb74344fc31dd26d"
GAS = "102dd060eca599d90d4a07bb6e5a4dc35479996f47a8589dc6f7216d35f68c0c"


def details():
    modules = (export, reference, reference.oracle, native_shef)
    return {**coverage.code(), **{m.__name__: digest(Path(m.__file__)) for m in modules}}


def check_single(a, case, req, path, sha):
    name = path.name
    infer = read(path / "inference.json", sha)
    deck = read(path / "deck.json", infer["deck"])
    params = read(path / "parameters.json", deck["parameters"])
    if (
        deck["taper"] != 14.0
        or deck["cut"] != 17.0
        or params.get("profile") != "gas14"
        or case["farthest"] >= 14.0
        or req["steps"] != 0
    ):
        raise ValueError("Wrong finite range")
    stamp = native_shef.one(a, name, req, case, sha)
    audit = read(a.root / "trial" / a.stage / name / "audit.json", stamp["digest"])
    count = audit["check"]["contact"]
    if (
        not stamp["passed"]
        or count["outside"]
        or count["switch"]
        or count["near"] != deck["pairs"]
        or not abs(audit["delta_cut"]) <= 1e-4
        or not 0 <= audit["delta_cut_right"] <= 1e-4
    ):
        raise ValueError("Gas-phase accuracy outside protocol")
    return stamp


def run(a):
    plan = read(a.root / "records/full.json", PLAN)
    if (
        digest(a.root / "evidence/gas.md") != GAS
        or digest(a.root / "evidence/grid.md") != GRID
        or digest(a.fftw) != native_shef.SERIAL
        or digest(a.direct) != native_shef.BINARY
        or digest(a.direct.parent / "liblammps.so") != native_shef.LIBRARY
        or plan["code"]["contact_check.panel"] != details()["contact_check.panel"]
    ):
        raise ValueError("Unknown input")
    torch.set_num_threads(1)
    rows = plan["records"]
    extra = {158, 1325, max(rows, key=lambda r: r["farthest"])["number"]}
    if len(rows) != 514 or len(extra) != 3:
        raise ValueError("Invalid selection")
    proof = dict(
        plan=PLAN,
        protocol=GAS,
        grid=GRID,
        program=digest(Path(__file__)),
        code=details(),
        binary=dict(
            fftw=native_shef.SERIAL, direct=native_shef.BINARY, library=native_shef.LIBRARY
        ),
        extra=sorted(extra),
        decks={},
        checks={},
        failures={},
    )
    (a.dest / "decks").mkdir(parents=True)
    save(a.dest / "plan.json", proof)

    @lru_cache(maxsize=2)
    def selected(mode, elements):
        meta = export.weights.plan(a.weights, "27A", mode, list(elements))
        return export.weights.load(a.weights, meta), meta

    rows = sorted(
        rows,
        key=lambda c: (c["number"] not in extra, not bool(c["reason"]), c["elements"], c["number"]),
    )
    for case in rows:
        for mode in ("mutual", "static"):
            name = str(case["number"]) + "-" + mode
            req = dict(case["request"], mode=mode, profile="gas14")
            dst = a.dest / "decks" / name
            elements, items = export.decode(req)
            loaded, meta = selected(mode, tuple(elements))
            try:
                export.render(dst, req, items, loaded, meta)
            except (ValueError, RuntimeError) as exc:
                print("failed", name, str(exc)[-420:], flush=True)
                proof["failures"]["export/" + name] = str(exc)[-1000:]
                continue
            sha = digest(dst / "inference.json")
            proof["decks"][name] = sha
            kinds = ("fftw", "direct") if case["number"] in extra else ("fftw",)
            for kind in kinds:
                config = SimpleNamespace(
                    root=a.dest,
                    stage=kind,
                    binary=getattr(a, kind),
                    lib=a.lib if kind == "direct" else "",
                )
                key = kind + "/" + name
                try:
                    proof["checks"][key] = check_single(config, case, req, dst, sha)
                except (AssertionError, ValueError, RuntimeError) as e:
                    print("failed", key, str(e)[-420:], flush=True)
                    proof["failures"][key] = str(e)[-1000:]
    if (
        len(proof["decks"]) != 1028
        or len(proof["checks"]) != 1034
        or digest(Path(__file__)) != proof["program"]
        or details() != proof["code"]
    ):
        proof["failures"]["panel"] = "Incomplete panel or changed program"
    print(len(rows), len(proof["checks"]), len(proof["failures"]))
    print(save(a.dest / "results.json", proof))
    if proof["failures"]:
        raise ValueError("Native gas check failed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for item in ("root", "dest", "weights", "fftw", "direct"):
        p.add_argument(item, type=Path)
    p.add_argument("lib")
    run(p.parse_args())
