"""Compare all admissible 27A single points in the native engine, preserving exclusions."""

from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import torch

import native_shef
from contact_check import coverage
from native_release import export
from nonbonded.identity import digest, read, save

PLAN = "b05d18984a9055764f35e676b730b7786c18f0afd69aa4a19988fdf9980f65bf"


def unchanged(root, dst, name, sha):
    old = root / "decks" / name
    base = read(old / "inference.json", sha)
    new = read(dst / "inference.json")
    old_deck = read(old / "deck.json", base.pop("deck"))
    new_deck = read(dst / "deck.json", new.pop("deck"))
    before, after = old_deck.pop("files"), new_deck.pop("files")
    for path, hashes in [(old, before), (dst, after)]:
        if any(digest(path / k) != v for k, v in hashes.items()):
            raise ValueError("Deck changed")
    before.pop("system.in")
    after.pop("system.in")
    expected = (old / "system.in").read_text().replace(
        "fix bodies all rigid/nve molecule", "fix evaluate all nve"
    ) + "unfix evaluate\n"
    if (
        base != new
        or old_deck != new_deck
        or before != after
        or expected != (dst / "system.in").read_text()
    ):
        raise ValueError("Unexpected difference from the original export")


def run(a):
    root = a.root
    plan = read(root / "records/full.json", PLAN)
    if (
        plan["code"] != coverage.code()
        or digest(root / "evidence/inertia.md") != plan["protocol"]
        or plan["earlier"] != coverage.PREVIOUS
        or digest(a.fftw) != native_shef.SERIAL
        or digest(a.direct) != native_shef.BINARY
        or digest(a.direct.parent / "liblammps.so") != native_shef.LIBRARY
    ):
        raise ValueError("Unverified inputs")
    torch.set_num_threads(1)
    dest = root / a.stage
    if not a.stage.isalnum():
        raise ValueError("Invalid run name")
    (dest / "decks").mkdir(parents=True)
    proof = dict(
        plan=PLAN,
        code=digest(Path(__file__)),
        comparison=digest(Path(native_shef.__file__)),
        binary=dict(fftw=digest(a.fftw), direct=digest(a.direct), library=native_shef.LIBRARY),
        decks={},
        checks={},
        failures={},
    )
    save(dest / "plan.json", proof)

    @lru_cache(maxsize=2)
    def selected(mode, elements):
        meta = export.weights.plan(a.weights, "27A", mode, list(elements))
        return export.weights.load(a.weights, meta), meta

    def priority(r):
        number = r["number"]
        return (
            number not in {158, 1325},
            str(number) + "-mutual" not in plan["stamps"],
            export.decode(r["request"])[0],
            number,
        )

    rows = sorted([r for r in plan["records"] if not r["reason"]], key=priority)
    for case in rows:
        for mode in ("mutual", "static"):
            name = str(case["number"]) + "-" + mode
            req = dict(case["request"], mode=mode)
            dst = dest / "decks" / name
            elements, items = export.decode(req)
            loaded, meta = selected(mode, tuple(elements))
            export.render(dst, req, items, loaded, meta)
            sha = digest(dst / "inference.json")
            if name in plan["stamps"]:
                unchanged(root, dst, name, plan["stamps"][name])
            proof["decks"][name] = sha
            kinds = ("fftw", "direct") if case["number"] in {158, 1325} else ("fftw",)
            for kind in kinds:
                options = SimpleNamespace(
                    root=dest,
                    stage=kind,
                    binary=getattr(a, kind),
                    lib=a.lib if kind == "direct" else "",
                )
                key = kind + "/" + name
                try:
                    stamp = native_shef.one(options, name, req, case, sha)
                    proof["checks"][key] = stamp
                    if not stamp["passed"]:
                        proof["failures"][key] = "Tolerance"
                except (ValueError, RuntimeError, AssertionError) as exc:
                    print("failed", key, str(exc)[-420:], flush=True)
                    proof["failures"][key] = str(exc)[-1000:]
    if (
        len(proof["decks"]) != 2 * len(rows)
        or len(proof["checks"]) != len(proof["decks"]) + 4
        or set(plan["stamps"]) - set(proof["decks"])
        or read(dest / "plan.json")["code"] != digest(Path(__file__))
    ):
        proof["failures"]["panel"] = "Incomplete or changed run"
    print(len(rows), len(proof["checks"]), len(proof["failures"]))
    print(save(root / "evidence" / (a.stage + "-results.json"), proof))
    if proof["failures"]:
        raise ValueError("Native comparison failed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("fftw", type=Path)
    p.add_argument("direct", type=Path)
    p.add_argument("lib")
    p.add_argument("stage")
    run(p.parse_args())
