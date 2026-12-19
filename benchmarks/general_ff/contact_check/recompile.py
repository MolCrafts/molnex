"""Rebuild every signed 26A and 27A example and check native input bytes."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import torch

from contact_check import coverage
from native_release import export
from nonbonded.identity import digest, read, save
from polar_box import export as polar
from polar_box.pins import PROOFS

FIXED = {
    "26A": "20b847bd4cf97ecba1b6937151306f71440356443de15b24cb4839f9fd54760e",
    "27A": "12f79cbe137c1cc20df138aa1ceebe66077b43c9f590f535d150127f7844ee3d",
}


def verify(root, weights, ordinary, periodic):
    torch.set_num_threads(1)
    results = {}
    for version, pin in FIXED.items():
        for family, folder, proof, compiler, names in (
            ("standard", ordinary / "cases" / version, ("report.json", pin), export, "decks"),
            (
                "polar",
                periodic / "cases" / version / "check",
                ("direct.json", PROOFS[version]),
                polar,
                "cases",
            ),
        ):
            report = read(folder / proof[0], proof[1])
            index = read(folder / "index.json", report["index"])
            if not report["passed"]:
                raise ValueError("Invalid baseline")
            for name, sha in index[names].items():
                path = folder / name
                signed = read(path / "inference.json", sha)
                deck = read(path / "deck.json", signed["deck"])
                req = read(path / "request.json", signed["request"])
                change = family == "standard" and "molecules" in req and req["steps"] == 0
                with tempfile.TemporaryDirectory() as tmp:
                    new = Path(tmp) / "rebuilt"
                    compiler.execute(weights, req, version, new)
                    files = {}
                    for record in new.iterdir():
                        old = path / record.name
                        if change and record.name in ("inference.json", "deck.json"):
                            # Both manifests include the intentionally changed script digest.
                            continue
                        content = old.read_bytes()
                        if change and record.name == "system.in":
                            content = (
                                content.replace(
                                    b"fix bodies all rigid/nve molecule", b"fix evaluate all nve"
                                )
                                + b"unfix evaluate\n"
                            )
                        if record.read_bytes() != content:
                            raise ValueError((version, name, record.name))
                        files[record.name] = digest(record)
                    if not set(deck["files"]) <= set(files) or any(
                        digest(path / k) != v for k, v in deck["files"].items()
                    ):
                        raise ValueError("Missing files")
                    key = f"{version}/{family}/{name}"
                    results[key] = dict(
                        old=sha,
                        new=digest(new / "inference.json"),
                        steps=req["steps"],
                        changed=change,
                        files=files,
                    )
                    print(
                        key,
                        req["steps"],
                        "zero-step only" if change else "identical",
                        len(files),
                        flush=True,
                    )
    if len(results) != 34 or sum(r["changed"] for r in results.values()) != 4:
        raise ValueError("Unexpected scope")
    print(
        save(
            root / "evidence/recompile.json",
            dict(cases=results, code=coverage.code(), program=digest(Path(__file__))),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "weights", "ordinary", "periodic"):
        p.add_argument(name, type=Path)
    verify(**vars(p.parse_args()))
