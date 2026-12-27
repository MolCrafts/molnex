"""Distribute only the selected fixtures and the underlying complete timing record."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from nonbonded.identity import digest, read, save
from rank_delivery.stage import archive
from rank_solver import basis, results

SCORE = "b735bee9e66a7cef73eb9a1149946231983a4850f902bf1496af909f586d6be9"


def update_provenance(data, target, deck, stamp):
    """Keep the CPU inference record attached to the installed numerical profile."""
    h = read(data / "inference.json")
    prior = read(data / "deck.json", h["deck"])
    if (
        h["graph_calls_per_step"]
        or deck["network_calls_per_step"]
        or digest(target / "deck.json") != stamp
        or any(prior[k] != deck[k] for k in prior if k not in ("files", "mesh"))
        or set(deck) != set(prior)
        or set(prior["files"]) != set(deck["files"])
        or any(prior["files"][k] != v for k, v in deck["files"].items() if k != "system.key")
    ):
        raise ValueError("Inconsistent parent or altered physical deck")
    previous = h["deck"]
    h["deck"] = stamp
    save(target / "inference.json", h)
    if read(target / "deck.json", read(target / "inference.json")["deck"]) != deck:
        raise ValueError("Broken inference provenance")
    return previous


def stage(root, source, evidence, work, dest, out, *, record=None):
    basis.validate(root, source, evidence)
    scores = root / "records"
    manifest = read(scores / "results.json", SCORE)
    if (
        manifest["preferred"] != results.recommend(manifest["summaries"])
        or digest(scores / "timings.csv") != manifest["timings"]
    ):
        raise ValueError("Changed selection")
    dest.mkdir()
    for f in ("LICENSE", "run_with_molpy.py"):
        shutil.copyfile(source / f, dest / f)
    for f in ("results.json", "timings.csv"):
        shutil.copyfile(scores / f, dest / f)
    shutil.copyfile(Path(__file__).with_name("NATIVE.md"), dest / "README.md")
    for box in basis.BOXES:
        d = work / (box + "1")
        rec = read(d / "index.json", results.HASHES[box])["records"]
        for branch, k in manifest["preferred"].items():
            name = box + "-60A-" + branch
            target = dest / name
            data = source / "box" / name
            row = rec[k][0]
            deck = read(d / "inputs" / k / "deck.json", row["inputs"])
            if not row["report"]["passed"] or deck["parameters"] != digest(
                data / "parameters.json"
            ):
                raise ValueError("Missing matching parameters or tests")
            target.mkdir()
            for f in ("charges.tsv", "request.json", "parameters.json"):
                shutil.copyfile(data / f, target / f)
            for f, h in {**deck["files"], "deck.json": row["inputs"]}.items():
                shutil.copyfile(d / "inputs" / k / f, target / f)
                if digest(target / f) != h:
                    raise ValueError(f"Invalid input {target / f}")
            parent = update_provenance(data, target, deck, row["inputs"])
            log = target / "reference.log"
            shutil.copyfile(d / "runs" / "0" / k / "log.lammps", log)
            if digest(log) != row["outputs"]["log.lammps"]:
                raise ValueError("Wrong engine output")
            save(
                target / "report.json",
                dict(
                    setting=k,
                    parent_deck=parent,
                    log=digest(log),
                    deck=row["inputs"],
                    validation=row["report"],
                    dump=row["outputs"]["frames.dump"],
                    parameters=deck["parameters"],
                    source=basis.ARCHIVE,
                ),
            )
    return save(record or scores / "package.json", archive(dest, out))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "source", "evidence", "work", "dest", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--record", type=Path)
    print(stage(**vars(p.parse_args())))
