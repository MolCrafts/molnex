"""Verify rigid derivative, activation, and relabelling in stock LAMMPS output."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from field_response import common as c
from pyramidal import atoms, coverage, probes, rigid

PROOF = "69f18156fa7cb109e2e80f0ee8d315862b3b5fd8ada74f794a40c863f7842bc3"
NATIVE = "3051388d567c67ec01603d436c6d1af230ba1bef58dc5518a0251fa03750603a"


def combine(root, runner):
    p = root / "evidence/probes1"
    meta = c.read(p / "proof.json", PROOF)
    decks = c.read(p / "record.json", meta["decks"])
    native = c.read(root / "records/native.json", NATIVE)
    c.require(
        meta["program"] == c.digest(probes.__file__)
        and meta["module"] == native["rigid"] == c.digest(rigid.__file__)
        and meta["mass"] == c.digest(atoms.__file__)
        and meta["score"] == coverage.RESULT
        and native["program"] == c.digest(runner)
        and native["source"] == meta["decks"]
        and native["steps"] == 0
        and max(native["worst"].values()) < 1.0e-6,
        "Incomplete run",
    )
    d = native["results"]
    c.require(
        set(decks) == set(d) and len(d) == meta["inputs"] == len(meta["cases"]) * 9, "Wrong cases"
    )
    for k, stamp in decks.items():
        cfg = c.read(p / k / "deck.json", stamp)
        c.require(
            all(c.digest(p / k / file) == digest for file, digest in cfg["files"].items()),
            "Changed deck",
        )
        logfile = root / "evidence/native" / k
        c.require(
            c.digest(logfile / "log.lammps") == d[k]["proof"]["log"]
            and c.digest(logfile / "frames.dump") == d[k]["proof"]["dump"],
            "Changed engine record",
        )
    rows = []
    for name, row in meta["cases"].items():
        prefix = name + "-r"
        point = d[prefix + "0-point"]
        c.require(not point["enabled"] and point["rank"] == 0, "Wrong zero rank")
        for rank in (1, 2):
            key = prefix + str(rank) + "-"
            off, on, swap = [d[key + suffix] for suffix in ("off", "on", "swap")]
            c.require(
                not off["enabled"]
                and on["enabled"]
                and swap["enabled"]
                and all(a["rank"] == rank for a in (off, on, swap)),
                "Bad controls",
            )
            order = max(
                probes.peak(np.subtract(on[k], swap[k])) for k in ("energy", "force", "torque")
            )
            shift = abs(on["energy"] - off["energy"])
            fd = 0.0
            if rank == 2:
                derivative = (d[key + "plus"]["energy"] - d[key + "minus"]["energy"]) / (
                    2 * probes.STEP
                )
                work = np.dot(on["force"], probes.SHIFT) + np.dot(on["torque"], probes.SPIN)
                fd = abs(float(derivative + work))
            rows.append(
                dict(
                    group=row["group"],
                    rank=rank,
                    swap=order,
                    fd=fd,
                    energy_change=shift,
                    projected=off["internal"],
                    enabled=on["internal"],
                )
            )
    maximum = {
        k: max(r[k] for r in rows) for k in ("swap", "fd", "projected", "enabled", "energy_change")
    }
    active = sum(r["energy_change"] > 1.0e-10 for r in rows)
    c.require(
        maximum["fd"] < 1.0e-6 and maximum["swap"] < 1.0e-7 and active > 0, "Invalid rigid work"
    )
    print(maximum, "active", active, "of", len(rows))
    return dict(
        native=NATIVE,
        source=PROOF,
        program=c.digest(__file__),
        maximum=maximum,
        active=active,
        comparisons=len(rows),
        data=rows,
        production=False,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("runner", type=Path)
    a = p.parse_args()
    print(c.save(a.root / "records/replay.json", combine(a.root, a.runner)))
