"""Cross-check stock, unchanged keywords on the new build, and true graph frames."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from field_response import common as c
from graph_frame import build, convert

STOCK = "928f9d39d3eae543ed867c067bcc1722e9e9d0e92155e794d487b51d9e01f06a"
UNCHANGED = "8936ffe1f0fed4405c3e61766a45d8fabd6c3a1ae16e2783fbd60d1aa61df1f3"
GRAPH = "ec5cdf3110c18d4f3db20b73af8738b7485acd6c7b8a84fa7263136daf57cb86"
WORK = "eea2e4e9a12e53a950cdfeaed84141f45c81a6f5eb0a8a0be1e603661b41d1b6"
RULES = "123916148a73ae7e7be4a377eb1fe089051f2e0cc2951bec11da382cbc3dcf0a"


def checked_frames(folder, proof):
    for name, key in (("frames.dump", "dump"), ("log.lammps", "log")):
        build.require(c.digest(folder / name) == proof[key], "Changed native record")
    return np.loadtxt(folder / "frames.dump", skiprows=9)


def run(a):
    orig = c.read(a.parent / "records/native.json", STOCK)
    replay = c.read(a.root / "records/parity.json", UNCHANGED)
    exact = c.read(a.root / "records/engine.json", GRAPH)
    work = c.read(a.root / "records/work.json", WORK)
    tests = c.read(a.root / "records/rules.json", RULES)
    build.require(
        replay["source"] == work["source"] == GRAPH
        and tests["source"] == WORK
        and exact["signature"]["converter"] == c.digest(convert.__file__)
        and orig["records"].keys() == exact["records"].keys() == replay["records"].keys(),
        "Wrong experiment",
    )
    out = {}
    for label, ref in orig["records"].items():
        f = exact["records"][label]
        p = replay["records"][label]
        baseline = checked_frames(a.stock / label, ref["engine"])
        changed = checked_frames(a.converted / label, f["engine"])
        prior = checked_frames(a.original / label, p["engine"])
        np.testing.assert_array_equal(baseline, prior)
        np.testing.assert_array_equal(baseline[:, :4], changed[:, :4])
        build.require(
            ref["inference"] == p["source"] == f["source"]
            and c.digest(a.stock / label / "system.prm") == p["prm"]
            and ref["engine"]["dump"] == p["engine"]["dump"]
            and bool(f["sites"]) == ref["rigid"] == (f["engine"]["dump"] != p["engine"]["dump"]),
            "Nonlocal frame change",
        )
        np.testing.assert_array_equal(np.array(p["thermo"])[[7, 8, 3]], ref["terms"])
        shifted = np.abs(np.array(f["normalized"]) - ref["normalized"])
        diff = abs(baseline[:, 4:] - changed[:, 4:])
        maximum = float(diff.max())
        old, new = ref["error"]["force"], f["error"]["force"]
        build.require(
            abs(old - maximum) <= new + 1.0e-12
            and new < 1.0e-4
            and (old >= 1.0e-4) == ref["rigid"]
            and shifted.max() < 1.0e-7,
            "Changed rigid result",
        )
        out[label] = dict(
            mode=ref["mode"],
            sites=f["sites"],
            prior=old,
            exact=new,
            atom_delta=maximum,
            energy_delta=float(shifted[0]),
            force_delta=float(shifted[1:].max()),
            terms_delta=float(np.max(np.abs(np.array(f["terms"]) - ref["terms"]))),
            component_count=int((diff >= 1.0e-4).sum()),
            atom_count=int((diff.max(axis=1) >= 1.0e-4).sum()),
        )
    summary = {}
    for mode in "JSP":
        entries = {k: v for k, v in out.items() if v["mode"] == mode}
        changed = {k: v for k, v in entries.items() if v["sites"]}
        baseline = [e["prior"] for e in changed.values()]
        summary[mode] = dict(
            n=len(entries),
            corrected=len(changed),
            atoms=sum(e["atom_count"] for e in changed.values()),
            before=max(baseline),
            median=float(np.median(baseline)),
            example=max(changed, key=lambda k: changed[k]["prior"]),
            after=max(e["exact"] for e in changed.values()),
            worst=max(e["exact"] for e in entries.values()),
            **{
                k: max(e[k] for e in entries.values())
                for k in ("atom_delta", "force_delta", "energy_delta", "terms_delta")
            },
        )
    print(summary)
    print(
        c.save(
            a.root / "records/compare.json",
            dict(
                records=out,
                summary=summary,
                program=c.digest(__file__),
                stock=STOCK,
                parity=UNCHANGED,
                exact=GRAPH,
                work=WORK,
                rules=RULES,
                frames=work["frames"] + tests["frames"],
                passed=len(out),
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "parent", "stock", "original", "converted"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
