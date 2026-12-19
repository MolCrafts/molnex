"""Screen pinned graph and coordinate records independently of all field residuals."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

from chemistry import mapped_mol
from field_response import common as c
from nitrogen_transfer import forecast
from permanent_export import coordinates
from pyramidal import observations as obs

SPEC = "9dab6a5ee8b7c9863e37d8821819ba923ec49c71d8a8d46cfde28ac2625af372"
GUARD = "3fb14890f9a55928f2613f17fe057f1d54763a3edf2fa6df68bd7d5263c76c2d"


def record(r, x, sites):
    m = mapped_mol(r["smiles"])
    z = [a["atomic_number"] for a in m.atoms]
    e = [[b.itom.row, b.jtom.row] for b in m.bonds]
    issues = coordinates.inspect(z, e, x)
    bonded = {i for entry in issues if entry["problem"] == "long bond" for i in entry["maps"]}
    contact = {
        i
        for entry in issues
        if entry["problem"] == "short nonbonded contact"
        for i in entry["maps"]
    }
    used = {i for entry in issues for i in entry["maps"]}
    return dict(
        group=r["group"],
        shard=r["shard"],
        family=sites[0][0],
        issues=issues,
        shared=sorted(bonded & contact),
        local=bool(used.intersection(i + 1 for s in sites for i in s[1:])),
        nitrogen=bool(used.intersection(s[1] + 1 for s in sites)),
    )


def summarize(items):
    bad = {k: v for k, v in items.items() if v["issues"]}
    counts = Counter(v["family"] for v in bad.values())
    types = Counter(issue["problem"] for row in bad.values() for issue in row["issues"])
    return dict(
        n=len(items),
        flagged=len(bad),
        family=dict(counts),
        types=dict(types),
        shared=sum(bool(v["shared"]) for v in bad.values()),
        local=sum(v["local"] for v in bad.values()),
        nitrogen=sum(v["nitrogen"] for v in bad.values()),
        rows=bad,
    )


def run(a):
    c.require(
        c.digest(a.root / "evidence/spec.md") == SPEC
        and c.digest(coordinates.__file__) == GUARD,
        "Different screening policy",
    )
    output = dict(program=c.digest(__file__), spec=SPEC, guard=GUARD, post_hoc=True)
    for part, n in (("train", 6641), ("held", 1035)):
        rows = obs.lookup(a.study, part)
        c.require(len(rows) == n, "Different candidate pool")
        with ExitStack() as stack:
            files = obs.datafiles(stack, a.raw, rows)
            results = {}
            for r in rows:
                uid = r["uid"]
                xyz = files[r["shard"]][uid]["coords"][:].astype(float)
                results[uid] = record(r, xyz, r["sites"])
            c.require(len(results) == n, "Repeated identifier")
        output[part] = summarize(results)
        print(part, {k: v for k, v in output[part].items() if k != "rows"})
    cases = {}
    for r in forecast.panel(a.direct):
        for label, xyz in forecast.inputs(r):
            cases[r["uid"] + "_" + label] = record(r, xyz, [r["site"]])
    c.require(len(cases) == 134, "Missing independent label")
    output["direct"] = summarize(cases)
    print("direct", output["direct"]["flagged"])
    print(c.save(a.root / "records/scan.json", output))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("study", "raw", "direct", "root"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
