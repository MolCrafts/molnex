"""Check the complete set of 48 repeat pilots against their initial observations."""

from __future__ import annotations

import argparse
from pathlib import Path

from nonbonded.identity import digest, read, save
from rank_speed import audit

ROUNDS = (
    "70eca984a21d584ff789034e2910f5be37b3af2613e107188db9e9250257dbb8",
    "d23233028b96f7809440ff166a808a53622ed36fe7044150dbb941eebe417987",
    "6005e98bf35928ebd3104eea80881df36df4ff155bd9f00cdfbf99bc3b27fa24",
)


def compare(root, store):
    previous = {}
    all_checks = {}
    for j, stamp in enumerate(ROUNDS, 1):
        tag = "pilot" + str(j)
        result = read(root / "evidence" / (tag + ".json"), stamp)
        original = read(store / tag / "index.json", result["index"])
        entries = original["records"]
        if (
            len(entries) != 14
            or (j > 1 and set(entries) != set(previous))
            or result["audit"] != digest(Path(audit.__file__))
        ):
            raise ValueError("Changed inputs")
        rows = {}
        for key, r in entries.items():
            src = store / tag / key
            files = dict(r["inputs"], **{"frames.dump": r["dump"], "log.lammps": r["log"]})
            if any(digest(src / f) != sig for f, sig in files.items()) or not r["passed"]:
                raise ValueError("Wrong source")
            a = audit.readout(src, r["trial"])
            if j == 1:
                previous[key] = (r, a)
            entry, ref = previous[key]
            if entry["inputs"] != r["inputs"] or entry["trial"] != r["trial"]:
                raise ValueError("Different attempts")
            check = audit.comparison(a, ref)
            if not check["passed"] or a[2]["cpu"] != result["records"][key]["cpu"]:
                raise ValueError(key)
            rows[key] = dict(
                equal_dump=entry["dump"] == r["dump"], errors=check["errors"], cpu=a[2]["cpu"]
            )
        cpu = min(t["cpu"] for t in rows.values())
        if (cpu >= audit.CPU) != result["cpu"] or (j == len(ROUNDS) and not result["passed"]):
            raise ValueError("Invalid final selection")
        print(
            tag,
            cpu,
            sum(t["equal_dump"] for t in rows.values()),
            max(max(t["errors"].values()) for t in rows.values()),
            flush=True,
        )
        all_checks[tag] = dict(audit=stamp, rows=rows, minimum=cpu)
    print(
        save(root / "evidence/repeat.json", dict(proofs=all_checks, source=digest(Path(__file__))))
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("store", type=Path)
    compare(**vars(p.parse_args()))
