"""Unpack one native diagnostic case from a verified water bundle. Standard library only."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

INPUTS = {"system.data", "system.prm", "system.key", "system.table", "system.in"}
STEPS = range(36864, 65537, 4096)


def materialize(base, case, out):
    if (
        not re.fullmatch(r"[SP]-(137|1137|2137)-[0-9]{5}-(SS|SP|PS|PP|S0|S1|P0|P1)", case)
        or int(case.split("-")[2]) not in STEPS
    ):
        raise ValueError("Expected a case such as P-137-36864-PS")
    proof = base / "snapshots" / case / "status.json"
    meta = json.loads(proof.read_bytes())
    stamps = meta["inputs"]
    if (
        meta["trial"]["name"] != case
        or meta["trial"]["steps"] != 0
        or meta["exit"] != 0
        or not meta["pass_native"]
        or set(stamps) != INPUTS
    ):
        raise ValueError("Unexpected native case")
    data = {}
    for k, v in stamps.items():
        if not re.fullmatch("[0-9a-f]{64}", v):
            raise ValueError("Unexpected hash")
        raw = (base / "assets" / v).read_bytes()
        if hashlib.sha256(raw).hexdigest() != v:
            raise ValueError("Changed input: " + k)
        data[k] = raw
    if re.findall(rb"^run\s+(\d+)\s*$", data["system.in"], flags=re.M) != [b"0"]:
        raise ValueError("Expected a static input")
    out.mkdir(parents=True, exist_ok=False)
    for k, v in data.items():
        (out / k).write_bytes(v)
    return stamps


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", help="e.g. P-137-36864-PS")
    p.add_argument("out", type=Path)
    a = p.parse_args()
    materialize(Path(__file__).resolve().parent, a.case, a.out)
    print("Five native inputs verified in", a.out)
