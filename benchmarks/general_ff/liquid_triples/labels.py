"""Evaluate the single-thread isolated reference after the complete prediction set is locked."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

from field_response import common as c
from field_response.common import require
from liquid_triples import seal
from water_triples import audit
from water_triples import reference as qm
from water_triples import registry as r


def run(root, pin, approval, parts, part):
    start = perf_counter()
    rows = seal.locked(root, pin)
    require(
        qm.lib.num_threads() == 1
        and c.digest(qm.ex.__file__) == r.QM90
        and c.digest(qm.quantum.__file__) == r.SOLVER
        and qm.ex.s.KCAL == r.KCAL,
        "Changed electronic convention",
    )
    meta = dict(
        lock=pin,
        analysis=seal.signature(),
        electronic=qm.quantum.header(seal.GEOMETRY),
        counterpoise="all seven subsets in the trimer basis, fixed ABC grid, all auxiliary centers",
    )
    probe = root / "records/electronic-probe.json"
    if approval:
        base = c.read(probe, approval)
        require(
            base["header"] == meta
            and 0 <= part < parts <= 8
            and base["parts"] == 0
            and set(base["proofs"]) == {rows[0]["key"]},
            "Wrong pilot or partition",
        )
        init = c.read(root / "qm" / (rows[0]["key"] + ".json"), base["proofs"][rows[0]["key"]])
        audit.check(init, rows[0], meta)
        cases = [row for row in rows[1:] if (row["number"] - 1) % parts == part]
        output = root / f"records/part-{part}-{parts}.json"
    else:
        require(part == parts == 0, "First calibrate the fixed trimer")
        cases = rows[:1]
        output = probe
    require(not output.exists(), "Cannot replace accepted reference")
    (root / "qm").mkdir(exist_ok=True)
    proofs = {}
    checks = {}
    for row in cases:
        name = row["key"]
        path = root / "qm" / (name + ".json")
        current = c.read(path) if path.exists() else qm.compute(row, meta)
        _, checks[name] = audit.check(current, row, meta)
        proofs[name] = c.digest(path) if path.exists() else qm.commit(path, current)
        print(
            "verified",
            name,
            len(proofs),
            len(cases),
            round(perf_counter() - start, 1),
            checks[name],
            flush=True,
        )
    print(
        qm.commit(
            output,
            dict(
                header=meta, part=part, parts=parts, approval=approval, proofs=proofs, checks=checks
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("pin")
    p.add_argument("--approval")
    p.add_argument("--parts", type=int, default=0)
    p.add_argument("--part", type=int, default=0)
    run(**vars(p.parse_args()))
