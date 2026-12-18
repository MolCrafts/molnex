"""Paired assessment of both independent electronic quantities after prediction locking."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from field_response import common as c
from field_response.common import require
from recorded_sources import sources_for
from water_triples import audit, metrics
from water_triples import registry as r


def gather(root, rows, pin, approval, pieces):
    base = c.read(root / "records/electronic-probe.json", approval)
    header = base["header"]
    code = sources_for(root / "records/electronic-probe.json")
    require(
        header["lock"] == pin
        and header["analysis"] == r.signature(code)
        and header["electronic"]["source"] == code(Path(c.__file__).with_name("quantum.py"))
        and header["electronic"]["common"] == code(c.__file__)
        and header["electronic"]["threads"] == 1
        and base["parts"] == 0
        and base["part"] == 0
        and set(base["proofs"]) == {rows[0]["key"]},
        "Unapproved calibration",
    )
    n = len(pieces)
    proofs = dict(base["proofs"])
    for j, token in enumerate(pieces):
        doc = c.read(root / f"records/part-{j}-{n}.json", token)
        wanted = {v["key"] for v in rows[1:] if (v["number"] - 1) % n == j}
        require(
            doc["header"] == header
            and doc["part"] == j
            and doc["parts"] == n
            and doc["approval"] == approval
            and set(doc["proofs"]) == wanted,
            "Different split or electronic setup",
        )
        proofs.update(doc["proofs"])
    require(len(set(proofs.values())) == len(proofs) == 48, "Incomplete reference")
    checks = []
    targets = []
    for row in rows:
        key = row["key"]
        status = c.read(root / "qm" / (key + ".json"), proofs[key])
        pair, nums = audit.check(status, row, header)
        targets.append(pair)
        checks.append(nums)
    return np.asarray(targets), dict(
        proofs=proofs, maximum={k: max(v[k] for v in checks) for k in checks[0]}
    )


def run(root, pin, approval, pieces):
    rows = r.locked(root, pin)
    prior = r.predictions(root)["predictions"]
    y, provenance = gather(root, rows, pin, approval, pieces)
    vals = {
        m: np.array([[prior[z["key"]][m][k] for k in metrics.OUTCOMES] for z in rows])
        for m in r.ARMS
    }
    result = metrics.describe(y, vals)
    print(result["primary"])
    for name in r.ARMS:
        print(name, result["scores"][name]["mae"])
    print(
        c.save(
            root / "records/results.json",
            dict(
                lock=pin,
                pilot=approval,
                pieces=pieces,
                reference=y.tolist(),
                provenance=provenance,
                **result,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("pin")
    p.add_argument("approval")
    p.add_argument("pieces", nargs="+")
    run(**vars(p.parse_args()))
