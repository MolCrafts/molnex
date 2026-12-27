"""Replay four fixed response diagnostics with MolPy and unmodified LAMMPS."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

import native_angle_release as engine
import native_r1_response as parent
import native_rank_three as driver
from field_response import common as c
from field_response import data, induced, rewrite
from rank_three import audit, design


def replay(binary, path, src, old, req, names, info, graphs, solutions, mode, token):
    proof = path / "result.json"
    out = path / "input"
    if proof.exists():
        record = driver.inspect(path, req, names, info)
        c.require(c.read(proof) == record, "Different native result")
        override = c.read(out / "inference.json", record["inference"])["site_override"]
        c.require(
            override["reference_input"] == old["inference"]
            and override["solutions"] == token
            and override["mode"] == mode
            and override["additional_graph_calls"] == 0,
            "Incorrect reuse",
        )
    else:
        deck = rewrite.render(src, out, old, req, names, info, graphs, solutions, mode, token)
        _, outputs = engine.engine_case(binary, out, path / "engine", deck["files"], 1)
        record = driver.inspect(path, req, names, info)
        c.require(
            record["log"] == outputs["log"] and record["frames"] == outputs["dump"],
            "LAMMPS output changed",
        )
        c.save(proof, record)
    return record, parent.changes(src, out, old, record, req)


def run(a):
    torch.set_num_threads(1)
    rows, catalog = design.inputs(a.existing, a.source)
    probe = design.pilot(rows, catalog)
    previous = c.read(a.parent / "records/native-full.json", data.NATIVE)
    old = previous["signature"]
    graphs, solutions = rewrite.inputs(a.root, a.solutions)
    stamp = dict(
        spec=c.SPEC,
        native=data.NATIVE,
        solutions=a.solutions,
        source=c.digest(__file__),
        rewrite=c.digest(rewrite.__file__),
        driver=c.digest(driver.__file__),
        runner=c.digest(engine.__file__),
        parent=c.digest(parent.__file__),
        inspect=c.digest(driver.validation.__file__),
        writer=c.digest(rewrite.export.__file__),
        engine=c.digest(a.binary),
        design=c.digest(design.__file__),
        audit=c.digest(audit.__file__),
    )
    c.require(
        stamp["engine"] == old["engine"] == design.data.ENGINE
        and old["driver"] == stamp["parent"]
        and old["script"] == stamp["driver"]
        and old["writer"] == stamp["writer"]
        and old["verify"] == stamp["inspect"]
        and old["design"] == stamp["design"]
        and old["model"]["settings"] == design.settings("P2"),
        "Changed parent protocol",
    )
    a.work.mkdir(parents=True, exist_ok=True)
    sign = a.work / "signature.json"
    if a.stage == "pilot" and not sign.exists():
        c.save(sign, stamp)
    c.require(c.read(sign) == stamp, "Changed release")
    before = None
    order = probe
    if a.stage == "full":
        c.require(a.approval, "Missing pilot")
        before = c.read(a.root / "records/native-pilot.json", a.approval)
        c.require(before["signature"] == stamp and before["order"] == probe, "Changed pilot")
        order = probe + [i for i in range(len(rows)) if i not in probe]
    else:
        c.require(not a.approval, "Pilot takes no approval")
    start = time.monotonic()
    cases = {}
    for i in order:
        row = rows[i]
        tag = row["tag"]
        cases[tag] = {}
        for mode in induced.ARMS:
            parts = {}
            checks = {}
            for key, names, req, _ in design.requests(row, catalog, "P2"):
                src = a.reference / tag / key / "input"
                path = a.work / mode / tag / key
                parts[key], checks[key] = replay(
                    a.binary,
                    path,
                    src,
                    previous["cases"][tag]["parts"][key],
                    req,
                    names,
                    old["model"],
                    graphs,
                    solutions,
                    mode,
                    a.solutions,
                )
            cases[tag][mode] = dict(parts=parts, checks=checks, summary=audit.parity(parts, "P2"))
        if before and i in probe:
            c.require(cases[tag] == before["cases"][tag], "Pilot replay mismatch")
        print(len(cases), tag, round(time.monotonic() - start, 1), flush=True)
    print(
        c.save(
            a.root / "records" / ("native-" + a.stage + ".json"),
            dict(signature=stamp, order=order, cases=cases, pilot=a.approval),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "existing", "source", "parent", "reference", "work", "binary"):
        p.add_argument(k, type=Path)
    p.add_argument("solutions")
    p.add_argument("stage", choices=["pilot", "full"])
    p.add_argument("--approval")
    run(p.parse_args())
