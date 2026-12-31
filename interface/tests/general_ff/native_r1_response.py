"""Change only the polarizabilities in the 3B-69 native single-point protocol."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

import native_rank_three as driver
from native_rank import export
from nonbonded.identity import digest, read, save
from r1_response import generate, readout
from r1_response.readout import require
from rank_three import audit, design

CONTROL = "ad339896a3d456b546f56257db0a932ba38c9d4c125d99ec01713dce02b88730"


def changes(src, target, old, new, req):
    def load(base, record):
        inc = read(base / "inference.json", record["inference"])
        deck = read(base / "deck.json", inc["deck"])
        require(
            deck["steps"] == deck["network_calls_per_step"] == 0
            and inc["request"] == digest(base / "request.json")
            and read(base / "request.json") == req,
            "Wrong request",
        )
        return read(base / "parameters.json", deck["parameters"])

    a = load(src, old)
    b = load(target, new)
    delta = []
    for name, first in a["molecules"].items():
        second = b["molecules"][name]
        delta.extend((np.asarray(second.pop("alpha")) - first.pop("alpha")).tolist())
    require(a == b and len(delta) > 0 and np.isfinite(delta).all(), "Non-response change")
    for f in ("system.in", "system.key", "system.data"):
        require(digest(src / f) == digest(target / f), "Different engine input")

    def fixed(base):
        return [
            x
            for x in (base / "system.prm").read_text().splitlines()
            if not x.startswith("polarize ")
        ]

    require(fixed(src) == fixed(target), "Changed permanent parameters")
    diff = max(abs(new["terms"][i] - old["terms"][i]) for i in (0, 2))
    require(diff < 1.0e-9 and new["isolated"] == old["isolated"], "Unmatched permanent energy")
    return dict(max_alpha=float(max(abs(x) for x in delta)), permanent=diff)


def run(a):
    torch.set_num_threads(1)
    rows, catalog = design.inputs(a.existing, a.source)
    probe = design.pilot(rows, catalog)
    previous = read(a.existing / "records/P2-full.json", CONTROL)
    model_plan = generate.plan(a.weights, design.settings("P2"), [1, 6, 7, 8])
    checkpoint = read(a.root / "evaluation/scores.json", generate.EVIDENCE)
    require(
        checkpoint["manifest"] == generate.RELEASE
        and checkpoint["groups"]["test"]["passed"]
        and digest(a.binary) == design.data.ENGINE
        and digest(a.root / "evidence/spec.md") == readout.SPEC,
        "Unverified transfer protocol",
    )
    stamp = dict(
        parent=CONTROL,
        model=model_plan,
        spec=readout.SPEC,
        driver=digest(__file__),
        script=digest(driver.__file__),
        generator=digest(generate.__file__),
        writer=digest(export.__file__),
        selection=digest(generate.selection.__file__),
        design=digest(design.__file__),
        verify=digest(driver.validation.__file__),
        engine=digest(a.binary),
    )
    dest = a.dest
    dest.mkdir(parents=True, exist_ok=True)
    if a.stage == "pilot" and not (dest / "signature.json").exists():
        save(dest / "signature.json", stamp)
    require(read(dest / "signature.json") == stamp, "Signature changed")
    order = probe
    before = None
    if a.stage == "full":
        require(a.proof, "No pilot digest")
        before = read(a.root / "records/native-pilot.json", a.proof)
        require(before["signature"] == stamp and before["order"] == probe, "Wrong pilot")
        order = probe + [i for i in range(len(rows)) if i not in probe]
    model = generate.load(a.weights, model_plan)
    t = time.monotonic()
    cases = {}
    for i in order:
        row = rows[i]
        tag = row["tag"]
        parts = {}
        checks = {}
        for key, names, req, items in design.requests(row, catalog, "P2"):
            path = dest / tag / key
            entry = driver.unit(a, path, req, names, items, model_plan, model, True)
            prior = previous["cases"][tag]["parts"][key]
            checks[key] = changes(
                a.reference / tag / key / "input", path / "input", prior, entry, req
            )
            parts[key] = entry
        result = audit.parity(parts, "P2")
        cases[tag] = dict(parts=parts, checks=checks, summary=result)
        if before and i in probe:
            require(before["cases"][tag] == cases[tag], "Pilot mismatch")
        print(tag, len(cases), round(time.monotonic() - t, 2), result["nonadditive"], flush=True)
    f = a.root / "records" / ("native-" + a.stage + ".json")
    require(not f.exists(), "Refuse overwrite")
    print(save(f, dict(signature=stamp, pilot=a.proof, order=order, cases=cases)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "existing", "source", "reference", "weights", "dest", "binary"):
        p.add_argument(k, type=Path)
    p.add_argument("stage", choices=["pilot", "full"])
    p.add_argument("--proof")
    run(p.parse_args())
