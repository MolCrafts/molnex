"""Summarize paired frozen-frame differences without pooling the two ensembles."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from fixed_fit.contract import require
from liquid_check import system as water
from nonbonded.identity import digest, read, save
from source_placement import placement as m
from water_terms import cases

CONTRASTS = ("Q-B", "O-B", "H-B", "O-H", "O-Q", "H-Q")
NAMES = ("pressure", "perm_pressure_shift", "induction", "permanent")


def summarize(rows):
    out = {}
    for arm in (*m.LABELS, *CONTRASTS):
        stats = {}
        for key in NAMES:
            v = np.array(
                [z[arm[0]][key] - (z[arm[-1]][key] if len(arm) > 1 else 0.0) for z in rows]
            )
            require(np.isfinite(v).all(), "Missing value")
            stats[key] = dict(
                mean=float(v.mean()),
                min=float(v.min()),
                max=float(v.max()),
                positive=int((v > 0).sum()),
            )
        out[arm] = stats
    return out


def pool(out, root, trials, controls, proofs):
    target = out / "records/results.json"
    require(not target.exists() and digest(out / "evidence/spec.md") == m.SPEC, "Changed contract")

    def load(name, tag, sig):
        return read(out / f"records/{name}-{tag}.json", sig)

    tags = [f"{s}-{n}" for s in ("S", "P") for n in water.SEEDS]
    h = None
    probes = {}
    for tag, sig in zip(("S-137", "P-137"), controls, strict=True):
        z = load("pilot", tag, sig)
        if h is None:
            h = z["header"]
        require(z["passed"] and z["header"] == h and z["sample"] == tag, "Unrelated preflight")
        probes[tag] = z
    require(h["model"] == digest(m.__file__) and h["spec"] == m.SPEC, "Changed implementation")
    data = {}
    fd = []
    evidence = set()
    for tag, (label, stamp, origin) in zip(tags, proofs, strict=True):
        doc = load("batch", tag, stamp)
        require(
            doc["header"] == h
            and doc["passed"]
            and doc["sample"] == label == tag
            and doc["origin"] == origin
            and doc["pilot"] == controls,
            "Wrong input",
        )
        parent = read(root / f"records/terms-{tag}.json", origin)
        require(
            parent["verified"]
            and set(doc["cases"])
            == set(parent["rows"])
            == {f"{tag}-{step}" for step in cases.STEPS},
            "Wrong frame list",
        )
        rows = {}
        for slot, r in doc["cases"].items():
            v = probes.get(tag, {}).get("cases", {}).get(slot)
            require(set(r) == set(m.LABELS), "Missing assignment")
            for arm, item in r.items():
                require(set(item["ticks"]) == {"0"}, "Extra batch offset")
                record = item
                if v:
                    record = v[arm]
                    require(
                        record["ticks"]["0"] == item["ticks"]["0"]
                        and record["observed"] == item["observed"]
                        and len(record["ticks"]) == 5
                        and len(record["probe"]) == 3,
                        "Pilot disagreement",
                    )
                    fd.extend(record["probe"].values())
                for tick, vals in record["ticks"].items():
                    for field, row in vals.items():
                        name = f"{slot}-{arm}-{field}{int(tick):+d}"
                        base = trials / name
                        status = read(base / "status.json", row["status"])
                        require(
                            status["pass_native"]
                            and status["exit"] == 0
                            and status["approval"] == origin
                            and status["trial"]["name"] == name
                            and status["trial"]["spec"] == m.SPEC
                            and all(
                                digest(base / p) == sig
                                for p, sig in (status["inputs"] | status["outputs"]).items()
                            ),
                            "Invalid trial " + name,
                        )
                        evidence.add(name)
            rows[slot] = {k: v["observed"] for k, v in r.items()}
        data[tag] = rows
    require(
        len(evidence) == 448 and len(fd) == 24 and all(x["ok"] for x in fd), "Incomplete controls"
    )
    per = {tag: summarize(list(v.values())) for tag, v in data.items()}
    combined = {
        mode: summarize([z for tag, v in data.items() if tag.startswith(mode) for z in v.values()])
        for mode in ("S", "P")
    }
    for mode, block in combined.items():
        print(
            mode,
            [
                (k, round(v["pressure"]["mean"]), round(v["perm_pressure_shift"]["mean"]))
                for k, v in block.items()
            ],
        )
    print(
        save(
            target,
            dict(
                spec=m.SPEC,
                driver=digest(__file__),
                inputs=proofs,
                pilots=controls,
                header=h,
                frames=data,
                seed=per,
                source=combined,
                count=len(evidence),
                max_error=max(abs(v["error"]) for v in fd),
                max_spread=max(v["spread"] for v in fd),
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("out", "root", "trials"):
        p.add_argument(key, type=Path)
    p.add_argument("--controls", nargs=2, required=True)
    p.add_argument("--proofs", nargs=3, action="append", required=True)
    pool(**vars(p.parse_args()))
