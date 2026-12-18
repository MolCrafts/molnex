"""Recreate all 117 requests using only a standalone exporter and the v3 weights."""

from __future__ import annotations

import argparse
import sys
from itertools import groupby
from pathlib import Path

import numpy as np

SOURCE = "19efc31f43b0b65d4e4850d7b343e5ec70ce347380c1fdbd2f4d6788b3164707"
HELD = "4d171baf344c5b4dae3fba26c268ea06ce64bbff9f0ef8438325c88099fcf51c"
PROBES = "69f18156fa7cb109e2e80f0ee8d315862b3b5fd8ada74f794a40c863f7842bc3"
SCAN = "01450e0fe906200e1bb029a3c9d028fd8b8b4e8dc247452c8e32337cf7da5a85"
WATER = "[O:1]([H:2])[H:3]"


def request(entry, rank, enabled):
    return dict(
        templates=dict(target=entry["smiles"], water=WATER),
        permanent_rank=rank,
        nh2=enabled,
        polarization=False,
        penetration=False,
        short_range="off",
    )


def geometry(case):
    rows = []
    start = 0
    for name, source in zip(("target", "water"), case["source"], strict=True):
        z = source["z"]
        atoms = [[i + 1, k, *case["initial"][start + i]] for i, k in enumerate(z)]
        rows.append(dict(template=name, atoms=atoms[::-1]))
        start += len(z)
    return dict(steps=0, instances=rows)


def compare(row, other):
    if set(row) != set(other):
        raise ValueError("Unsupported table keys")
    maximum = 0.0
    for k, v in row.items():
        if k in ("q", "coeff", "gamma"):
            np.testing.assert_allclose(v, other[k], atol=1e-10, rtol=0.0)
            maximum = max(maximum, float(np.max(np.abs(np.subtract(v, other[k])))))
        elif v != other[k]:
            raise ValueError(("Graph or indexing changed", k))
    return maximum


def run(a):
    sys.path.insert(0, str(a.stage))
    import permanent_ff as cli

    cli.setup()
    from field_response import common as c
    from medium import shards
    from permanent_export import infer, render, tables, topology

    spec = c.read(a.stage / "sources.json", SOURCE)
    c.require(
        all(c.digest(a.stage / k) == v for k, v in spec["files"].items())
        and all(
            Path(m.__file__).resolve().is_relative_to(a.stage)
            for m in [cli, c, topology, infer, tables, render, shards]
        ),
        "Unexpected code origin",
    )
    fixture = a.study / "evidence/probes1"
    probe = c.read(fixture / "proof.json", PROBES)
    known = c.read(fixture / "record.json", probe["decks"])
    labels = {v["group"]: v for v in c.read(a.study / "evidence/held2.json", HELD)["rows"]}
    blocked = {
        r["group"] for r in c.read(a.audit / "records/scan.json", SCAN)["held"]["rows"].values()
    }
    c.require(len(known) == 504 and len(blocked) == 1, "Unrecognized sample")
    source = infer.Source(a.kit / "weights", a.stage / "weights")
    a.dest.mkdir()
    results = {}

    def group(label):
        return tuple(probe["cases"][label]["composition"])

    tiers = 0
    for elements, series in groupby(sorted(probe["cases"], key=group), key=group):
        tags = list(series)
        for rank in (0, 1, 2):
            modes = [False, True] if rank else [False]
            net = None
            for active in modes:
                for tag in tags:
                    label = probe["cases"][tag]["group"]
                    top = topology.decode(request(labels[label], rank, active))
                    c.require(tuple(top.elements) == elements, "Element union differs")
                    plan = infer.plan(top, source)
                    if net is None:
                        net, _ = infer.restore(top, source, plan)
                        tiers += 1
                    extra = (
                        np.asarray(c.read(source.path("nh2.json"), topology.GAMMA)["coefficients"])
                        if active
                        else None
                    )
                    data = infer.predict(top, net, extra)
                    stem = tag + f"-r{rank}"
                    folder = a.dest / "tables" / (stem + ("-on" if active else "-off"))
                    token = tables.write(folder, top, data)
                    top, data, _ = tables.read(folder)
                    names = ["point"] if rank == 0 else (["off"] if not active else ["on", "swap"])
                    if rank == 2 and active:
                        names += ["minus", "plus"]
                    for suffix in names:
                        name = stem + "-" + suffix
                        case = c.read(fixture / name / "deck.json", known[name])
                        peak = max(
                            compare(data["tables"][top.refs[k]], v)
                            for k, v in zip(("target", "water"), case["source"], strict=True)
                        )
                        item = dict(
                            table=token,
                            location=folder.name,
                            source=known[name],
                            peak=peak,
                            blocked=label in blocked,
                        )
                        for engine in ("stock", "graph"):
                            if engine == "graph" and (not rank or suffix in ("minus", "plus")):
                                continue
                            target = a.dest / engine / name
                            target.mkdir(parents=True)
                            try:
                                deck = render.render(
                                    target, top, data, geometry(case), engine, token
                                )
                            except ValueError as exc:
                                c.require(
                                    label in blocked
                                    and "geometry conflicts" in str(exc)
                                    and not list(target.iterdir()),
                                    (name, str(exc)),
                                )
                                item[engine] = dict(rejected=str(exc))
                            else:
                                c.require(
                                    label not in blocked and deck["parameters"] == token,
                                    "Unexpected success",
                                )
                                item[engine] = dict(deck=c.digest(target / "deck.json"))
                        results[name] = item
            del net
        print(elements, len(results), tiers, flush=True)
    c.require(known.keys() == results.keys(), "Missing assessment")
    summary = dict(
        cases=len(results),
        tiers=tiers,
        peak=max(v["peak"] for v in results.values()),
        blocked=sum(v["blocked"] for v in results.values()),
        stock=sum("deck" in v["stock"] for v in results.values()),
        graph=sum("deck" in v.get("graph", {}) for v in results.values()),
    )
    print(summary)
    print(
        c.save(
            a.dest / "record.json",
            dict(
                source=SOURCE,
                program=c.digest(__file__),
                probes=PROBES,
                audit=SCAN,
                summary=summary,
                results=results,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("kit", "stage", "study", "audit", "dest"):
        p.add_argument(name, type=Path)
    run(p.parse_args())
