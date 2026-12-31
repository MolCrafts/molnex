"""Bind only training-side electrostatic targets, never total energies or held-out pairs."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from cloud_fit.diagnostics import DEV, SPEC
from generalization import references
from generalization.geometry import pull
from generalization.joining import GEOMETRY
from nonbonded.identity import digest, read, save

PROTOCOL = "2f0188b31e09cd74252e715746bfd167ace256eab44369fbd5ec8147f64ec89e"
SITE_GEOM = "e4fc8672a97b5fca536ddd6c20c0e91f3ec075f2a6164248bd20aaa68708ed66"


def assemble(a, labels):
    org = a["domain"]
    if org.sum() != len(a["original"]) or (~org).sum() != len(a["sapt_es"]):
        raise ValueError("Unverified domain lengths")
    y = np.full(len(org), np.nan)
    y[~org] = a["sapt_es"]
    for name, flag in (("fit", False), ("dev", True)):
        pick = org & (a["dev"] == flag)
        term = labels[name]
        np.testing.assert_array_equal(a["original"][a["dev"][org] == flag], term["original"])
        y[pick] = term["coulomb"]
    if not np.isfinite(y).all():
        raise ValueError("Missing label")
    a["y"] = y
    mass = np.zeros(len(y))
    stats = {}
    for name, flag in (("fit", False), ("dev", True)):
        for domain, b in (("des", False), ("new", True)):
            valid = a["valid"] & (a["dev"] == flag) & (org == b)
            p = a["pair"][valid]
            groups = np.bincount(p)
            n = np.count_nonzero(groups)
            mass[valid] = 0.5 / (n * groups[p])
            if not np.isclose(mass[valid].sum(), 0.5, rtol=0, atol=1.0e-12):
                raise ValueError("Invalid mass")
            vals = y[valid]
            stats[name + "_" + domain] = dict(
                frames=int(valid.sum()),
                pairs=int(n),
                contacts=int(a["n"][valid].sum()),
                target=[float(vals.min()), float(vals.max())],
                mae=float(np.mean(abs(vals - a["cp"][valid]))),
            )
    a["mass"] = mass
    return stats


def join(root, work, qm):
    if (
        digest(work / "evidence/training.md") != PROTOCOL
        or digest(work / "evidence/acceptance.md") != SPEC
    ):
        raise ValueError("Protocol changed")
    status = read(root / "qm/manifest.json", qm)
    h = read(root / "cache/fitting.json")
    if not (
        h["qm"] == qm
        and h["inputs"] == GEOMETRY
        and h["parts"]["dev"] == DEV
        and h["parts"] == {k: status["partitions"][k] for k in ("fit", "dev")}
    ):
        raise ValueError("Different domain or reference")
    labels = {s: references.extract(root, s, h["parts"][s]) for s in ("fit", "dev")}
    meta, a = pull(work / "cache", "geometry", SITE_GEOM)
    proof = read(
        work / "verify/cache/geometry.json",
        "e43d69bf109746da9bee01183a11d2daf7270c19142813d3337ad7a4f321f0a7",
    )
    if dict(meta, readout=digest(Path(__file__).with_name("sites.py"))) != proof:
        raise ValueError("Different 31B readout or features")
    if meta["records"] != h["records"] or meta["spec"] != SPEC:
        raise ValueError("Changed pair identifiers")
    stats = assemble(a, labels)
    for k, v in meta["stats"].items():
        if any(stats[k][key] != count for key, count in v.items()):
            raise ValueError(k)
    dst = work / "cache/fitting.npz"
    np.savez(dst, **{k: v for k, v in a.items() if k not in ("sapt_es", "original")})
    print(stats, flush=True)
    print(
        save(
            dst.with_suffix(".json"),
            dict(
                protocol=PROTOCOL,
                source=digest(Path(__file__)),
                geom=SITE_GEOM,
                references=h["parts"],
                qm=qm,
                arrays=digest(dst),
                stats=stats,
                units=dict(r="angstrom", k="angstrom^-1", mu="D", y="kcal/mol", q="e"),
                records=meta["records"],
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("qm")
    join(**vars(p.parse_args()))
