"""Sensitivity to geometry and density variations, with inference and teacher paths separate."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from axis_support import census as axis
from field_response import common as c
from field_response.common import require
from molecular_anchor import data, evaluate, graph
from molecular_anchor import operator as op
from native_quadrupole import projection
from symmetry_filter import calibrate, census, smooth

PILOT = "4a9797c74aa6e6f4cd16b5f58d29f2fe9819f1f38802a7d7ede964ba94ee1463"


def signature():
    return dict(analysis=c.digest(__file__), operators=calibrate.signature(), pilot=PILOT)


def rmsdelta(x):
    return float(np.linalg.norm(x))


def compare(sm, raw, b, shakes, delta):
    correction = b @ (sm.a @ raw)
    out = dict(
        gain=float(np.linalg.norm(b, 2)),
        local=rmsdelta(correction),
        visible=rmsdelta(sm.a @ correction),
    )
    for k, (other, new_b) in shakes.items():
        out["geometry_" + k] = rmsdelta(new_b @ (other.a @ raw) - correction)
        out["teacher_" + k] = rmsdelta(new_b @ delta[0] - b @ delta[0])
    target_shift = b @ delta[0]
    residual = sm.a @ target_shift - delta[0]
    out.update(
        dipole=rmsdelta(residual[:3]),
        quadrupole=rmsdelta(residual[3:]),
        teacher_norm=rmsdelta(target_shift),
        max_coeff=float(abs(sm.transform @ target_shift).max()),
    )
    if len(delta) > 2:
        spread = delta[1:] @ b.T
        out["spread"] = float(np.linalg.norm(spread, axis=1).max())
        out["mu_spread"] = float(abs((sm.transform @ spread.T)[:, :2, :]).max())
        out["theta_spread"] = float(abs((sm.transform @ spread.T)[:, 2:, :]).max())
    return out


def one(item, stats, w, source, target, rng):
    row, x, h, eq = item
    sm = data.build(item, stats)
    check = calibrate.matrix(sm.a)
    realized, weights = smooth.predict(item, stats, w)
    val = axis.native_error(projection.render(realized, x), x, rng)
    raw = sm.raw(w)
    for name, d in (("direct", raw), ("projected", sm.projector @ raw)):
        np.testing.assert_allclose(sm.emit(d), source["coefficients"][name], atol=1e-10, rtol=0)
    b = smooth.inverse(torch.from_numpy(sm.a)).numpy()
    np.testing.assert_allclose(sm.emit(b @ (sm.a @ raw)), realized["coeff"], atol=1.0e-10, rtol=0)
    delta = census.deltas(target, sm)
    shaken = {}
    direction = rng.normal(size=x.shape)
    direction /= np.sqrt(np.mean(direction**2))
    for k, scale in (("small", 1.0e-5), ("large", 1.0e-3)):
        z = x + scale * direction
        op2 = data.build((row, z, h, eq), stats)
        require(
            np.array_equal(sm.features, op2.features) and np.array_equal(sm.base, op2.base),
            "Geometry entered static features",
        )
        shaken[k] = op2
    old = compare(sm, raw, sm.inverse, {k: (m, m.inverse) for k, m in shaken.items()}, delta)
    new = compare(
        sm,
        raw,
        b,
        {k: (m, smooth.inverse(torch.from_numpy(m.a)).numpy()) for k, m in shaken.items()},
        delta,
    )
    y = op.measured(realized, x)
    expect = sm.origin + sm.a @ (b @ (sm.a @ raw))
    np.testing.assert_allclose(expect, y, atol=1e-9, rtol=0)
    require(
        val < 1e-6
        and new["gain"] <= smooth.GAIN + 1e-10
        and new["local"] < old["local"] + 1e-8
        and new.get("spread", 0.0) <= smooth.GAIN * np.linalg.norm(delta[1:], axis=1).max() + 1e-7,
        "Unstable readout",
    )
    return dict(coeff=realized["coeff"], moments=y.tolist(), parameters=weights), dict(
        previous=old, bounded=new, check=check, axis=val
    )


def summarize(group):
    out = {}
    for m in ("previous", "bounded"):
        items = [r[m] for r in group]
        keys = set.union(*(set(r) for r in items))
        out[m] = {k: evaluate.dist([r[k] for r in items if k in r]) for k in sorted(keys)}
    out.update(
        graphs=len(group),
        native=max(r["axis"] for r in group),
        svd=max(r["check"]["svd"] for r in group),
    )
    return out


def run(root, parent, contacts, prior):
    d = c.read(root / "records/calibration.json", PILOT)
    require(
        d["signature"] == calibrate.signature() and d["compiler"] == dict(graphs=1, breaks=0),
        "Missing pilot",
    )
    all_graphs = c.read(root / "records/symmetry.json", calibrate.CENSUS)["diagnostics"]
    sources, w, stats, models, labels = census.load(root, parent, contacts, prior)
    tables = {}
    records = {}
    rng = np.random.default_rng(10901)
    for tag, item in sources.items():
        phase, target = labels[tag]
        table, record = one(item, stats, w, models[tag], target, rng)
        tables[tag] = table
        records[tag] = dict(phase=phase, ill=bool(all_graphs[tag]["weak"]), **record)
        if len(tables) % 64 == 0:
            print(len(tables), flush=True)
    totals = {}
    for phase in graph.COUNT:
        keys = [k for k, v in records.items() if v["phase"] == phase]
        batch = [records[k] for k in keys]
        measured = np.asarray([tables[k]["moments"] for k in keys])
        targets = np.asarray([data.target(labels[k][1]) for k in keys])
        previous = np.asarray([models[k]["moments"]["projected"] for k in keys])
        group = summarize(batch)
        group.update(
            ill=summarize([r for r in batch if r["ill"]]),
            regular=summarize([r for r in batch if not r["ill"]]),
            moments=evaluate.norm(measured - targets),
            cost=evaluate.norm(measured - previous),
        )
        totals[phase] = group
        print(
            phase,
            group["previous"]["spread"]["maximum"],
            group["bounded"]["spread"]["maximum"],
            group["previous"]["geometry_small"]["maximum"],
            group["bounded"]["geometry_small"]["maximum"],
        )
    token = c.save(root / "records/tables.json", tables)
    print(
        c.save(
            root / "records/stability.json",
            dict(
                tables=token,
                signature=signature(),
                records=records,
                summary=totals,
                production=False,
            ),
        )
    )


def locked(root, pin):
    d = c.read(root / "records/stability.json", pin)
    require(d["signature"] == signature() and not d["production"], "Unknown bounded readout")
    return c.read(root / "records/tables.json", d["tables"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "parent", "contacts", "prior"):
        p.add_argument(k, type=Path)
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
