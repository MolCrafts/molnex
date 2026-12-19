"""Separate single-source response from work between spatially allowed partners."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from field_response import common as c
from field_response.common import require
from local_readout import calibrate as cal
from local_readout import physics as p
from site_fields import analyze, bounds

SPEC = "2f8f7ecbbc1d9a88242670bb39db5630724e87dd395f4d2a8515337570f66d3a"
READOUT = "aa1c474972a725e092c306ff4c9a8c523f536e34fdb7eecd08eab455555e01ca"
PROGRAMS = (
    "da19c406d71420cf34a33450fe4ed3b0c606394bc85d77b9051dd55602ce9805",
    "bccc72356a9a5a6c16fb7f71d594eeb23097c3c53d7257f4b8bc3ba24bfaa21e",
)
NEW = ("separate", "cross", "allowed")
ALL = ("joint", *NEW)
HOLE = 1.45
OXYGEN = 2.40


def partner_distances(x):
    require(x.shape == (8, 3, 3) and np.isfinite(x).all(), "Expected eight finite waters")
    r = x[:, None, :, None] - x[None, :, None, :]
    norm = np.linalg.norm(r, axis=-1)
    return norm.min((2, 3)), norm[:, :, 0, 0]


def filters(sets, name, minimum=OXYGEN):
    require(name in ALL and len(sets) == 3 and minimum >= 0, "Invalid source policy")
    masks = [np.ones((3, 3), bool)]
    for x in sets:
        nearest, oo = partner_distances(x)
        keep = (
            (nearest >= HOLE) & (oo >= minimum)
            if name in ("separate", "allowed")
            else np.ones_like(oo, bool)
        )
        np.fill_diagonal(keep, name in ("joint", "separate"))
        require(
            np.array_equal(keep, keep.T) and np.triu(keep, 1).any(),
            "Empty or asymmetric response support",
        )
        masks.append(keep)
    return tuple(masks)


def partition(sets, errors):
    out = []
    for x, r in zip(sets, errors, strict=True):
        closest, oo = partner_distances(x)
        upper = np.triu(np.ones_like(oo, bool), 1)
        denom = np.sum(r[upper] ** 2)
        require(denom > 0, "Zero cross residual")
        summary = []
        for minimum in (0.0, 2.0, 2.2, 2.4, 2.6, 2.8, 3.0):
            conflict = upper & ((closest < HOLE) | (oo < minimum))
            summary.append(
                dict(
                    minimum=minimum,
                    pairs=int(conflict.sum()),
                    fraction=float(np.sum(r[conflict] ** 2) / denom),
                )
            )
        out.append(
            dict(
                oo_min=float(oo[upper].min()),
                minimum=float(closest[upper].min()),
                diagonal=float(np.sum(np.diag(r) ** 2)),
                cross=float(2 * denom),
                scans=summary,
            )
        )
    return out


def errors_for(values, target, mask):
    return [
        (x[m] - ref[m]) / np.linalg.norm(ref[m])
        for x, ref, m in zip(values, target, mask, strict=True)
    ]


class Masked(cal.Objective):
    def __init__(self, args, initial, ref, mask):
        super().__init__(args, initial, ref[0], ref[1:], "joint")
        self.mask = mask

    def actual(self, x):
        u, k, *_ = cal.predict(self.args, self.unpack(x))
        return errors_for((u, *k), self.reference, self.mask)


def bound(fields, ref, mask):
    basis = bounds.sym_basis(bounds.mirrors())
    a = []
    y = []
    for f, k, m in zip(fields, ref, mask, strict=True):
        scale = 2 * np.linalg.norm(k[m])
        a.append((f.T @ basis @ f)[:, m].T / scale)
        y.append(k[m] / scale)
    a = np.concatenate(a)
    y = np.concatenate(y)
    x, _, rank, s = np.linalg.lstsq(a, y, rcond=1e-12)
    r = a @ x - y
    require(np.linalg.norm(a.T @ r) < 1e-9, "Nonstationary relaxation")
    return dict(
        rank=int(rank), rms=float(np.linalg.norm(r)), spectrum=s.tolist(), dimensions=len(r)
    )


def signature(root):
    require(
        c.digest(root / "evidence/spec.md") == SPEC
        and tuple(c.digest(m.__file__) for m in (bounds, analyze)) == PROGRAMS,
        "Changed support protocol",
    )
    return dict(
        spec=SPEC,
        readout=READOUT,
        provenance=cal.signature(),
        code=c.digest(__file__),
        operators=list(PROGRAMS),
        ho=HOLE,
        oo=OXYGEN,
        models=list(NEW),
    )


def run(root, readout, parent):
    torch.set_num_threads(1)
    sig = signature(root)
    x, t, _, sets, u, k = cal.data(readout, parent)
    table = cal.load(readout, READOUT)["joint"]
    before = c.read(readout / "records/readout.json", READOUT)["arms"]["joint"]
    args = p.inputs(table, x, sets)
    masks = {name: filters(sets, name) for name in ALL}
    ref = (u, *k)
    audit = partition(sets, np.asarray(before["response"]) - k)
    source, _, _, _ = analyze.inputs(readout, parent)
    limits = {
        key: {m: bound(analyze.stack(source[key]), ref, mask) for m, mask in masks.items()}
        for key in ("density", "joint")
    }
    models = {}
    for name, mask in masks.items():
        obj = Masked(args, p.sites(t), ref, mask)
        params, solution = obj.fit()
        u0, y, low, res = cal.predict(args, params)
        if name == "joint":
            np.testing.assert_allclose(p.sites(table), params, rtol=0, atol=1e-8)
            np.testing.assert_allclose(y, before["response"], rtol=0, atol=1e-8)
        scores = {}
        for key, sel in masks.items():
            errors = errors_for((u0, *y), ref, sel)
            scores[key] = dict(
                errors=[float(np.linalg.norm(a)) for a in errors],
                rms=float(np.linalg.norm(np.concatenate(errors)) / 2),
            )
        models[name] = dict(
            template=p.with_sites(table, params),
            solution=solution,
            minimum=low,
            residual=res,
            errors=scores,
            checks=cal.parity(args, params),
            response=y.tolist(),
            uniform=u0.tolist(),
        )
        print(
            name,
            params,
            "rank",
            solution["final"]["rank"],
            "allowed",
            scores["allowed"],
            flush=True,
        )
    data = dict(
        signature=sig,
        arms=models,
        overlap=audit,
        bounds=limits,
        masks={n: [m.astype(int).tolist() for m in seq] for n, seq in masks.items()},
        short_range=None,
        steps=0,
    )
    print(c.save(root / "records/params.json", data))


def load(root, pin):
    obj = c.read(root / "records/params.json", pin)
    require(
        len(pin) == 64
        and obj["signature"] == signature(root)
        and set(obj["arms"]) == set(ALL)
        and obj["short_range"] is None
        and not obj["steps"],
        "Changed response table",
    )
    return {key: obj["arms"][key]["template"] for key in NEW}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "readout", "parent"):
        parser.add_argument(name, type=Path)
    run(**vars(parser.parse_args()))
