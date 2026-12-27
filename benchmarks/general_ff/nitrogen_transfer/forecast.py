"""Compute all frozen predictions and grids prior to the independent electronic calculation."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

import reference as ref
from field_response import common as c
from medium import shards
from nitrogen_transfer import selection
from pyramidal import coverage, observations, readout
from pyramidal.chemistry_n import Site
from recorded_sources import sources_for
from transfer import challenge_qm
from verify_permanent import single_esp

PANEL = "385e91aa6ba244bf14fc39af76d20c8ff341cf088222173ea877790bf36639dd"
RADII = (1.6, 2.0)


def panel(root):
    info = c.read(root / "evidence/panel.json", PANEL)
    c.require(
        info["program"] == sources_for(root / "evidence/panel.json")(selection.__file__)
        and info["spec"] == selection.SPEC == c.digest(root / "evidence/spec.md"),
        "Unsealed selection",
    )
    return info["rows"]


def inputs(r):
    x = np.asarray(r["x"])
    yield "original", x
    if r["inverted"]:
        y, t, n = selection.invert(x, Site(*r["site"]))
        c.require(
            abs(t - r["t"]) < 1.0e-12 and np.max(abs(n - r["normal"])) < 1.0e-12,
            "Reversal mismatch",
        )
        yield "inverted", y


def compute(row, graph, sites, recipe, params, states, info, grids):
    chosen = info["chosen"]
    k = readout.FAMILIES.index(row["site"][0])
    scale = readout.infer(
        info["weights"][chosen], chosen, np.asarray([k]), states[[sites[0].nitrogen]].numpy()
    )
    out = []
    for view, x0 in inputs(row):
        key = row["uid"] + "_" + view
        x = torch.from_numpy(x0)
        p, current = observations.moments(x, graph, sites, recipe, params)
        mu = p.apply(current[3], x.new_tensor(scale))
        fields = [current, (*current[:3], mu, current[-1])]
        q = params["charge"]
        dipoles = torch.stack([q @ x + s[3].sum(0) for s in fields])
        extra = p.vector[0] * float(scale[0])
        torch.testing.assert_close(dipoles[1] - dipoles[0], extra, rtol=0, atol=1.0e-12)
        potentials = {}
        for radius in RADII:
            points = ref.points(row["z"], x0, (radius,), count=40, phase=0.521)
            grids[f"{key}_base_{radius}"] = points
            grid = torch.from_numpy(points)
            esp = torch.stack([single_esp(x, grid, *s) for s in fields])
            d = grid - x[p.atom[0]]
            np.testing.assert_allclose(
                esp[1] - esp[0],
                ref.COULOMB * (d @ extra) / d.norm(dim=1) ** 3,
                rtol=0.0,
                atol=1.0e-10,
            )
            potentials[str(radius)] = esp.tolist()
        # The baseline is used for a diagnostic after the SCF calculation.
        baseline = dict(q=q.tolist(), mu=current[3].tolist())
        out.append(
            dict(
                uid=key,
                parent=row["uid"],
                group=row["group"],
                band=row["site"][0],
                view=view,
                net=0,
                z=row["z"],
                x=x0.tolist(),
                normal=row["normal"],
                coefficient=float(scale[0]),
                projection=p.projection.item(),
                reference=baseline,
                dipoles=dipoles.tolist(),
                potentials=potentials,
            )
        )
    if len(out) == 2:
        corrections = [np.subtract(s["dipoles"][1], s["dipoles"][0]) for s in out]
        c.require(np.max(abs(corrections[0] + corrections[1])) < 1.0e-11, "Inconsistent reversal")
    return out


@torch.inference_mode()
def run(a):
    torch.set_num_threads(1)
    rows = panel(a.root)
    info = coverage.checked(a.study)
    net, meta = shards.load(a.weights, ref.ELEMENTS, "physical", expected_hash=observations.BASE)
    records = []
    grids = {}
    error = 0.0
    for i, row in enumerate(rows):
        g, sites, rule = observations.prepare(row["smiles"])
        c.require(
            g["z"].tolist() == row["z"] and list(sites[0]) == row["site"] and len(sites) == 1,
            "Wrong atom order",
        )
        ((pred, h),) = observations.predict(net, [g])
        if i == 0:
            cut, _ = shards.load(
                a.weights, sorted(set(row["z"])), "physical", expected_hash=observations.BASE
            )
            ((sample, u),) = observations.predict(cut, [g])
            error = max(
                (u - h).abs().max().item(),
                *((sample[k] - v).abs().max().item() for k, v in pred.items()),
            )
            c.require(error < 1.0e-9, "Changed slice")
        records.extend(compute(row, g, sites, rule, pred, h, info, grids))
    dest = a.root / "predictions"
    dest.mkdir()
    np.savez(dest / "points.npz", **grids)
    sample = {
        k: min(
            (r for r in records if r["band"] == k and r["view"] == "original"),
            key=lambda r: (sum(z != 1 for z in r["z"]), len(r["z"]), r["uid"]),
        )["uid"]
        for k in readout.FAMILIES
    }
    mark = c.save(dest / "records.json", dict(rows=records))
    proof = dict(
        panel=PANEL,
        study=coverage.RESULT,
        model=meta["manifest"],
        program=c.digest(__file__),
        calculator=c.digest(challenge_qm.__file__),
        reader=c.digest(ref.__file__),
        grids=c.digest(dest / "points.npz"),
        predictions=mark,
        slice_error=error,
        sites=len(rows),
        cases=len(records),
        pilot=sample,
        radii=RADII,
        method="density-fitted RKS PBE0",
        basis="def2-tzvpd",
        grid=4,
        production=False,
    )
    print(len(rows), len(records), error)
    print(c.save(a.root / "records/lock.json", proof))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "study", "weights"):
        p.add_argument(key, type=Path)
    run(p.parse_args())
