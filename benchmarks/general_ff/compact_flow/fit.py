"""Fit common bond and atom predictors to R1 internal transfers. No coordinates or QM inputs."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from compact_flow import model as flow
from compact_prior import model as prior
from compact_prior import project, review
from compression import activations as act
from compression import measure
from field_response.common import require
from medium import batch
from nonbonded.identity import digest, save

SPEC = "390f2dce01bef0ee2020cf5d2cf42216492974719acf2c78d6998ce75b79fac9"
REG = project.REGS


def targets(head, g, h):
    i, j = g["pairs"].unbind(1)
    a = head.bond(torch.cat((h[i], h[j], g["edge"]), dim=1))
    b = head.bond(torch.cat((h[j], h[i], g["edge"]), dim=1))
    return flow.BOND * torch.tanh(a - b).flatten(), flow.ATOM * torch.tanh(head.atom(h)).flatten()


def data(full, g):
    y, states = prior.tap(full, g)
    h, b, v = states["h"], states["b"], states["state"]
    base, updated = prior.terms(full.core, g, h, b)
    args = (targets(head, g, v) for head in (full.effective.delta, full.physical.delta))
    edge, atom = [torch.column_stack(a) for a in zip(*args, strict=True)]
    actual = flow.field(g, torch.stack((updated, base), dim=1) + edge, atom)
    expected = torch.column_stack((y["effective"], y["physical"]["charge"]))
    err = float(abs(actual - expected).max())
    require(err < 1.0e-11, "Unrecovered R1 charge")
    x = prior.columns(g, h, b)
    return flow.features(g, x, True), edge, x, atom, err


def edge_fit(stats, width, reg):
    # Include the reversed endpoint order implicitly. Its response changes sign.
    gram = stats["xtx"][:width, :width].clone()
    term = reg * gram.diagonal().mean()
    require(term > 0 and reg > 0, "Invalid ridge")
    gram.diagonal().add_(term)
    w = torch.cholesky_solve(stats["xty"][:width], torch.linalg.cholesky(gram))
    require(torch.isfinite(w).all(), "Invalid edge solution")
    return w


def pilot(full, graphs):
    g = batch.pack(graphs)
    d = data(full, g)
    x, y, a, b, err = d
    reverse = dict(g, pairs=g["pairs"].flip(1))
    other = data(full, reverse)
    for j, sign in enumerate((-1, -1, 1, 1)):
        torch.testing.assert_close(d[j], sign * other[j], rtol=0, atol=1.0e-10)
    reversed_edges = float((x + flow.features(reverse, a, True)).abs().max())
    sub = [data(full, batch.pack([r])) for r in graphs]
    for j in range(4):
        torch.testing.assert_close(torch.cat([r[j] for r in sub]), d[j], rtol=0, atol=1.0e-10)
    v = x[:, :40]
    gram = project.rhs(v, y)
    candidate = edge_fit(gram, 40, 1.0e-4)
    ridge = 1.0e-4 * float(v.square().sum()) / 40
    augmented = torch.cat((v, torch.eye(40, dtype=v.dtype) * np.sqrt(ridge)))
    rhs = torch.cat((y, y.new_zeros((40, 2))))
    check = torch.linalg.lstsq(augmented, rhs).solution
    gap = float(abs(candidate - check).max())
    require(reversed_edges == 0 and gap < 1.0e-9 and b.shape == (len(a), 2), "Edge prediction")
    return dict(n=len(graphs), reversed_input=reversed_edges, ridge_gap=gap, r1_recovered=err)


def accumulate(full, source):
    atoms = edges = None
    n = 0
    peak = 0
    report = None
    for k, graphs in enumerate(batch.blocks(act.graphs(source, True), 2048)):
        if k == 0:
            report = pilot(full, graphs[:10])
            print("pilot", report, flush=True)
        x, y, a, b, err = data(full, batch.pack(graphs))
        peak = max(peak, err)
        left = project.rhs(x, y)
        right = project.rhs(a, b)
        if atoms is None:
            atoms, edges = right, left
        else:
            for tag in edges:
                atoms[tag] += right[tag]
                edges[tag] += left[tag]
        n += len(graphs)
        if k % 20 == 0:
            print(k, n, peak, flush=True)
    require(n == 12259 and atoms["n"] == 363931 and peak < 1.0e-11, "Unbalanced calibration")
    return atoms, edges, dict(graphs=n, atoms=atoms["n"], bonds=edges["n"], peak=peak, pilot=report)


def candidates(stats, readouts):
    atoms, edges = stats
    old = readouts["direct"]
    out = {}
    for j, reg in enumerate(REG):
        a = project.solve(atoms, reg)[0].numpy()
        edge = edge_fit(edges, flow.WIDTH, reg).numpy()
        rich = edge_fit(edges, flow.RICH, reg).numpy()
        for key in flow.MODES:
            if key in ("zero", "bounded") and j > 0:
                continue
            v = dict(site=old[:, 2:])
            if key.startswith(("edge", "rich")):
                v["bond"] = edge if key.startswith("edge") else rich
            if key.endswith("atom"):
                v["atom"] = a
            elif key == "bounded":
                v["atom"] = old[:, :2]
            out[key, j] = v
    return out


@torch.inference_mode()
def run(o):
    require(digest(o.root / "evidence/spec.md") == SPEC, "Wrong study")
    full = act.model(o.base)
    start = perf_counter()
    a, e, controls = accumulate(full, o.source)
    print(controls, flush=True)
    pool = candidates((a, e), review.chosen(o.student))
    graphs = list(act.graphs(o.source, False))
    ref = measure.forward(full, graphs, 2048)
    report = {k: [] for k in flow.MODES}
    for (k, j), parts in pool.items():
        m = flow.Flow(full, k, **parts)
        params = sum(p.numel() for p in m.parameters())
        require(
            params < 1300000 and not any("backbone" in n for n, _ in m.named_parameters()),
            "Retained teacher",
        )
        table = measure.forward(m, graphs, 2048)
        chk = measure.check(table, graphs)
        score = project.criterion(table, ref)
        report[k].append(
            dict(
                index=j,
                regularization=REG[j] if k not in ("zero", "bounded") else None,
                charge_gap=chk,
                params=params,
                **score,
            )
        )
        print(k, j, params, score["score"], flush=True)
    sel = {k: min(v, key=lambda item: item["score"])["index"] for k, v in report.items()}
    rows = {k + "." + col: w for k, j in sel.items() for col, w in pool[k, j].items()}
    path = o.root / "records/flow.npz"
    np.savez(path, **rows)
    desc = dict(
        selected=sel,
        candidates=report,
        calibration=controls,
        seconds=perf_counter() - start,
        model=act.R1,
        source=act.INPUT,
        student=review.FIT,
        spec=SPEC,
        program=digest(__file__),
        head=digest(flow.__file__),
        arrays=digest(path),
    )
    print(sel)
    print(save(path.with_suffix(".json"), desc))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "source", "base", "student"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
