"""Calibrate a bounded static approximation without loading a test graph or QM label."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from compact_prior import model as m
from compression import activations as act
from compression.measure import check, forward
from field_response.common import require
from medium import batch
from nonbonded.identity import digest, read, save
from permanent_export.topology import R1

SPEC = "79965e4eb0ab82dc4f97d0f534bb90aff36cc0af6b1d40e48687cebd0475cf3e"
REGS = (1e-6, 1e-4, 1e-2)
SLICES = {"latent": slice(None, 512), "direct": slice(512, None)}


def rhs(x, y):
    return dict(xtx=x.T @ x, xty=x.T @ y, n=len(x), xt=x.sum(0), yt=y.sum(0))


def solve(a, reg):
    x = a["xt"] / a["n"]
    y = a["yt"] / a["n"]
    gram = a["xtx"] / a["n"] - torch.outer(x, x)
    b = a["xty"] / a["n"] - torch.outer(x, y)
    ridge = reg * gram.diagonal().mean()
    require(ridge > 0, "Cannot calibrate constant input")
    gram.diagonal().add_(ridge)
    slope = torch.cholesky_solve(b, torch.linalg.cholesky(gram))
    out = torch.vstack((slope, y - x @ slope))
    require(torch.isfinite(out).all(), "Invalid projection")
    return out, ridge


def pilot(full, record):
    x, y = m.reference(full, batch.pack(record))
    sub = [m.reference(full, batch.pack([r])) for r in record[:3]]
    gap = 0.0
    for t, key in ((x, 0), (y, 1)):
        other = torch.cat([v[key] for v in sub])
        gap = max(gap, float((other - t[: len(other)]).abs().max()))
    lo = len(x) // 2
    left, right = rhs(x[:lo], y[:lo]), rhs(x[lo:], y[lo:])
    a = {k: left[k] + right[k] for k in left}
    w, l2 = solve(a, 1e-4)
    u = x.numpy()
    obs = y.numpy()
    v = np.vstack([u - u.mean(0), np.eye(u.shape[1]) * float((len(x) * l2) ** 0.5)])
    z = np.vstack([obs - obs.mean(0), np.zeros((u.shape[1], obs.shape[1]))])
    ref = np.linalg.lstsq(v, z, rcond=None)[0]
    discrepancy = float(np.abs(w[:-1].numpy() - ref).max())
    pred = float(
        np.abs(u @ w[:-1].numpy() + w[-1].numpy() - ((u - u.mean(0)) @ ref + obs.mean(0))).max()
    )
    require(gap < 1e-9 and pred < 1e-8 and discrepancy < 1e-7, "Pilot mismatch")
    prior = m.Compact(full, "prior")
    require(sum(p.numel() for p in prior.parameters()) == m.BASE, "Prior parameter count")
    for kind, model in [
        ("prior", prior),
        *((k, m.Compact(full, k, w[:, i])) for k, i in SLICES.items()),
    ]:
        v = forward(model, record, 2048)
        g = forward(model, record, 1)
        np.testing.assert_allclose(v, g, rtol=0, atol=1e-9)
        check(v, record)
        print("pilot", kind, v.shape, flush=True)
    return dict(packed=gap, numpy=discrepancy, forward=pred, n=len(x))


def criterion(candidate, teacher):
    d = abs(candidate[:, :7] - teacher[:, :7])
    scales = np.array([0.1, 0.1, 0.05, 0.05, 0.1, 0.1, 0.1])
    rms = np.sqrt(np.mean(d**2, 0))
    return dict(
        score=float(np.mean(rms / scales) + d[:, :2].max()),
        rms=rms.tolist(),
        peak=d.max(0).tolist(),
    )


@torch.inference_mode()
def calibrate(root, source, base):
    require(digest(root / "evidence/spec.md") == SPEC, "Wrong plan")
    full = act.model(base)
    start = time.perf_counter()
    stats = None
    for i, group in enumerate(batch.blocks(act.graphs(source, True), 2048)):
        if i == 0:
            checks = pilot(full, group[:16])
            print(checks, flush=True)
        x, y = m.reference(full, batch.pack(group))
        d = rhs(x, y)
        if stats is None:
            stats = d
        else:
            for k in stats:
                stats[k] += d[k]
        if i % 24 == 0:
            print("projection", i, stats["n"], round(time.perf_counter() - start, 2), flush=True)
    study = read(source / "records/sample.json", act.INPUT)
    require(
        stats["n"] == sum(z["atoms"] for z in study["count"].values()), "Incomplete calibration"
    )
    hold = list(act.graphs(source, False))
    teacher = forward(full, hold, 2048)
    out = {}
    labels = {}
    for j, t in enumerate(REGS):
        weights, _ = solve(stats, t)
        for k, i in SLICES.items():
            tag = k + str(j)
            out[tag] = weights[:, i].numpy()
            proj = m.Compact(full, k, out[tag])
            val = forward(proj, hold, 2048)
            check(val, hold)
            labels[tag] = criterion(val, teacher)
            print(tag, labels[tag]["score"], flush=True)
    prior = forward(m.Compact(full, "prior"), hold, 2048)
    labels["prior"] = criterion(prior, teacher)
    chosen = {
        k: min((tag for tag in labels if tag.startswith(k)), key=lambda t: labels[t]["score"])
        for k in SLICES
    }
    path = root / "records/fit.npz"
    np.savez(path, **out)
    print(chosen)
    print(
        save(
            path.with_suffix(".json"),
            dict(
                spec=SPEC,
                source=digest(__file__),
                model_code=digest(m.__file__),
                sample=act.INPUT,
                model=R1,
                arrays=digest(path),
                chosen=chosen,
                calibration=labels,
                regs=REGS,
                pilot=checks,
                seconds=time.perf_counter() - start,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "source", "run"):
        p.add_argument(arg, type=Path)
    a = p.parse_args()
    calibrate(a.root, a.source, a.run)
