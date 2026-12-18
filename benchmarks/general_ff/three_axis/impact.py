"""In-sample reconstruction changes from using a continuous axis with the old amplitudes."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

import axes
import reference
from field_response import common as c
from medium import batch, shards
from predict import axes_for, graph
from pyramidal import observations
from three_axis import coverage_check as coverage
from three_axis import moments

SCOPE = "5fa6d6dd84ba4771a6242f7f7a2e80cd68168931d77a98974a17a49202bf876e"
CODE = "d3e1c7d4978956185a83ba6bd23943394de0159a6f125770ea546c2296b2348d"
PLAN = "a5b8ebce5d7781d8c0c2d08642e25e5dcc9b18e4be87df3e161e6e3a4e5558ab"


def offsets(a):
    return np.r_[0, np.cumsum(a[:-1])]


def chosen(d):
    n, e = d["n"][:-1], d["e"][:-1]
    u, v = offsets(d["n"]), offsets(d["e"])
    held = set(d["held"])
    rows = []
    for a in range(0, len(n), 8192):
        b = min(a + 8192, len(n))
        i = slice(u[a], u[b])
        pairs = d["pairs"][v[a] : v[b]] + np.repeat(u[a:b] - u[a], e[a:b])[:, None]
        idx = coverage.pick(d["z"][i], d["equivalent"][i], pairs) + u[a]
        ids = np.unique(np.searchsorted(u, idx[d["node"][idx, 22] == 0], side="right") - 1)
        for j in ids:
            rows.append(
                (
                    "monitor" if j in held else "train",
                    int(j),
                    slice(u[j], u[j + 1]),
                    slice(v[j], v[j + 1]),
                )
            )
    return rows


def extra(d, source):
    fields = c.read(source / "manifest.json", coverage.MANIFEST)["fields"]
    for key in ("formal", "edge", "q", "mu", "theta"):
        p = source / (key + ".bin")
        spec = fields[key]
        c.require(
            spec["bytes"] == p.stat().st_size and c.digest(p) == spec["sha256"], "Changed " + key
        )
        d[key] = np.memmap(p, mode="r", dtype=spec["dtype"], shape=tuple(spec["shape"]))


def template(d, i, j):
    return graph(
        d["z"][i].copy(),
        {
            **{k: d[k][i].copy() for k in ("node", "formal", "equivalent")},
            **{k: d[k][j].copy() for k in ("edge", "pairs")},
        },
    )


def replay(d, info, g, p):
    mode, j, i, _ = info
    x = torch.tensor(d["x"][i], dtype=torch.float64)
    rule = axes_for(g)
    basis, mask = axes.basis(x, rule)
    c.require(np.array_equal(mask.numpy(), d["frame_mask"][i]), "Stale geometry mask")
    row = dict(recipe=rule.tolist(), coeff=p["coefficients"].tolist())
    ids = moments.members(row)
    c.require(ids and abs(p["charge"].sum() - d["net"][j]) < 1e-8, "Query outside scope")
    mu, theta = axes.moments(p["coefficients"], basis, mask)
    a, b = moments.lab(row, x)
    other = rule[:, 0] != axes.THREE
    c.require(
        torch.equal(mu[other], a[other]) and torch.equal(theta[other], b[other]),
        "Unrelated site changed",
    )
    dm = np.stack([mu.numpy(), a.numpy()]) - d["mu"][i]
    dq = np.stack([theta.numpy(), b.numpy()]) - d["theta"][i]
    charge = (p["charge"].numpy() - d["q"][i]) @ x.numpy()
    total = np.linalg.norm(charge + dm.sum(1), axis=1) * reference.DEBYE
    c.require(np.isfinite(total).all(), "Nonfinite molecular error")
    z = g["z"].tolist()
    sites = []
    for k in ids:
        pair = f"{z[k]}-{z[row['recipe'][k][1]]}"
        sites.append(
            dict(
                pair=pair,
                mu=np.linalg.norm(dm[:, k], axis=1),
                quad=np.linalg.norm(dq[:, k], axis=(1, 2)),
            )
        )
    return dict(mode=mode, net=int(d["net"][j]), total=total, sites=sites)


def describe(data):
    a = np.asarray(data)
    c.require(np.isfinite(a).all() and a.ndim == 2 and a.shape[1] == 2, "Wrong paired observation")
    delta = a[:, 1] - a[:, 0]
    return dict(
        n=len(a),
        mean=a.mean(0).tolist(),
        median=np.median(a, axis=0).tolist(),
        p95=np.quantile(a, 0.95, axis=0).tolist(),
        better=int((delta < -1e-10).sum()),
        worse=int((delta > 1e-10).sum()),
        worst_delta=float(delta.max()),
    )


def summarize(group):
    sites = [s for r in group for s in r["sites"]]
    return dict(
        graph_D=describe([r["total"] for r in group]),
        site_eA=describe([s["mu"] for s in sites]),
        site_eA2=describe([s["quad"] for s in sites]),
    )


@torch.inference_mode()
def main(a):
    torch.set_num_threads(1)
    scope = c.read(a.root / "records/coverage.json", SCOPE)
    c.require(
        c.digest(coverage.__file__) == scope["program"] == CODE
        and c.digest(Path(__file__).with_name("IMPACT.md"))
        == c.digest(a.root / "evidence/IMPACT.md")
        == PLAN,
        "Unsealed impact check",
    )
    source = a.resident
    d = coverage.load(source)
    rows = chosen(d)
    c.require(len(rows) == 463, "Missing examples")
    print("graphs", len(rows))
    extra(d, source)
    graphs = [template(d, i, j) for _, _, i, j in rows]
    net, meta = shards.load(
        a.weights, reference.ELEMENTS, "physical", expected_hash=observations.BASE
    )
    pred = [
        p["physical"] for part in batch.blocks(graphs, 512) for p in batch.forward_batch(net, part)
    ]
    samples = [replay(d, info, g, p) for info, g, p in zip(rows, graphs, pred, strict=True)]
    out = {}
    for key in ("train", "monitor"):
        group = [r for r in samples if r["mode"] == key]
        q = scope[key]["THREE"]
        c.require(
            len(group) == q["graphs"] and sum(len(v["sites"]) for v in group) == q["sites"],
            "Unmatched cohorts",
        )
        out[key] = summarize(group)
    for key, equal in (("NC3", True), ("other", False)):
        selected = []
        for r in samples:
            if r["mode"] != "train":
                continue
            sites = [s for s in r["sites"] if (s["pair"] == "7-6") == equal]
            if sites:
                selected.append(dict(r, sites=sites))
        out[key] = summarize(selected)
    out["neutral"] = summarize([r for r in samples if r["mode"] == "train" and r["net"] == 0])
    print(out)
    print(
        c.save(
            a.root / "records/impact.json",
            dict(
                program=c.digest(__file__),
                plan=PLAN,
                model=meta["manifest"],
                moments=c.digest(moments.__file__),
                source=SCOPE,
                trained=False,
                order=["R1", "C2"],
                summaries=out,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "resident", "weights"):
        p.add_argument(k, type=Path)
    main(p.parse_args())
