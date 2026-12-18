"""Order-averaged error reductions in a four-component decomposition of historical predictions."""

from __future__ import annotations

import argparse
from math import comb
from pathlib import Path

import numpy as np

from capacity_tail import components as c
from deformation import basis
from field_response.common import require
from nonbonded.identity import digest, read, save

COMPONENTS = "3a706a97ac2b13a1188252a33781a3b050b44fc83af3fd26e36bfa890370129b"
SCORES = "d810993dbd2957fa4893ccaa4854dda894cde4b4e0fd5ea4acf5d374924c4896"
N = 4
MASK = np.arange(2**N)[:, None] >> np.arange(N) & 1
METHODS = ("absolute", "motion")


def attribution_matrix(n=N):
    z = np.zeros((1 << n, n))
    for j in range(n):
        bit = 1 << j
        for before in range(1 << n):
            if before & bit:
                continue
            v = 1 / (n * comb(n - 1, before.bit_count()))
            z[before, j] += v
            z[before | bit, j] -= v
    return z


def score(first, components, x, heavy):
    """first is the prediction minus reference before adding any R1 component."""
    v = first[:, None, :] + np.einsum("mh,fhj->fmj", MASK, components)
    rot = basis.align(x, heavy)
    motion = v[1:] @ rot[1:] - v[0]
    return np.stack([np.linalg.norm(a, axis=2).mean(0) for a in (v, motion)], axis=1)


def inputs(a):
    base = a.history / "records"
    d = a.root / "records"
    h = read(d / "vectors.json", COMPONENTS)
    info = read(base / "scores.json", SCORES)
    require(
        h["spec"] == c.SPEC
        and h["program"] == digest(c.__file__)
        and h["predictions"] == c.PRED
        and h["names"] == list(c.NAMES)
        and h["arrays"] == digest(d / "vectors.npz")
        and info["source"] == c.PRED
        and info["arrays"] == digest(base / "scores.npz"),
        "Unknown decomposition",
    )
    with np.load(d / "vectors.npz", allow_pickle=False) as f:
        components = f["parts"]
    rows, source = c.evaluate.data(a.history)
    with np.load(source, allow_pickle=False) as f:
        x, y = f["coords"], f["dipoles"]
    with np.load(base / "scores.npz", allow_pickle=False) as f:
        flags = f["primary"]
        ref = f["raw"][flags]
    pred = read(base / "predictions.json", c.PRED)
    require(
        pred["arrays"] == digest(base / "predictions.npy")
        and pred["methods"] == info["methods"]
        and list(np.flatnonzero(flags)) == [t["row"] for t in h["rows"]],
        "Wrong score keys",
    )
    mi = [info["methods"].index(k) for k in ("shared_all", "r1_all")]
    ki = [info["columns"].index(k) for k in ("mean_D", "motion_D")]
    initial = np.load(base / "predictions.npy", allow_pickle=False)[:, mi[0]] - y
    out = []
    for t in h["rows"]:
        r = rows[t["row"]]
        j, n, v, k, u = r["offset"], t["atoms"], t["start"], t["frames"], r["start"]
        s = slice(v, v + k)
        out.append(
            score(
                initial[u : u + k],
                components[s],
                x[j : j + n * k].reshape(k, n, 3),
                np.array(r["z"]) > 1,
            )
        )
    values = np.stack(out)
    gap = float(abs(values[:, [0, -1]] - ref[:, mi][:, :, ki]).max())
    require(gap < 1e-9, "Endpoints do not reproduce originals")
    return values, h["rows"], gap


def groups(df, records):
    out = {"all": np.ones(len(df), bool)}
    for limit in [0.5, 1.0]:
        for k, idx in zip(METHODS, (0, 1), strict=True):
            for sign, name in ((1, "small_worse"), (-1, "small_better")):
                out[f"{k}_{name}_{limit}"] = sign * df[:, idx] > limit
    for net in (-1, 0, 1):
        out[f"net{net}"] = np.array([t["net"] == net for t in records])
    tests = {
        "conjugated": (8, 12, 16),
        "formal": (1, 2),
        "heavy": (15, 20),
        "diameter": (8, 12),
    }
    for field, limits in tests.items():
        v = np.array([t[field] for t in records])
        for threshold in limits:
            out[f"{field}_{threshold}"] = v >= threshold
    out["hcno"] = np.array([set(t["elements"]) <= {1, 6, 7, 8} for t in records])
    for z in [5, 9, 14, 15, 16, 17, 35, 53]:
        out[f"z{z}"] = np.array([z in t["elements"] for t in records])
    out["no_worst"] = np.arange(len(df)) != df[:, 0].argmax()
    return {k: v for k, v in out.items() if v.any()}


def summarize(v, credits):
    changes = v[:, 0] - v[:, -1]
    row = {}
    for i, key in enumerate(METHODS):
        delta = changes[:, i]
        w = credits[:, :, i]
        row[key] = dict(
            r1=float(v[:, -1, i].mean()),
            small=float(v[:, 0, i].mean()),
            difference=float(delta.mean()),
            wins=int((delta > 0.5).sum()),
            losses=int((delta < -0.5).sum()),
            maximum=float(delta.max()),
            minimum=float(delta.min()),
            p95=float(np.quantile(delta, 0.95)),
            credit=w.mean(0).tolist(),
            mean_abs=np.abs(w).mean(0).tolist(),
            dominant=np.bincount(np.abs(w).argmax(1), minlength=4).tolist(),
            ablations=v[:, :, i].mean(0).tolist(),
        )
    return dict(n=len(v), **row)


def run(a):
    v, records, peak = inputs(a)
    portions = attribution_matrix().T @ v
    reduction = v[:, 0] - v[:, -1]
    np.testing.assert_allclose(portions.sum(1), reduction, rtol=0, atol=1e-11)
    summary = {}
    for k, ids in groups(reduction, records).items():
        t = summarize(v[ids], portions[ids])
        summary[k] = t
        if k in (
            "all",
            "no_worst",
            "absolute_small_worse_0.5",
            "absolute_small_better_0.5",
            "conjugated_12",
            "formal_1",
        ):
            print(
                k,
                t["n"],
                t["absolute"]["wins"],
                t["absolute"]["losses"],
                np.round(t["absolute"]["credit"], 4),
            )
    worst = {}
    for i, key in enumerate(METHODS):
        chosen = np.argsort(reduction[:, i])
        worst[key] = [
            dict(
                **records[j],
                index=int(j),
                delta=float(reduction[j, i]),
                values=v[j, [0, -1], i].tolist(),
                credit=portions[j, :, i].tolist(),
            )
            for j in [*chosen[:-13:-1], *chosen[:12]]
        ]
    p = a.root / "records/attribution.npz"
    np.savez(p, values=v, credit=portions)
    print(
        save(
            p.with_suffix(".json"),
            dict(
                spec=c.SPEC,
                code=digest(__file__),
                scores=SCORES,
                source=COMPONENTS,
                units="D",
                order=c.NAMES,
                metrics=METHODS,
                endpoint_gap=peak,
                arrays=digest(p),
                summary=summary,
                worst=worst,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "history"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
