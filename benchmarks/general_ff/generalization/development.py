"""Reopen the two development domains from their original inputs without touching the blind set."""

from __future__ import annotations

import numpy as np

from cross_domain import context
from cross_domain.freeze import B8M, PROJECTION
from generalization.contacts import cartesian, sources
from generalization.references import extract
from medium.shards import load
from nonbonded.baseline import tables
from nonbonded.identity import digest
from nonbonded.sources import groups
from reference import ELEMENTS

DEV = "dcb5b648b20c6361ca595bad468b6304b0404bab3bf136d6b8690be63c41d646"


def rows(root, base):
    sites = tables(base)
    seen = set()
    for g, x, ref in groups(base, "des", choose={"dev"}, labels=True):
        if not all(uid in sites and len(sites[uid]["q"]) > 1 for uid in (g["left"], g["right"])):
            continue
        if g["pair"] in seen or g["split"] != "dev":
            raise ValueError("Duplicate or incorrect split")
        seen.add(g["pair"])
        yield (
            g,
            sites[g["left"]],
            sites[g["right"]],
            x,
            dict(y=ref["total"], organic=False, valid=ref["sapt_valid"], coulomb=ref["sapt"][:, 0]),
        )
    if len(seen) != 240:
        raise ValueError("DES set changed")
    stamp = extract(root, "dev", DEV)
    data, catalog = sources(root)
    completed = 0
    for i, g in enumerate(data["records"]):
        if g["split"] != "dev":
            continue
        pick = slice(completed, completed + 3)
        if g["pair"] in seen or not (stamp["original"][pick] == i).all():
            raise ValueError("Different dev pair order")
        seen.add(g["pair"])
        x = cartesian(data["orientations"], g)
        yield (
            g,
            catalog[g["left"]],
            catalog[g["right"]],
            x,
            dict(
                y=stamp["total"][pick],
                organic=True,
                valid=np.ones(3, bool),
                coulomb=stamp["coulomb"][pick],
            ),
        )
        completed += 3
    if completed != len(stamp["original"]) or len(seen) != 752:
        raise ValueError("Incomplete dev set")


def transform(root):
    path = root / "cache/projection.npz"
    if digest(path) != PROJECTION:
        raise ValueError("Basis changed")
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


class Cache:
    def __init__(self, production, make):
        self.model, _ = load(production / "shards/b8m", ELEMENTS, "joint", expected_hash=B8M)
        self.make = make
        self.memo = {}
        self.worst = 0.0

    def get(self, raw):
        key = raw["smiles"]
        if key not in self.memo:
            table, x = context.hidden(raw, self.model)
            self.memo[key] = (table, self.make(table, x))
        t, out = self.memo[key]
        self.worst = max(
            self.worst,
            *(
                float(abs(np.asarray(t[k]) - raw[k]).max())
                for k in ("q", "effective", "grid", "core")
            ),
        )
        if self.worst > 1.0e-10:
            raise ValueError("Encoder mismatch")
        return t, out


def scores(error, group, new):
    n = np.bincount(group)
    live = n > 0
    cnt = np.bincount(group, new.astype(float))
    if not np.isfinite(error).all() or not np.all((cnt == n) | (cnt == 0)):
        raise ValueError("Incorrect domain membership")
    org = cnt[live] > 0
    mae = np.bincount(group, abs(error))[live] / n[live]
    rmse = np.sqrt(np.bincount(group, error * error)[live] / n[live])
    w = 0.5 * (float(mae[~org].mean()) + float(mae[org].mean()))
    v = 0.5 * (float(rmse[~org].mean()) + float(rmse[org].mean()))
    return dict(
        mae=w,
        rmse=v,
        score=w + 0.5 * v,
        des=[float(mae[~org].mean()), float(rmse[~org].mean())],
        organic=[float(mae[org].mean()), float(rmse[org].mean())],
        pooled_mae=float(np.mean(abs(error))),
        p95=float(np.percentile(abs(error), 95)),
        maximum=float(abs(error).max()),
    )
