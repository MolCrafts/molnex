"""Replay only the three development partitions with the same R1 weights and poses."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import torch

from fixed_fit.contract import digest, require, save
from medium import shards
from medium_contacts import panel
from medium_coulomb import ledger
from molpot.potentials.elec import slater, slater_multipole
from nonbonded.induction import ELECTRIC
from rank_coulomb import cache, geometry, preflight
from rank_fit import data
from reference import COULOMB, ELEMENTS
from shell_contact import coupling

SPEC = "184432efeafd53ae22e14d2e859459b03aea9ae79f8839a57ce1f208ccbd41ff"
DEV = "71e438ecb5594fc44791380fdc7dad00df43cfadca48817b843dd68f7f2bb9dd"
NAMES = ("medium", "organic", "des")
COUNTS = dict(medium=(320, 960), organic=(512, 1536), des=(225, 20750))
BASIS = "04896974d2f89443c4cc182c30e0644c33cb781cc186db6ae2a87bc388f8ca7e"
OVERLAP = "14772da1b272342b178a80a11d912ef61f0b2fd3d34fb5717eb1052573cc2aad"


def source(a):
    require(
        digest(a.root / "evidence/spec.md") == SPEC
        and digest(Path(slater_multipole.__file__)) == BASIS
        and digest(Path(slater.__file__)) == OVERLAP,
        "Different design or core",
    )
    fields = "r n pair dev valid domain angular delta mono".split()
    meta, x = geometry.pull(a.rank, "geometry", cache.GEOMETRY, fields)
    old, raw = geometry.pull(a.cloud, "fitting", geometry.CLOUD, ("y", "valid", "dev"))
    doc = panel.inputs(a.contacts)
    ids, y, _, stats = ledger.extract(a.isolated, a.contacts, doc, "dev", DEV, preflight.PLAN)
    require(
        stats["pairs"] == 320
        and list(ids) == [i for i in meta["indices"] if doc["records"][i]["split"] == "dev"]
        and [doc["records"][i]["pair"] for i in meta["indices"]] == meta["records"],
        "Bad supplement",
    )
    np.testing.assert_array_equal(x["dev"][:226882], raw["dev"])
    np.testing.assert_array_equal(x["valid"][:226882], raw["valid"])
    labels = np.full(len(x["dev"]), np.nan)
    ok = x["dev"] & x["valid"]
    legacy = raw["valid"] & raw["dev"]
    labels[:226882][legacy] = raw["y"][legacy]
    labels[ok & (x["domain"] == 2)] = y
    require(np.array_equal(np.isfinite(labels), ok) and ok.sum() == 23246, "Development coverage")
    x["y"] = labels
    x["offset"] = np.cumsum(x["n"], dtype=np.int64) - x["n"]
    x["groups"] = old["records"] + meta["records"]
    items = {}
    for j, i in enumerate(meta["indices"], 6852):
        if i in ids:
            r = doc["records"][i]
            items[j] = (
                r,
                panel.cartesian(doc, r, True),
                doc["monomers"][r["left"]],
                doc["monomers"][r["right"]],
            )
    for j, (_, r, xyz, l, u) in enumerate(data.geometry(a.des, a.base, old["records"])):
        if r["split"] == "dev":
            items[j] = (r, xyz, l, u)
    return x, items


def inputs(d, j, record, x):
    block = np.flatnonzero(d["pair"] == j)
    ind = block[d["valid"][block]]
    require(
        record["split"] == "dev"
        and len(block) == len(x)
        and d["dev"][block].all()
        and d["groups"][j] == record["pair"]
        and np.isfinite(d["y"][ind]).all(),
        "Incorrect pose",
    )
    take = np.searchsorted(block, ind)
    return ind, x[take]


def evaluate(a, d, items, domain, net):
    t0 = monotonic()
    model = coupling.kernel()
    ok = d["dev"] & d["valid"] & (d["domain"] == geometry.PARTS.index(domain))
    ix = np.flatnonzero(ok)
    ids = np.unique(d["pair"][ix])
    require((len(ids), len(ix)) == COUNTS[domain], "Unexpected panel")
    predicted = np.full((len(ix), len(coupling.METHODS)), np.nan)
    memo = {}
    errors = {}
    checks = []
    names = []
    groups = []

    def site(s):
        sm = s["smiles"]
        if sm not in memo:
            memo[sm] = coupling.encode(net, sm)
        row = memo[sm]
        require(row["z"] == s["z"], "Changed atom map")
        return row

    for pos, j in enumerate(ids):
        r, x, l, h = items[j]
        u, v = site(l), site(h)
        ind, xyz = inputs(d, j, r, x)
        n = len(l["z"])
        m = len(h["z"])
        count = n * m
        require(len(ind) > 0 and np.all(d["n"][ind] == count), "Wrong pair shape")
        names.append((r["left"], r["right"]))
        groups.append(r["category"] if domain == "medium" else "other")
        if pos % 32 == 0 or pos == len(ids) - 1:
            checks.append(coupling.verify_physics(model, u, v, xyz[0]))
        width = max(1, 8192 // count)
        for head in range(0, len(ind), width):
            sub = ind[head : head + width]
            z = xyz[head : head + width]
            loc = d["offset"][sub, None] + np.arange(count)[None, :]
            distance = d["r"][loc]
            actual = np.linalg.norm(z[:, :n, None, :] - z[:, None, n:, :], axis=3)
            np.testing.assert_allclose(
                actual.reshape(distance.shape), distance, atol=1.0e-10, rtol=0.0
            )
            require(distance.max() < 100.0 and distance.min() > 0.0, "Cutoff or overlap")
            values, parity = coupling.evaluate(
                model, u, v, z, distance, d["angular"][loc], d["mono"][sub], d["delta"][sub]
            )
            predicted[np.searchsorted(ix, sub)] = values
            for k, value in parity.items():
                errors[k] = max(errors.get(k, 0.0), value)
        if not pos % 64 or pos == len(ids) - 1:
            print(
                domain,
                pos + 1,
                len(ids),
                len(memo),
                round(monotonic() - t0, 2),
                max(errors.values()),
                flush=True,
            )
    require(np.isfinite(predicted).all(), "Missing results")
    dest = a.root / f"records/{domain}.npz"
    require(not dest.exists(), "Record exists")
    np.savez(
        dest,
        prediction=predicted,
        pairs=d["pair"][ix],
        indices=ix,
        reference=d["y"][ix],
        names=np.asarray(names),
        group=np.array(groups),
    )
    report = dict(
        spec=SPEC,
        cloud=geometry.CLOUD,
        angular=cache.GEOMETRY,
        dev=DEV,
        base=geometry.B8M,
        source=digest(Path(__file__)),
        program=digest(Path(coupling.__file__)),
        kernel=BASIS,
        overlap=OVERLAP,
        pairs=len(ids),
        frames=len(ix),
        graphs=len(memo),
        errors=errors,
        checks=checks,
        constants=[COULOMB, ELECTRIC],
        methods=coupling.METHODS,
        seconds=monotonic() - t0,
        arrays=digest(dest),
    )
    print(domain, save(dest.with_suffix(".json"), report), flush=True)


def run(a):
    torch.set_num_threads(1)
    d, items = source(a)
    net, _ = shards.load(a.weights / "b8m", ELEMENTS, "joint", expected_hash=geometry.B8M)
    for domain in a.domains:
        evaluate(a, d, items, domain, net)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in "root rank cloud contacts isolated des base weights".split():
        p.add_argument(k, type=Path)
    p.add_argument("domains", nargs="+", choices=NAMES)
    run(p.parse_args())
