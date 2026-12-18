"""Audit paired dipole response with the exact frozen production tables."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import molpy as mp
import numpy as np
import torch

import axes
from field_response import common as c
from permanent_export import coordinates
from predict import axes_for, graph
from production import quantum
from pyramidal import chemistry_n
from reference import DEBYE
from train import load_weights

SPEC = "1a18f7a041eaf0ab82683bf62d470841a42bef260096b5696f3f83ecc299ef07"
PROOFS = dict(
    selected="a2b3146337c51c3c8f760b44acbe891593f132d5e26048efd77e915ab53bbc74",
    controls="d77d628c13cb4d7b66f9f1fe5edee6eb9a4a888783b5eaa103079ca5ac3cdffa",
    records="4231c03e3ef4ac3f26a9e730f1d1e01196c1bf7aca1d60ae5aa170a0a48ad009",
    geometry="1a28993417e82c093485b97bd71e35c59186da6bdb1fd266bbdab1992f16f9a9",
    sites="3d9f2d9c328a72b82c24b35a1ab8b732d5f25ba6b1a0dfd7c86f04c5df1535ce",
    coverage="5fa6d6dd84ba4771a6242f7f7a2e80cd68168931d77a98974a17a49202bf876e",
)
METHODS = ("b8m", "b8m_direct", "b8m_full", "r1", "r1_direct", "r1_full")


def rotation(before, after, mask):
    """Align after on before by a proper rotation. Their dipoles already share the right origins."""
    fit = mp.op.superpose(after[mask], before[mask])
    c.require(fit.singular_values[1] > 1e-9, "Alignment not identifiable")
    op = fit.rotation.T
    np.testing.assert_allclose(op.T @ op, np.eye(3), rtol=0, atol=1e-12)
    c.require(abs(np.linalg.det(op) - 1) < 1e-12, "Improper rotation")
    return op, fit.rmsd


def terms(first, second, op):
    e = second @ op
    delta = e - first
    mean = (e + first) / 2
    length = np.linalg.norm
    v = length(first, axis=-1)
    w = length(e, axis=-1)
    change = length(delta, axis=-1)
    common = length(mean, axis=-1)
    floor = np.abs(v - w)
    np.testing.assert_allclose(
        (v * v + w * w) / 2, common**2 + 0.25 * change**2, rtol=1e-11, atol=1e-12
    )
    c.require(np.all(change + 1e-10 >= floor), "Reverse triangle inequality")
    return np.stack((v, w, common, change, floor), axis=-1)


def reference(root, name, r, book, points):
    uid = r["uid"] + "_base"
    ref = book[name + "/" + uid]
    path = root / name / (uid + ".npz")
    c.require(
        c.digest(path) == ref["reference"]
        and ref["uid"] == r["uid"]
        and ref["group"] == r["group"]
        and ref["net"] == r["net"],
        "Wrong original receipt",
    )
    with np.load(path, allow_pickle=False) as f:
        data = {k: f[k] for k in f.files}
    grids = {str(s): points[uid + "_" + str(s)] for s in quantum.SCALES}
    quantum.inspect(name, r, grids, data)
    return data["dipole"] * DEBYE, np.array([ref["scores"][k][1] for k in METHODS])


def evaluate(r, recipe, old, new, target, expected):
    x = np.asarray(r["x"])
    flags = coordinates.inspect(r["z"], r["graph"]["pairs"], x)
    basis, mask = axes.basis(torch.from_numpy(x), recipe)
    pred = []
    for table in (old["pilot"], new):
        q = table["physical"]["charge"].numpy()
        p = table["effective"].numpy()
        c.require(
            max(abs(q.sum() - r["net"]), abs(p.sum() - r["net"])) < 1e-9, "Nonconserving table"
        )
        mu, _ = axes.moments(table["physical"]["coefficients"], basis, mask)
        pred.extend(mp.ff.charge.molecular_dipoles(x, np.stack((p, q))))
        pred.append(mp.ff.charge.molecular_dipoles(x, q, mu.numpy()))
    prediction = np.array(pred) * DEBYE
    err = prediction - target
    gap = np.abs(np.linalg.norm(err, axis=-1) - expected)
    c.require(gap.max() < 1e-8, ("Did not match original scores", gap))
    return dict(
        err=err,
        x=x,
        mask=mask.numpy(),
        flags=bool(flags),
        gap=float(gap.max()),
        net=r["net"],
        target=target,
        pred=prediction,
    )


def record(before, after, z, nh2):
    a, b = before, after
    detail = {}
    for key, mask in (("heavy", z != 1), ("all", z > 0)):
        op, rmsd = rotation(a["x"], b["x"], mask)
        dm = b["target"] @ op - a["target"]
        dp = b["pred"] @ op - a["pred"]
        data = terms(a["err"], b["err"], op)
        np.testing.assert_allclose(
            data[:, 3], np.linalg.norm(dp - dm, axis=1), rtol=0, atol=2e-11
        )
        # Project the permanent dipole increment onto the missing response of the monopoles.
        factors = []
        for i in (1, 4):
            e = dp[i] - dm
            shift = dp[i + 1] - dp[i]
            dot = float(2 * e @ shift)
            cost = float(shift @ shift)
            c.require(
                abs(dot + cost - data[i + 1, 3] ** 2 + data[i, 3] ** 2) < 1e-9,
                "Cross term mismatch",
            )
            factors.append([dot, cost])
        detail[key] = dict(
            values=data.tolist(),
            rmsd=rmsd,
            reference_D=float(np.linalg.norm(dm)),
            prediction_D=np.linalg.norm(dp, axis=1).tolist(),
            increment=factors,
        )
    return dict(
        net=a["net"],
        eligible_nh2=nh2,
        flagged=[a["flags"], b["flags"]],
        changed=int(np.any(a["mask"] != b["mask"], axis=1).sum()),
        gap=max(a["gap"], b["gap"]),
        **detail,
    )


@torch.inference_mode()
def run(root, study, coverage):
    torch.set_num_threads(1)
    c.require(
        c.digest(root / "evidence/spec.md") == SPEC
        and c.digest(coordinates.__file__) == PROOFS["geometry"]
        and c.digest(chemistry_n.__file__) == PROOFS["sites"]
        and c.digest(coverage / "records/coverage.json") == PROOFS["coverage"],
        "Scope changed",
    )
    conf = quantum.panels(study)
    book = {r["key"]: r for r in c.read(study / "analysis/records.json", PROOFS["records"])}

    def read(stem):
        path = study / "analysis" / (stem + ".pt")
        c.require(c.digest(path) == PROOFS[stem], "Changed table " + stem)
        return load_weights(path, "cpu")

    old, new = read("controls"), read("selected")
    rows = []
    with ExitStack() as stack:
        grids = {
            k: stack.enter_context(np.load(study / k / "points.npz", allow_pickle=False))
            for k in conf
        }
        for uid, item in sorted(conf["alternate"].items()):
            mol, features, sites = chemistry_n.parse(item["smiles"])
            c.require(
                mol.atomic_numbers().tolist() == item["z"]
                and features["equivalent"].tolist() == item["graph"]["equivalent"]
                and mol.net_formal_charge() == item["net"],
                "Mismatched atom order, rank or charge",
            )
            g = graph(item["z"], features)
            rule = axes_for(g)
            c.require(not (rule[:, 0] == axes.THREE).any(), "Missed THREE site")
            eligible = item["net"] == 0 and bool(sites)
            pair = []
            for name in ("independent", "alternate"):
                row = conf[name][uid]
                target, expected = reference(study, name, row, book, grids[name])
                pair.append(evaluate(row, rule, old[uid], new[uid], target, expected))
            rows.append(record(*pair, np.array(item["z"]), eligible))
            if len(rows) % 48 == 0:
                print(len(rows), "pairs")
    c.require(
        Counter(r["net"] for r in rows) == {-1: 96, 0: 96, 1: 96},
        "Missing matched charge strata",
    )
    print(
        c.save(
            root / "records/terms.json",
            dict(
                spec=SPEC,
                pins=PROOFS,
                panels=quantum.PANELS,
                program=c.digest(__file__),
                methods=METHODS,
                labels=["first_D", "second_D", "common_D", "change_D", "floor_D"],
                rows=rows,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "study", "coverage"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
