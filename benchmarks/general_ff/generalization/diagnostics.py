"""Development-side diagnostics only. Keep partition and Coulomb definitions explicit."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from generalization.audit import POSES
from generalization.geometry import CONTACTS, pull
from generalization.references import extract
from nonbonded.identity import digest, read, save

PRED = ("old_mutual", "mutual", "old_static", "static")


def paired_metrics(e):
    u = e.reshape(-1, 3)
    return dict(
        mae=float(abs(u).mean()),
        rmse=float(np.sqrt((u**2).mean(1)).mean()),
        bias=float(u.mean()),
        median=float(np.median(abs(u))),
        maximum=float(abs(u).max()),
    )


def aggregate(x, q):
    y = q["total"]
    coul = q["coulomb"]
    err = x["cp"] - coul
    return dict(
        frames=len(y),
        reference=float(y.mean()),
        coulomb=float(coul.mean()),
        cp_mae=float(np.mean(abs(err))),
        cp_bias=float(err.mean()),
        point_mae=float(np.mean(abs(x["point"] - coul))),
        induced=float(x["pol"].mean()),
        response_debye=float(np.linalg.norm(q["response"], axis=1).mean()),
        pred={
            k: dict(
                mae=float(np.mean(abs(x[k] - y))),
                bias=float(np.mean(x[k] - y)),
                residual_bias=float(np.mean((x[k] - y) - err)),
                rep=float(np.mean(x[k + "_rep"])),
                disp=float(np.mean(x[k + "_disp"])),
            )
            for k in PRED
        },
    )


def measure(root, stamp):
    refs = extract(root, "dev", stamp)
    records = read(root / "data/poses.json", POSES)["records"]
    _, a = pull(root / "cache", "contacts", CONTACTS)
    use = a["dev"]
    x = {k: v[use] for k, v in a.items() if len(v) == len(use)}
    np.testing.assert_array_equal(x["original"], refs["original"])
    cats = np.array([records[i]["category"] for i in refs["original"]])
    novel = np.array([records[i]["scope"] == "dev" for i in refs["original"]])
    if (
        len(cats) != 1536
        or novel.sum() != 768
        or not (np.diff(x["ratio"].reshape(-1, 3), axis=1) > 0).all()
    ):
        raise ValueError("Changed development panel")
    full = np.ones(len(cats), bool)
    labels = {"all": full, "novel": novel, "combination": ~novel}
    labels.update({str(k): cats == k for k in np.unique(cats)})
    results = {}
    for k, mask in labels.items():
        metrics = {t: paired_metrics((x[t] - refs["total"])[mask]) for t in PRED}
        phases = {"all": mask}
        for j, w in enumerate(("short", "medium", "long")):
            phases[w] = mask & (np.arange(len(cats)) % 3 == j)
        values = {
            z: aggregate({f: v[m] for f, v in x.items()}, {f: v[m] for f, v in refs.items()})
            for z, m in phases.items()
        }
        results[k] = dict(whole=metrics, terms=values)
        print(
            k,
            "pairs",
            mask.sum() // 3,
            "mae",
            np.round([metrics[z]["mae"] for z in PRED], 4),
            "Coulomb CP / point",
            np.round([values["all"]["cp_mae"], values["all"]["point_mae"]], 4),
        )
    print(
        save(
            root / "evidence/development.json",
            dict(
                dev=stamp,
                geometry=CONTACTS,
                poses=POSES,
                code=digest(Path(__file__)),
                results=results,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("stamp")
    a = p.parse_args()
    measure(a.root, a.stamp)
