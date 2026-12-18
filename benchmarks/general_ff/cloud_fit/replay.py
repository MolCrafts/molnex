"""Control, replay and select a single discrete electrostatic table on both approved domains."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from spherical import COULOMB, cross_distances, valence_delta

from cloud_fit import kernel, sites
from cloud_fit.field import REFERENCE
from cloud_fit.joining import PROTOCOL
from fixed_fit.selection import audit
from generalization import development
from generalization.geometry import pull
from generalization.replay import score
from nonbonded.identity import digest, save

CONTROLS = ("physical", "effective")


def profiles(work):
    trained, sources = audit(work, kernel.ARMS, kernel.TOTAL, kernel.REPORT, (256, 2), score)
    result = {k: dict(weights=np.zeros((256, 2)), step=0) for k in CONTROLS}
    for k, v in trained.items():
        w = v["weights"]
        active = kernel.ACTIVE[kernel.ARMS.index(k)]
        if (w[:, np.array(active) == 0] != 0).any():
            raise ValueError("Inactive coefficients changed")
        result[k] = v
    return result, sources


def cloud(row):
    q, v, k = [np.asarray(row[k], float) for k in ("q", "core", "grid")]
    return np.column_stack((q, v, v - q, k))


def energies(table_a, table_b, d):
    # Evaluate the exponent grid by an independent NumPy partial fraction path.
    qa, ca, va, ka = np.moveaxis(table_a, -1, 0)[:, None, :, None, :]
    qb, cb, vb, kb = np.moveaxis(table_b, -1, 0)[:, None, None, :, :]
    r = d[:, :, :, None]
    corr = valence_delta(r, (ca, va, ka), (cb, vb, kb))
    return (COULOMB * (qa * qb + corr) / r).sum((1, 2))


def evaluate(root, base, production, work, weights):
    transform = development.transform(root)

    def make(table, x):
        h, fields = sites.table_input(table, x, transform)
        variants = []
        for name, w in weights.items():
            q, k = sites.correct(h, fields, w, name.startswith("effective"))
            core = fields[:, 3]
            variants.append(np.column_stack((q, core, core - q, k)))
        return np.stack(variants, axis=1)

    cache = development.Cache(production, make)
    pairs = []
    out = []
    graphs = {}
    for g, a, b, x, label in development.rows(root, base):
        valid = label["valid"]
        if not valid.any():
            continue
        left, inputs = cache.get(a)
        right, target = cache.get(b)
        if label["organic"]:
            graphs[g["left"]] = inputs[:, :, 0]
            graphs[g["right"]] = target[:, :, 0]
        d = cross_distances(x[valid], len(left["z"]))
        pred = energies(inputs, target, d)
        if not len(pairs) % 13:
            swapped = energies(target, inputs, d.transpose(0, 2, 1))
            np.testing.assert_allclose(pred, swapped, atol=1.0e-9, rtol=1.0e-13)
        out.append(
            dict(
                y=label["coulomb"][valid],
                pred=pred,
                group=np.full(len(d), len(pairs)),
                domain=np.full(len(d), label["organic"]),
            )
        )
        pairs.append(g["pair"])
    data = {k: np.concatenate([x[k] for x in out]) for k in out[0]}
    if len(pairs) != 737 or len(data["y"]) != 22286 or data["domain"].sum() != 1536:
        raise ValueError("Changed dev coverage")
    h, iso = pull(work / "records", "isolated", REFERENCE)
    start = 0
    errors = []
    for i, v in enumerate(h["records"]):
        n = v["atoms"]
        if v["phase"] == "dev":
            from reference import DEBYE

            q = graphs[v["id"]]
            pred = (q.T @ iso["x"][start : start + n]) * DEBYE
            errors.append(np.linalg.norm(pred - iso["mu"][i], axis=1))
        start += n
    if len(errors) != 23:
        raise ValueError("Wrong isolated dev set")
    data["mu"] = np.stack(errors)
    return data, pairs, dict(graphs=len(cache.memo), error=cache.worst)


def metrics(data, weights):
    result = {}
    for j, name in enumerate(weights):
        e = data["pred"][:, j] - data["y"]
        cell = development.scores(e, data["group"], data["domain"])
        result[name] = dict(**cell, mu_dev=float(data["mu"][:, j].mean()))
    return result


def replay(root, base, production, work):
    if digest(work / "evidence/training.md") != PROTOCOL:
        raise ValueError("Changed training signature")
    selected, sources = profiles(work)
    data, pairs, check = evaluate(
        root, base, production, work, {k: v["weights"] for k, v in selected.items()}
    )
    h, a = pull(work / "cache", "fitting", sources["data"])
    use = a["valid"] & a["dev"]
    if pairs != [h["records"][i] for i in np.unique(a["pair"][use])]:
        raise ValueError("Unknown pair")
    np.testing.assert_array_equal(data["y"], a["y"][use])
    np.testing.assert_array_equal(data["domain"], a["domain"][use])
    np.testing.assert_allclose(data["pred"][:, 0], a["cp"][use], atol=1.0e-9, rtol=0.0)
    result = metrics(data, selected)
    report = {}
    for k, item in result.items():
        row = selected[k]
        if row["step"]:
            for tag, value in item.items():
                np.testing.assert_allclose(value, row["metrics"][tag], atol=1.0e-9, rtol=1.0e-13)
        report[k] = dict(**item, step=row["step"])
        print(k, report[k], flush=True)
    choice = min(report, key=lambda k: report[k]["score"])
    loc = work / "results/development.npz"
    np.savez(loc, **data)
    print(
        choice,
        save(
            work / "results/replay.json",
            dict(
                sources=sources,
                protocol=PROTOCOL,
                choice=choice,
                scores=report,
                encoder=check,
                records=pairs,
                arrays=digest(loc),
                program=digest(Path(__file__)),
                lookup=digest(Path(sites.__file__)),
                development=digest(Path(development.__file__)),
            ),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "base", "production", "work"):
        p.add_argument(k, type=Path)
    torch.set_num_threads(1)
    replay(**vars(p.parse_args()))
