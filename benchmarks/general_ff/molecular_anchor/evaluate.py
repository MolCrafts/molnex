"""After locking all outputs, compare molecular targets and independent frozen-density J."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from field_response import common as c
from field_response.common import require
from molecular_anchor import data, fit, graph, pairs
from molecular_anchor import operator as op
from native_quadrupole import evaluate as earlier
from split_readout import metrics, predict, score

PIN = "5c3ff1e387d25bfd8d633b561eadb81b3d1f5b0c6e6903a89a90dad56a7ee1d1"
LOCK = "06b8d92f4b7ba3c30e2c5fc1e2cc20ca9f9e0f4d3b4e72b09a2c4ec7ac1ecc51"
MOMENTS = {
    "fit": graph.TRAIN,
    "dev": "54700a8621a29f0c0f126ea6f2798e57bbe4bac9e5a9af2352027ff68a531ffa",
    "confirm": "70ce7c4ace70754334c85ed37981a99ed1ff310994b12f659a80b303976bfca6",
}


def dist(values):
    x = np.asarray(values, float)
    require(x.ndim == 1 and np.isfinite(x).all() and len(x) > 0, "Empty or nonfinite statistic")
    return dict(
        mean=float(x.mean()),
        rms=float(np.sqrt(np.mean(x * x))),
        maximum=float(x.max()),
        minimum=float(x.min()),
        median=float(np.median(x)),
        p95=float(np.percentile(x, 95)),
    )


def norm(a):
    return dict(
        dipole=dist(np.linalg.norm(a[:, :3], axis=1)),
        quadrupole=dist(np.linalg.norm(a[:, 3:], axis=1)),
    )


def label(root, phase, keys):
    rows = c.read(root / f"records/{phase}-moments.json", MOMENTS[phase])
    require(
        rows["split"] == phase
        and rows["predictions"] == (None if phase == "fit" else PIN)
        and set(rows["targets"]) == set(keys)
        and len(keys) == graph.COUNT[phase],
        "Mismatched reference set",
    )
    return rows


def isolated(root, sources, stats, models, phase, keys):
    d = label(root, phase, keys)
    truth = np.array([data.target(d["targets"][k]) for k in keys])
    targets = d["targets"]
    values = {m: np.array([models[k]["moments"][m] for k in keys]) for m in fit.MODES}
    for k in ("direct", "projected"):
        require(np.all(np.isfinite(values[k])), "NaN export")
    actual = []
    info = {}
    for i, k in enumerate(keys):
        s = data.build(sources[k], stats)
        delta = truth[i] - s.origin
        a = s.inverse @ delta
        template = sources[k][0]
        coeff = s.emit(a)
        y = op.measured(dict(template, coeff=coeff.tolist()), sources[k][1])
        np.testing.assert_allclose(s.origin + s.a @ a, y, atol=1.0e-6, rtol=0)
        actual.append(y)
        change = float(abs(coeff - s.base).max())
        noise = (
            max(
                float(np.linalg.norm(s.inverse @ (data.target(o) - truth[i])))
                for o in targets[k]["orientations"].values()
            )
            if len(targets[k]["orientations"]) > 1
            else None
        )
        info[k] = dict(
            **models[k]["audit"],
            oracle=float(np.linalg.norm(a)),
            max_coefficient=change,
            amplified_spread=noise,
        )
    array = np.stack(actual)
    summary = {m: norm(v - truth) for m, v in dict(**values, teacher=array).items()}
    fields = {
        j: dist([r[j] for r in info.values() if r[j] is not None])
        for j in next(iter(info.values()))
    }
    summary.update(reference=norm(truth))
    cond = [r["condition"] > 1.0e6 for r in info.values()]
    fraction = sum(r["unseen"] ** 2 for r in info.values()) / sum(
        r["raw"] ** 2 for r in info.values()
    )
    print(
        phase,
        [
            (m, round(v["dipole"]["mean"], 6), round(v["quadrupole"]["mean"], 6))
            for m, v in summary.items()
        ],
    )
    print(phase, sum(cond), fields["max_coefficient"], fraction)
    return dict(
        graphs=len(keys),
        orientations=d["count"],
        label_check=d["audit"],
        norms=summary,
        census=fields,
        ill_conditioned=sum(cond),
        energy_fraction=fraction,
        diagnostics=info,
        largest=max(info, key=lambda name: info[name]["max_coefficient"]),
        singles=sum(len(r["orientations"]) == 1 for r in targets.values()),
        template_gap=float(abs(values["direct"] - values["projected"]).max()),
    )


def targets(a, phase, ids):
    _, true, token = score.targets(
        a.history,
        a.previous,
        a.forces,
        a.joint,
        phase,
        ids,
        earlier.PRIOR,
        earlier.HISTORY if phase == "confirm" else None,
    )
    return true, token


def report(rows, anchor, y):
    def sub(index):
        p = rows[index]
        j = int(np.argmax(p[:, 5]))
        response = dict(
            change=metrics.summary(p[:, :4] if anchor is None else p[:, :4] - anchor[index, :4]),
            atom_rms=dist(p[:, 4]),
            atom_peak=dist(p[:, 5]),
            atom_norm=dist(p[:, 6]),
            peak_row=int(np.arange(len(rows))[index][j]),
        )
        if y is not None:
            response.update(qm=metrics.summary(p[:, :4] - y[index]))
        return response

    return dict(**sub(slice(None)), by_distance=[sub(slice(j, None, 3)) for j in range(3)])


def pair_metrics(a, phase, raw):
    _, ids, _ = predict.sealed(a.history, earlier.PRIOR, phase)
    y, token = targets(a, phase, ids)
    rows = {name: raw[phase + "_" + name] for name in pairs.MODES}
    require(
        len(y) == 3 * pairs.COUNTS[phase] and all(r.shape == (len(y), 7) for r in rows.values()),
        "Unexpected rows",
    )
    np.testing.assert_allclose(
        rows["direct"][:, :4] - rows["projected"][:, :4], rows["null"][:, :4], atol=1e-12, rtol=0
    )
    summary = {name: report(rows[name], rows["parent"], y) for name in fit.MODES}
    summary["null"] = report(rows["null"], None, None)
    for name, v in summary.items():
        print(
            phase, name, v.get("qm", {}).get("mae"), v["change"]["mae"], v["atom_peak"]["maximum"]
        )
    return dict(labels=token, count=len(ids["keys"]), frames=len(y), comparison=summary)


def run(a):
    pred, _, stats = fit.lock(a.root, PIN)
    raw = pairs.locked(a.root, PIN, LOCK)
    sources, _, _ = data.load(a.root, a.contacts, a.prior)
    ix = c.read(a.root / "records/graphs.json", data.GRAPHS)["index"]
    molecular = {
        k: isolated(
            a.root,
            sources,
            stats,
            pred["tables"],
            k,
            [key for key, v in ix.items() if v["phase"] == k],
        )
        for k in graph.COUNT
    }
    paired = {k: pair_metrics(a, k, raw) for k in pairs.COUNTS}
    print(
        c.save(
            a.root / "records/evaluation.json",
            dict(
                model=PIN,
                lock=LOCK,
                labels=MOMENTS,
                program=c.digest(__file__),
                molecular=molecular,
                paired=paired,
            ),
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "contacts", "prior", "history", "previous", "forces", "joint"):
        parser.add_argument(key, type=Path)
    torch.set_num_threads(1)
    run(parser.parse_args())
