"""Locked, disjoint-scaffold scoring. Q contrasts and E point observables stay separate."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from field_response import common as c
from planar_roles import fit
from planar_roles import linear as m

LOCK = "a78614839df625ea49a5ff28adaab316c851cdecf64e83d1109c2aa75aab5a95"
SEED = 116137
REPS = 4096


def sealed(root):
    info = c.read(root / "records/lock.json", LOCK)
    sig = info["selected"]
    file = root / "records/weights.npy"
    c.require(
        sig["program"] == c.digest(fit.__file__)
        and all(sig[k] == v for k, v in m.signature().items())
        and sig["order"] == list(m.TASKS)
        and sig["targets"] == list(m.TARGETS)
        and not info["scored_held"]
        and c.digest(file) == info["weights"],
        "Changed fit",
    )
    v = np.load(file, allow_pickle=False)
    c.require(
        v.shape == (2, m.SIZE, 2)
        and np.isfinite(v).all()
        and all(
            m.array_digest(w) == info["records"][kind]["hash"]
            for kind, w in zip(m.TASKS, v, strict=True)
        ),
        "Different weights",
    )
    return v


def paired(x, rng):
    samples = []
    for _ in range(REPS // 128):
        rows = rng.integers(0, len(x), size=(128, len(x)))
        samples.append(np.mean(x[rows], axis=1))
    ci = np.quantile(np.concatenate(samples), [0.025, 0.975], axis=0)
    return dict(mean=np.mean(x, axis=0).tolist(), low=ci[0].tolist(), high=ci[1].tolist())


def evaluate(rows, w, rng):
    target = np.concatenate([d.target for d in rows])
    predictions = []
    all_errors = []
    charge = []
    clipped = np.zeros(2, dtype=int)
    for d in rows:
        t = m.amplitudes(d.hidden, w)
        q, e = t.T
        cap = np.sum(abs(t) == m.LIMITS, axis=0)
        clipped += cap
        predictions.append(t)
        c.require(
            np.array_equal(t, -m.amplitudes(-d.hidden, w)) and np.isfinite(t).all(), "Asymmetry"
        )
        vals = [np.zeros_like(q), q, e, d.oracle()]
        compare = np.array([d.errors(v) for v in vals])
        objectives = 0.25 * compare[:, 0] ** 2 + compare[:, 1] ** 2
        c.require(objectives[-1] <= objectives.min() + 1.0e-7, "Upper bound did not minimize")
        all_errors.append(compare)
        charge.append(
            [np.mean(abs(d.target)), np.mean(abs(d.target - q)), np.mean(abs(d.target - e))]
        )
    a = np.asarray(charge)
    q, e = np.concatenate(predictions).T
    b = abs(target)
    strong = b > 0.005
    controlled = q[strong] * target[strong] > 0
    force_sign = float(controlled.mean())
    q_ci = paired(a[:, 1] - a[:, 0], rng)
    mae = a.mean(axis=0)
    difference = abs(q - target)
    c.require(np.isfinite(force_sign) and mae[0] > 0, "No measurable role difference")
    approved = bool(mae[1] < 0.8 * mae[0] and q_ci["high"] < 0 and force_sign > 0.75)
    charge_summary = dict(
        scaffold=mae.tolist(),
        mean_gap=float(2 * b.mean()),
        p95_gap=float(2 * np.percentile(b, 95)),
        site_mae=float(difference.mean()),
        predicted_gap_mae=float(2 * difference.mean()),
        zero_site=float(b.mean()),
        paired=q_ci,
        above=int(strong.sum()),
        correct=int(controlled.sum()),
        sign=force_sign,
        improve=int((a[:, 0] > a[:, 1]).sum()),
        signal=approved,
        q_vs_e_sign=float((q[strong] * e[strong] > 0).mean()),
        tails=[float(np.percentile(ar, 95)) for ar in (b, difference)],
    )
    results = np.asarray(all_errors)
    metrics = {}
    for k, key in enumerate(("R1", "Q", "E", "oracle")):
        v = results[:, k]
        delta = v - results[:, 0]
        info = dict(
            mean=v.mean(axis=0).tolist(),
            p95=np.percentile(v, 95, axis=0).tolist(),
            improved=(delta < 0).sum(axis=0).tolist(),
        )
        if k:
            info["paired"] = paired(delta, rng)
        metrics[key] = info
    e_fit = metrics["E"]
    replace = bool(
        all(k <= 0 for k in e_fit["paired"]["low"])
        and any(
            v < 0.90 * baseline and u < 0
            for v, baseline, u in zip(
                e_fit["mean"], metrics["R1"]["mean"], e_fit["paired"]["high"], strict=True
            )
        )
    )
    print(rows[0].kind, len(rows), len(target), charge_summary)
    print("effective", {k: v["mean"] for k, v in metrics.items()}, "decision", replace)
    return dict(
        groups=len(rows),
        centers=len(target),
        charges=charge_summary,
        point=metrics,
        clipped=clipped.tolist(),
        replace=replace,
        output=m.array_digest(np.column_stack([q, e])),
    )


def run(a):
    coeff = sealed(a.root)
    train = {r["group"] for r in m.measure.inputs(a.root, 1)}
    hold = {r["group"] for r in m.measure.inputs(a.root, 2)}
    c.require(
        len(train) == 6000 and len(hold) == 861 and train.isdisjoint(hold), "Mixed scaffold split"
    )
    samples = m.load(a.root, a.work, 2)
    rng = np.random.default_rng(SEED)
    metrics = {k: evaluate(samples[k], w, rng) for k, w in zip(m.TASKS, coeff, strict=True)}
    decisions = {
        k: dict(signal=d["charges"]["signal"], effective=d["replace"]) for k, d in metrics.items()
    }
    trial = dict(
        lock=LOCK,
        reference=m.GRAM[2],
        held=m.FROZEN[2],
        trials=REPS,
        seed=SEED,
        metrics=metrics,
        decisions=decisions,
        program=c.digest(__file__),
        production=False,
    )
    print(c.save(a.root / "records/score.json", trial))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "work"):
        p.add_argument(key, type=Path)
    run(p.parse_args())
