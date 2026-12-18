"""Stratified model comparisons based only on matched per-graph errors."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from field_response import common as c
from paired_response import pairs

# Both signed tables bind the same weights, observations and panel order.
PROGRAM_123 = "1c8ecc9617a132bf75db4343bebc09a7371b36e7ae133b116f42f7edd8e17da0"
SOURCE = "d09d2dd6b880fe9fc9fcf44b70e83fe7682fdfe5b719c79f80f0aae1b796e777"
MOLPY_SOURCE = "eef105839d590062f6868fd5fa9f65510007b96e9a8283fc76a38838a856972b"
PINS_123 = dict(
    pairs.PROOFS,
    geometry="174081d93e479b020ed5a93698742ea05513328c4c1e9e99d92a1959baf4b9a5",
    sites="ae1fb1d93af18dbd003d22bdf0bf401ddf553e9091106b64c02bef33c82f72f7",
)
RESAMPLES = 4096
SEED = 123241
CONTRASTS = {
    "r1_minus_8_full": (5, 2),
    "r1_minus_8_effective": (3, 0),
    "r1_minus_8_direct": (4, 1),
    "r1_increment": (5, 4),
    "b8m_increment": (2, 1),
}


def indices(net, seed=SEED):
    """Keep charge counts fixed, sampling graph indices with replacement in each stratum."""
    rng = np.random.default_rng(seed)
    return np.hstack(
        [
            rng.choice(ids, size=(RESAMPLES, len(ids)))
            for k in np.unique(net)
            if len(ids := np.flatnonzero(net == k))
        ]
    )


def bootstrap(values, idx):
    y = values[idx].mean(axis=1)
    return dict(
        mean=float(values.mean()),
        ci=np.quantile(y, [0.025, 0.975]).tolist(),
        improved=int((values < -1e-10).sum()),
        worsened=int((values > 1e-10).sum()),
    )


def metrics(r, idx):
    # All statistics have one observation per graph, including the two-frame RMS.
    a, b, shared, change, floor = r.T
    total = (a * a + b * b) * 0.5
    avg = shared**2
    variable = change**2 * 0.25
    np.testing.assert_allclose(total, avg + variable, rtol=1e-11, atol=1e-10)
    c.require((total > 0).all() and (change >= floor - 1.0e-10).all(), "Invalid squared error")
    mass = variable[idx].mean(1) / total[idx].mean(1)
    return dict(
        first_D=float(a.mean()),
        second_D=float(b.mean()),
        floor_D=float(floor.mean()),
        response_D=float(change.mean()),
        response_rms_D=float(np.sqrt(np.mean(change**2))),
        shared_rms_D=float(np.sqrt(avg.mean())),
        two_rms_D=float(np.sqrt(total.mean())),
        fraction=float(variable.mean() / total.mean()),
        ci=np.quantile(mass, [0.025, 0.975]).tolist(),
        second_worse=int((b > a).sum()),
    )


def group(rows, mode):
    n = len(rows)
    net = np.array([r["net"] for r in rows])
    data = np.array([r[mode]["values"] for r in rows])
    target = np.array([r[mode]["reference_D"] for r in rows])
    predicted = np.array([r[mode]["prediction_D"] for r in rows])
    e = np.array([r[mode]["increment"] for r in rows])
    samples = indices(net)
    c.require(
        data.shape == (n, len(pairs.METHODS), 5)
        and predicted.shape == (n, 6)
        and np.isfinite(data).all()
        and np.isfinite(target).all(),
        "Expected common graph support",
    )
    methods = {}
    for i, name in enumerate(pairs.METHODS):
        stat = metrics(data[:, i], samples)
        stat["predicted_change_D"] = float(predicted[:, i].mean())
        methods[name] = stat
    diffs = {}
    for k, (a, b) in CONTRASTS.items():
        diffs[k] = dict(
            response=bootstrap(data[:, a, 3] - data[:, b, 3], samples),
            shared=bootstrap(data[:, a, 2] - data[:, b, 2], samples),
        )
    increments = {}
    for j, (a, b) in enumerate(((2, 1), (5, 4))):
        cross, cost = e[:, j].T
        change = data[:, a, 3] ** 2 - data[:, b, 3] ** 2
        np.testing.assert_allclose(change, cross + cost, rtol=0, atol=1e-9)
        increments[pairs.METHODS[a]] = dict(
            cross_D2=float(cross.mean()),
            cost_D2=float(cost.mean()),
            mean_D2=float(change.mean()),
            opposes_error=int((cross < 0).sum()),
        )
    return dict(
        n=n,
        methods=methods,
        difference=diffs,
        increments=increments,
        reference_D=float(target.mean()),
    )


def signed_terms(root):
    path = root / "records/terms.json"
    source = c.digest(path)
    c.require(source in (SOURCE, MOLPY_SOURCE), "Unregistered paired terms")
    d = c.read(path, source)
    program = PROGRAM_123 if source == SOURCE else c.digest(pairs.__file__)
    pins = PINS_123 if source == SOURCE else pairs.PROOFS
    rows = d["rows"]
    c.require(
        d["spec"] == pairs.SPEC == c.digest(root / "evidence/spec.md")
        and d["program"] == program
        and d["pins"] == pins
        and d["panels"] == pairs.quantum.PANELS
        and d["methods"] == list(pairs.METHODS)
        and len(rows) == 288,
        "Stale comparison",
    )
    return source, rows


def run(root):
    source, rows = signed_terms(root)
    cases = {"pooled": rows, **{str(k): [r for r in rows if r["net"] == k] for k in (-1, 0, 1)}}
    cases["without_nh2"] = [r for r in rows if not r["eligible_nh2"]]
    stats = {a: {k: group(v, a) for k, v in cases.items()} for a in ["heavy", "all"]}
    print("paired differences", stats["heavy"]["pooled"]["difference"])
    print(
        c.save(
            root / "records/results.json",
            dict(
                source=source,
                program=c.digest(__file__),
                spec=pairs.SPEC,
                seed=SEED,
                resamples=RESAMPLES,
                post_hoc=True,
                production=False,
                models=list(pairs.METHODS),
                coverage=pairs.PROOFS["coverage"],
                geometry_flags=np.sum([r["flagged"] for r in rows], axis=0).tolist(),
                sites_changed=sum(r["changed"] for r in rows),
                nh2=sum(r["eligible_nh2"] for r in rows),
                original_max_gap_D=max(r["gap"] for r in rows),
                stats=stats,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
