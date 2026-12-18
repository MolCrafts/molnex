"""Compare all locked predictions to paired, retrospective labels."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from nonbonded.identity import digest, save
from radial_roles import check, train
from split_readout import metrics, predict, score
from split_readout.kernel import checked


def measure(data, total, j, names):
    err = metrics.errors(data, total, j)
    n = len(names)
    checked(
        len(total) == 3 * n
        and names.shape == (n, 2)
        and len({tuple(sorted(v)) for v in names}) == n,
        "Wrong held-out panel",
    )
    groups = {}
    for key, select in {
        "all": slice(None),
        "near": slice(0, None, 3),
        "mid": slice(1, None, 3),
        "far": slice(2, None, 3),
    }.items():
        summary = {k: metrics.summary(val[select]) for k, val in err.items()}
        terms = {}
        for tag in (*train.NAMES, "keep", "78", "88"):
            for mode in train.KINDS:
                name = mode + tag
                source = "j72" if tag == "78" else "j88"
                terms[name] = metrics.quadratic(
                    err[source][select], err["r" + name][select], err[name][select]
                )
        groups[key] = dict(metrics=summary, terms=terms)
    means = {k: metrics.intervals(v).reshape(n, 3, 2).mean(1) for k, v in err.items()}
    contrasts = []
    for m in ("s", "p", "rs", "rp"):
        contrasts.extend(
            (m + train.MAIN, m + tag) for tag in ("78rC", "60xC", "78xT", "keep", "78", "88")
        )
        for prior in train.LEVELS[0]:
            for target in train.LEVELS[2]:
                if prior + target != "78C":
                    contrasts.append((m + prior + "x" + target, m + prior + "r" + target))
    differences = metrics.paired.compare(means, names, sensitivity=True, contrasts=contrasts)
    main = all(
        differences[mode + "78xC-" + mode + "78rC"][unit]["both"]
        for mode in ("s", "p", "rs", "rp")
        for unit in ("pairs", "endpoints")
    )
    return dict(
        groups=groups,
        contrasts=differences,
        main=main,
        pairs=n,
        frames=len(total),
        resamples=metrics.paired.SAMPLES,
        seed=metrics.paired.SEED,
    )


def run(root, source, previous, forces, joint, phase, pin, new):
    out = root / f"records/{phase}.json"
    checked(not out.exists(), "No replacement")
    release = train.sealed(root, pin)
    prediction, ids, _ = predict.sealed(source, check.LOCK, phase)
    with np.load(root / f"release/{phase}.npz", allow_pickle=False) as f:
        own = dict(f)
    for k, v in ids.items():
        np.testing.assert_array_equal(own.pop(k), v)
    checked(sorted(own) == release["cases"][phase]["models"], "Unmatched cases")
    np.testing.assert_allclose(own.pop("j88"), prediction["j88"], atol=1e-8, rtol=0)
    checked(not set(own).intersection(prediction), "Changed baseline")
    total, j, token = score.targets(source, previous, forces, joint, phase, ids, check.LOCK, new)
    r = measure({**prediction, **own}, total, j, ids["names"])
    print("main", r["main"])
    for tag in (*train.NAMES, "keep", "78", "88"):
        print(tag, *[r["groups"]["all"]["metrics"][mode + tag]["mae"] for mode in ("p", "rp")])
    print(save(out, dict(label=token, split=phase, lock=pin, signature=digest(__file__), **r)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "source", "previous", "forces", "joint"):
        parser.add_argument(name, type=Path)
    parser.add_argument("phase", choices=train.PHASES)
    parser.add_argument("pin")
    parser.add_argument("--new")
    run(**vars(parser.parse_args()))
