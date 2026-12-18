"""Reconstruct exact site parameters of a curve before diagnosing secant failures."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from cluster_transfer import data
from native_rank import selection
from native_release import finite
from nonbonded.identity import save
from nonbonded.pair_export import INNER, pair_value
from rank_cluster import export


def examples(a):
    rows, _ = data.inputs(a.base)
    cfg = data.setting("s27r0")
    meta = selection.plan(a.weights, cfg, sorted({z for r in rows for z in r["elements"]}))
    net = selection.load(a.weights, meta)
    for index, curve in [(386, 14), (405, 21)]:
        _, items, _ = export.decode(data.request(rows[index], "s27r0"))
        tables, _ = selection.evaluate(items, net, meta)
        first, last = tables.values()
        unique = {}
        for i in range(len(first["q"])):
            for j in range(len(last["q"])):
                left = (first, i)
                right = (last, j)
                x = finite.pair(left, right)
                y = finite.pair(right, left)
                unique.setdefault(tuple(x) + tuple(y), (x, y))
        left, right = list(unique.values())[curve]
        yield index, curve, left, right


def run(a):
    torch.set_num_threads(1)
    records = {}
    for idx, curve, left, right in examples(a):
        records[str(idx)] = dict(tag=curve, a=list(left), b=list(right))
        for n in (3440, 3441, 3442, 5000, 7500, 10000):
            x = np.linspace(INNER, 17, n)
            e, f = pair_value(x, left, right, 332.06371, taper=14.0, cut=17.0)
            s = -np.diff(e) / np.diff(x)
            bad = np.where((f[1:-1] - s[:-1]) * (f[1:-1] - s[1:]) > 0)[0] + 1
            print(
                idx,
                n,
                len(bad),
                [
                    (round(float(x[i]), 6), float(f[i]), float(f[i] - s[i - 1]), float(f[i] - s[i]))
                    for i in bad[:4]
                ],
            )
    print(save(a.dest, records))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["base", "weights", "dest"]:
        p.add_argument(k, type=Path)
    run(p.parse_args())
