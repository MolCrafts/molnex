"""Additional diagnostic predictions for the separate study 128, never touching QM files."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from charge_projection import bridge, forecast, transfer
from compression import measure
from deformation import frozen, response
from deformation_check import supplement
from field_response.common import require
from nonbonded.identity import digest


def valence(table, q):
    """Keep each element's inner shells, width and higher moments unchanged."""
    original = table[:, 1]
    shells = table[:, 7:12]
    require(
        np.isfinite(q).all() and np.max(abs(original - q)) <= transfer.LIMIT + 1e-10,
        "Wrong charges",
    )
    last = (shells > 0).sum(1) - 1
    index = np.arange(len(table))
    require(
        (last >= 0).all() and np.array_equal(shells > 0, np.arange(5)[None, :] <= last[:, None]),
        "Shell assignment",
    )
    adjusted = table.copy()
    adjusted[:, 1] = q
    adjusted[index, 7 + last] += original - q
    require((adjusted[index, 7 + last] > 0).all(), "Exhausted valence")
    np.testing.assert_allclose(
        original + shells.sum(1), q + adjusted[:, 7:12].sum(1), rtol=0, atol=1e-10
    )
    return adjusted


@torch.inference_mode()
def run(a):
    name, params = forecast.weights(a.root, a.token)
    models = bridge.load(a)
    sample = supplement.load(a.panel)
    tables = {"prior": sample.static["prior"]}
    modes = {"shared": "prior", "r1": "r1"}
    tabs = {k: [] for k in modes}
    updates = {k + "_calibrated": [] for k in modes}
    graphs = [frozen.parse(r) for r in sample.cases]
    start = 0
    gap = 0.0
    caps = {k: 0 for k in modes}
    for i, states in bridge.sections(models, sample.cases):
        n = len(sample.cases[i]["z"])
        sl = slice(start, start + n)
        for key, baseline in modes.items():
            g = states[key]
            frozen_table = sample.static[baseline][sl]
            gap = max(gap, float(abs(frozen_table[:, 1:7] - g.state[:, :6]).max()))
            t = transfer.corrected(g, models[2][key], params[key])
            tabs[key].append(valence(frozen_table, t.charges))
            updates[key + "_calibrated"].append(t)
            caps[key] += int(abs(t.charges - g.q).max() >= transfer.LIMIT - 1e-10)
        start += n
    require(gap < 1e-8 and start == len(tables["prior"]), "Different baselines")
    for key, t in tabs.items():
        v = np.concatenate(t)
        measure.check(v, graphs)
        tables[key + "_calibrated"] = v

    def corrections(i, sl):
        r = sample.cases[i]
        x = np.array((r["x"], r["alternate"]))
        return {k: response.corrections(v[i], x) for k, v in updates.items()}

    print(gap, caps)
    print(
        supplement.write(
            sample,
            graphs,
            tables,
            corrections,
            a.root / "records",
            dict(
                choice=name,
                readout=a.token,
                code=digest(__file__),
                forecast=digest(forecast.__file__),
                peak_gap=gap,
                capped=caps,
                exploratory=True,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "base", "dev", "student", "compact", "panel"):
        p.add_argument(k, type=Path)
    p.add_argument("token")
    run(p.parse_args())
