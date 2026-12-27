"""Direct contrasts by distance, accounting for shared monomer identities."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from field_response import common as c
from field_response.common import require
from generalization.paired import endpoint
from medium_contacts import panel
from molecular_anchor import evaluate as old
from molecular_anchor import pairs as history
from native_quadrupole import evaluate as replay
from source_operator import calibrate, forecast, isolate
from split_readout import metrics, predict

CONTRASTS = [
    ("k_T_J", "k_parent_J"),
    ("k_T_J", "k_JF_J"),
    ("k_T_C", "k_T_J"),
    ("k_JF_C", "k_JF_J"),
    ("k_F_C", "k_F_J"),
    ("k_parent_C", "k_parent_J"),
    ("k_T_C", "k_parent_C"),
    ("k_T_C", "k_parent_J"),
    ("r_T_J", "k_T_J"),
    ("r_TR_J", "r_T_J"),
    ("r_TR_C", "r_TR_J"),
    ("r_TR_C", "k_T_C"),
    ("k_T_C", "k_JF_C"),
    ("k_JF_C", "k_parent_J"),
    ("r_parent_C", "r_parent_J"),
    ("r_TR_C", "r_parent_C"),
    ("r_TR_J", "r_parent_J"),
]


def interval(series, names):
    out = {}
    for j, key in enumerate(("all", "near", "middle", "far")):

        def take(k):
            y = series[k].reshape(len(names), 3, 2)
            return y.mean(1) if j == 0 else y[:, j - 1]

        contrast = np.column_stack([take(x) - take(y) for x, y in CONTRASTS])
        low, high = endpoint(contrast, names)
        out[key] = {}
        for i, (x, y) in enumerate(CONTRASTS):
            s = slice(i * 2, (i + 1) * 2)
            out[key][x + "-" + y] = dict(
                diff=contrast[:, s].mean(0).tolist(),
                lo=low[s].tolist(),
                hi=high[s].tolist(),
                less=(contrast[:, s] < 0).mean(0).tolist(),
            )
    return out


def describe(v):
    return dict(
        all=metrics.summary(v),
        near=metrics.summary(v[0::3]),
        middle=metrics.summary(v[1::3]),
        far=metrics.summary(v[2::3]),
    )


def phase_result(a, phase, arrays):
    _, ids, _ = predict.sealed(a.history, replay.PRIOR, phase)
    target, token = old.targets(a, phase, ids)
    features = {
        name.removeprefix(phase + "_"): data
        for name, data in arrays.items()
        if name.startswith(phase + "_")
    }
    anchor = features["k_parent_J"]
    summary = {}
    series = {}
    for mode in isolate.MODES:
        spherical = features[mode[0] + "_spherical"]
        for kind in ("J", "C"):
            name = mode + "_" + kind
            v = features[name]
            e = v[:, :4] - target
            series[name] = metrics.intervals(e)
            summary[name] = dict(
                qm=describe(e),
                multipole=describe(v[:, :4] - spherical),
                source_gap=describe(v[:, :4] - anchor[:, :4]),
                atom=old.dist(v[:, 5]),
                peak=int(np.argmax(v[:, 5])),
                worst_qm=int(np.argmax(series[name][:, 1])),
            )
            print(
                phase,
                name,
                np.round(
                    np.r_[
                        summary[name]["qm"]["all"]["mae"],
                        summary[name]["qm"]["near"]["mae"],
                        summary[name]["qm"]["far"]["mae"],
                    ],
                    4,
                ).tolist(),
            )
        effect = features[mode + "_difference"]
        summary[mode] = dict(
            dipole=describe(features[mode + "_D"]),
            quadrupole=describe(features[mode + "_Q"]),
            change=describe(effect[:, :4]),
            atom=old.dist(effect[:, 5]),
            peak=int(np.argmax(effect[:, 5])),
        )
    for name in ("k_spherical", "r_spherical"):
        summary[name] = dict(qm=describe(features[name] - target), value=describe(features[name]))
    return dict(
        label=token,
        names=len(set(ids["names"].ravel())),
        comparisons=interval(series, ids["names"]),
        metrics=summary,
        frames=len(target),
    )


def verify(phase, records, doc, sites, arrays):
    rows = panel.selected(doc, phase, history.COUNTS[phase])
    rng = np.random.default_rng(11102)
    tests = []
    for label in ("k_parent", "k_JF", "k_T", "r_TR"):
        info = records[phase]["metrics"]
        peak = int(info[label]["peak"])
        choices = {peak // 3, info[label + "_C"]["worst_qm"] // 3}
        for idx in sorted(choices):
            r = rows[idx][1]
            a, b = [isolate.table(sites[r[k]], label) for k in ("left", "right")]
            x = panel.cartesian(doc, r, True)
            errors = calibrate.probe(a, b, x, rng)
            got, _ = forecast.kernel.oracle(a, b, x)
            np.testing.assert_allclose(
                got,
                arrays[phase + "_" + label + "_C"][3 * idx : 3 * idx + 3, :4],
                atol=1e-7,
                rtol=0,
            )
            tests.append(dict(mode=label, index=idx, errors=errors))
    return tests


def run(a):
    raw = forecast.load(a.root, a.pin)
    doc, _ = isolate.graph.frozen(a.contacts, a.prior)
    sites = isolate.locked(a.root, forecast.SOURCES)
    results = {k: phase_result(a, k, raw) for k in history.COUNTS}
    selected = {k: verify(k, results, doc, sites, raw) for k in results}
    require(all(len(x) >= 4 for x in selected.values()), "Missing tail audits")
    print(
        c.save(
            a.root / "records/evaluation.json",
            dict(
                parent=a.pin,
                program=c.digest(__file__),
                signatures=forecast.signature(),
                summary=results,
                recheck=selected,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "contacts", "prior", "history", "previous", "forces", "joint"):
        p.add_argument(k, type=Path)
    p.add_argument("pin")
    torch.set_num_threads(1)
    run(p.parse_args())
