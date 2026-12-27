"""Make matched sources for the two-body audit without touching dimer targets."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from field_response import common as c
from field_response.common import require
from molecular_anchor import data, graph
from molecular_anchor import evaluate as old
from molecular_anchor import operator as op
from molecular_anchor.calibrate import maxdiff
from source_operator import calibrate
from surface_readout import evaluate as previous
from surface_readout import fit, grid, linear, surface

CALIBRATION = "f58f99ac666b5f8463ed8830b74febce719dea4007bbfe09db0e22d32e2727f7"
SCORES = "70a1bd20437b94208cd894dd0e026b1395ccb05882068d667d017ca4b90b7bcc"
VARIANTS = ("parent", "reduced", "F", "JF", "T")
MODES = tuple(f"{exponent}_{name}" for exponent in ("k", "r") for name in VARIANTS) + ("r_TR",)


def signature():
    return dict(
        source=c.digest(__file__),
        calibration=CALIBRATION,
        kernel=calibrate.signature(),
        grid=previous.signature(),
        scores=SCORES,
    )


@torch.inference_mode()
def original(parent, h, eq, loaded):
    view = loaded[0]
    sm = parent["smiles"]
    elements = tuple(sorted(set(parent["z"])))
    info, _, groups, out, hidden = graph.selection.inference.evaluate_graph(sm, view(elements))
    row = graph.selection.inference.describe(sm, info, groups, out, hidden)[0]
    for key in ("q", "core", "z", "net"):
        require(row[key] == parent[key], "Non-grid terms changed")
    np.testing.assert_allclose(hidden, h, atol=1.0e-10, rtol=0)
    np.testing.assert_array_equal(groups, eq)
    np.testing.assert_array_equal(out["physical"]["coefficients"].numpy(), parent["coeff"])
    return dict(parent, grid=row["grid"])


def teacher(item, stats, probes, target, scale):
    sm = data.build(item, stats)
    parts = linear.components(item, probes, sm, target)
    (
        u,
        _,
    ) = surface.probe_system(parts, scale)
    return sm.emit(u).tolist()


def fields(row, x, probes, target):
    diff = op.measured(row, x) - data.target(target)
    values = []
    for arr in probes:
        d = grid.observed(row, x, arr[:, :3]) - arr[:, 3:]
        e = np.mean(d * d, axis=0)
        values.extend((np.sqrt(e[0]), np.sqrt(e[1:].sum())))
    return np.r_[np.linalg.norm(diff[:3]), np.linalg.norm(diff[3:]), values]


def table(record, mode):
    require(mode in MODES, "Unknown diagnostic table")
    grid_key, moment = mode.split("_")
    k = record["base"]["grid"] if grid_key == "k" else record["original"]
    return dict(record["base"], grid=k, coeff=record["coeff"][moment])


def run(root, contacts, prior, anchors, earlier, weights):
    check = c.read(root / "records/calibration.json", CALIBRATION)
    require(
        check["signature"] == calibrate.signature()
        and len(check["probes"]) == 6
        and c.digest(root / "evidence/spec.md") == calibrate.SPEC,
        "Wrong calibration",
    )
    proof = c.read(earlier / "records/evaluation.json", SCORES)
    require(proof["signature"] == previous.signature(), "Changed surface evaluation")
    results = c.read(earlier / "records/scores.json", proof["scores"])
    sources, _, _ = data.load(anchors, contacts, prior)
    doc, cached = graph.frozen(contacts, prior)
    model, _, stats = fit.locked(earlier, previous.PIN)
    loaded = graph.loader(weights, graph.ELEMENTS)
    scale = np.asarray(model["train"]["JF"]["scale"])
    records = {}
    summary = {}
    for phase in ("dev", "confirm"):
        tags = [k for k in cached if doc["monomers"][k]["split"] == phase]
        references = old.label(anchors, phase, tags)["targets"]
        arrays = grid.load(earlier, phase, previous.GRIDS[phase], tags, previous.PIN)
        obs = {mode: [] for mode in MODES}
        peak = 0.0
        for tag in tags:
            base, x, h, eq = sources[tag]
            fresh = original(base, h, eq, loaded)
            r = references[tag]
            probes = arrays[tag]
            assigned = {k: v["coeff"] for k, v in model["tables"][tag].items()}
            assigned.update(
                parent=base["coeff"],
                reduced=cached[tag]["reduced"],
                T=teacher(sources[tag], stats, probes, r, scale),
                TR=teacher((fresh, x, h, eq), stats, probes, r, scale),
            )
            record = dict(base=base, original=fresh["grid"], coeff=assigned, phase=phase)
            for mode in MODES:
                val = fields(table(record, mode), x, probes, r)
                obs[mode].append(val)
                if mode.startswith("k_"):
                    method = mode[2:]
                    prior_value = results[tag]["methods"]["teacher" if method == "T" else method]
                    err = np.asarray(prior_value["error"])
                    ref = np.r_[
                        np.linalg.norm(err[:3]), np.linalg.norm(err[3:]), prior_value["grid"]
                    ]
                    peak = max(peak, maxdiff(val, ref))
            require(peak < 1.0e-9, "Reference reconstruction failed")
            records[tag] = record
            if len(records) % 32 == 0:
                print(phase, len(records), peak, flush=True)
        summary[phase] = dict(
            count=len(tags),
            replay=peak,
            methods={name: np.mean(rows, axis=0).tolist() for name, rows in obs.items()},
        )
        print(
            phase,
            "R1",
            summary[phase]["methods"]["r_parent"],
            "TR",
            summary[phase]["methods"]["r_TR"],
            flush=True,
        )
    require(len(records) == 192, "Incomplete panel")
    print(
        c.save(
            root / "records/sources.json",
            dict(signature=signature(), summary=summary, sites=records, release=False),
        )
    )


def locked(root, pin):
    d = c.read(root / "records/sources.json", pin)
    require(
        not d["release"] and d["signature"] == signature() and len(d["sites"]) == 192,
        "Incorrect sources",
    )
    return d["sites"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "contacts", "prior", "anchors", "earlier", "weights"):
        p.add_argument(k, type=Path)
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
