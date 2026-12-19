"""Replay PH and compare BAH on all prior pairs, using stored single-template coefficients."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from field_response import common as c
from field_response.common import require
from medium_contacts import panel
from molecular_anchor import evaluate as old
from molecular_anchor import fit, graph, pairs
from native_quadrupole import evaluate as engine
from split_readout import predict
from symmetry_filter import stability

STABLE = "392900ee568c711c7861be2cb892148551f2d3026fe574d436af6e2ed27a34ba"


def pack(v, g):
    return np.column_stack(
        (
            v,
            np.sqrt(np.mean(g * g, axis=(1, 2))),
            abs(g).max((1, 2)),
            np.linalg.norm(g, axis=2).max(1),
        )
    )


def signature():
    return dict(
        program=c.digest(__file__),
        head=STABLE,
        operator=stability.signature(),
        parent=pairs.signature(old.PIN),
        replay=old.LOCK,
    )


def run(a):
    tables = stability.locked(a.root, STABLE)
    signed = pairs.locked(a.parent, old.PIN, old.LOCK)
    pred, _, _ = fit.lock(a.parent, old.PIN)
    doc, templates = graph.frozen(a.contacts, a.prior)
    source = {
        k: dict(
            parent=t["parent"],
            reduced=pred["tables"][k]["coefficients"]["projected"],
            adjusted=tables[k]["coeff"],
        )
        for k, t in templates.items()
    }
    summaries = {}
    values = {}
    for phase, count in pairs.COUNTS.items():
        _, ids, _ = predict.sealed(a.history, engine.PRIOR, phase)
        summary = {k: [] for k in ("parent", "projected", "smooth", "change")}
        for j, (i, r) in enumerate(panel.selected(doc, phase, count)):
            require(
                i == ids["indices"][j]
                and ids["keys"][j] == r["key"]
                and list(ids["names"][j]) == [r["left"], r["right"]],
                "Wrong pair",
            )
            x = panel.cartesian(doc, r, True)
            base, g = engine.run_pair(source, r, x, "parent")
            p, gp = engine.run_pair(source, r, x, "reduced")
            smooth, gs = engine.run_pair(source, r, x, "adjusted")
            summary["parent"].append(pack(base, g - g))
            summary["projected"].append(pack(p, gp - g))
            summary["smooth"].append(pack(smooth, gs - g))
            summary["change"].append(pack(smooth - p, gs - gp))
            if (j + 1) % 64 == 0:
                print(phase, j + 1, flush=True)
        all_rows = {k: np.concatenate(v) for k, v in summary.items()}
        for k in ("parent", "projected"):
            np.testing.assert_allclose(all_rows[k], signed[phase + "_" + k], atol=1e-10, rtol=0)
        y, token = old.targets(a, phase, ids)
        report = {
            k: old.report(all_rows[k], all_rows["parent"], y)
            for k in ("parent", "projected", "smooth")
        }
        report["change"] = old.report(all_rows["change"], None, None)
        summaries[phase] = dict(
            labels=token, methods=report, graphs=graph.COUNT[phase], pairs=count
        )
        print(
            phase,
            report["smooth"]["qm"]["mae"],
            report["smooth"]["atom_peak"]["maximum"],
            report["change"]["change"]["mae"],
            report["change"]["atom_peak"]["maximum"],
        )
        for k, arr in all_rows.items():
            values[phase + "_" + k] = arr
    path = a.root / "records/pairs.npz"
    require(not path.exists(), "Previous outputs")
    np.savez(path, **values)
    print(
        c.save(
            path.with_suffix(".json"),
            dict(signature=signature(), summary=summaries, arrays=c.digest(path)),
        )
    )


def locked(root, pin):
    path = root / "records/pairs.npz"
    d = c.read(path.with_suffix(".json"), pin)
    require(signature() == d["signature"] and c.digest(path) == d["arrays"], "Incorrect comparison")
    with np.load(path, allow_pickle=False) as npz:
        return dict(npz)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "parent", "contacts", "prior", "history", "previous", "forces", "joint"):
        parser.add_argument(k, type=Path)
    torch.set_num_threads(1)
    run(parser.parse_args())
