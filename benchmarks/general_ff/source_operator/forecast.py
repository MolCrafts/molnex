"""Freeze all source by exponent by operator combinations without using pair targets."""

from __future__ import annotations

import argparse
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from field_response import common as c
from field_response.common import require
from medium_contacts import panel
from molecular_anchor import pairs as history
from native_quadrupole import evaluate as replay
from native_rank.reference import ELECTRIC
from rigid_force import radial
from source_operator import isolate, kernel
from split_readout import predict
from surface_readout import pairs
from surface_readout.evaluate import LOCK, PIN
from symmetry_filter.evaluate import pack

SOURCES = "faf79792e01ebc41b009a8410eb79028227382865ea6ce1b653fe46e286632ee"
STATE = {}


def signature():
    return dict(
        program=c.digest(__file__),
        sources=SOURCES,
        source=isolate.signature(),
        paired=pairs.signature(PIN),
        reproduce=LOCK,
        radial=c.digest(radial.__file__),
    )


def one(job):
    j, r = job
    xyz = panel.cartesian(STATE["doc"], r, True)
    a, b = [STATE["sites"][r[k]] for k in ("left", "right")]
    results = {}
    canonical = None
    for mode in isolate.MODES:
        left, right = isolate.table(a, mode), isolate.table(b, mode)
        if mode in ("k_parent", "r_parent"):
            cp = np.column_stack(
                radial.charge(left, right, *radial.displacement(xyz, len(left["z"])))
            )
            results[mode[0] + "_spherical"] = cp * (ELECTRIC / radial.COULOMB)
        metrics, g, f = kernel.evaluate(left, right, xyz)
        if canonical is None:
            require(mode == "k_parent", "Anchor order")
            canonical = g
        for op, values in metrics.items():
            change = {"J": g - canonical, "C": f - canonical}.get(op)
            results[mode + "_" + op] = pack(values, change) if change is not None else values
        results[mode + "_difference"] = pack(metrics["C"] - metrics["J"], f - g)
    return j, results


def run(root, contacts, prior, earlier, baseline, workers):
    require(1 <= workers <= 6, "Worker limit")
    sites = isolate.locked(root, SOURCES)
    doc, parents = isolate.graph.frozen(contacts, prior)
    require(
        all(r["base"] == parents[k]["parent"] for k, r in sites.items()), "Source table mismatch"
    )
    STATE.update(doc=doc, sites=sites)
    archived = pairs.locked(earlier, PIN, LOCK)
    data = {}
    checks = {}
    for phase, count in history.COUNTS.items():
        historical, ids, _ = predict.sealed(baseline, replay.PRIOR, phase)
        jobs = []
        for j, (i, r) in enumerate(panel.selected(doc, phase, count)):
            require(
                i == ids["indices"][j]
                and r["key"] == ids["keys"][j]
                and list(ids["names"][j]) == [r["left"], r["right"]],
                "Order changed",
            )
            jobs.append((j, r))
        blocks = {}
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork")) as pool:
            for index, (j, rows) in enumerate(pool.map(one, jobs)):
                require(
                    j == index and len(rows) == 2 + 5 * len(isolate.MODES), "Missing prediction"
                )
                for key, v in rows.items():
                    blocks.setdefault(key, []).append(v)
                if (j + 1) % 32 == 0:
                    print(phase, j + 1, flush=True)
        y = {k: np.vstack(v) for k, v in blocks.items()}
        error = 0.0
        for name in pairs.MODES:
            diff = float(abs(y[f"k_{name}_J"] - archived[f"{phase}_{name}"]).max())
            require(diff < 1.0e-9, ("Static replay", name, diff))
            error = max(error, diff)
        original = y["r_parent_J"][:, :4] + (radial.COULOMB / ELECTRIC - 1) * y["r_spherical"]
        basegap = float(abs(original - historical["j1"]).max())
        print(phase, "native replay", error, "R1", basegap, flush=True)
        require(basegap < 1.0e-7, "Incorrect R1 selection")
        checks[phase] = dict(parent=error, r1=basegap)
        data.update({phase + "_" + name: r for name, r in y.items()})
    path = root / "records/forecasts.npz"
    require(not path.exists(), "Previous outputs")
    np.savez(path, **data)
    print(
        c.save(
            path.with_suffix(".json"),
            dict(signature=signature(), arrays=c.digest(path), checks=checks),
        )
    )


def load(root, pin):
    path = root / "records/forecasts.npz"
    d = c.read(path.with_suffix(".json"), pin)
    require(d["signature"] == signature() and c.digest(path) == d["arrays"], "Incorrect archive")
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "contacts", "prior", "earlier", "baseline"):
        p.add_argument(k, type=Path)
    p.add_argument("--workers", type=int, default=4)
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
