"""Coulomb-only transfer to three distances. No training or energy targets in this step."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from field_response import common as c
from field_response.common import require
from medium_contacts import panel
from molecular_anchor import fit, graph
from native_quadrupole import evaluate as earlier
from native_rank import reference
from recorded_sources import sources_for
from rigid_force import radial
from split_readout import predict

COUNTS = {"dev": 320, "confirm": 384}
MODES = (*fit.MODES, "null")


def signature(pin, code=c.digest):
    return dict(
        program=code(__file__),
        model=pin,
        implementation=fit.signature(code),
        prior=earlier.PRIOR,
        isolated=graph.PARENT,
        reader=code(earlier.__file__),
        reference=code(reference.__file__),
        units=code(radial.__file__),
    )


def collect(source, record, x, saved):
    items = {name: earlier.run_pair(source, record, x, name) for name in ("parent", "reduced")}
    p, f = items["parent"]
    left, right = (source[record[k]]["parent"] for k in ("left", "right"))
    cp = np.column_stack(radial.charge(left, right, *radial.displacement(x, len(left["z"]))))
    restored = p + (1.0 - reference.ELECTRIC / radial.COULOMB) * cp
    np.testing.assert_allclose(restored, saved, atol=1.0e-7, rtol=0)
    alt = {
        tag: dict(
            parent=source[tag]["parent"],
            reduced=source[tag]["direct"],
            adjusted=source[tag]["projected"],
        )
        for tag in (record["left"], record["right"])
    }
    items["direct"] = earlier.run_pair(alt, record, x, "reduced")
    items["projected"] = earlier.run_pair(alt, record, x, "adjusted")
    items["null"] = (
        items["direct"][0] - items["projected"][0],
        items["direct"][1] - items["projected"][1],
    )
    rows = {}
    for key, (values, atom) in items.items():
        d = atom if key == "null" else atom - f
        rms = np.sqrt(np.mean(d * d, axis=(1, 2)))
        peak = abs(d).max((1, 2))
        norm = np.linalg.norm(d, axis=-1).max(1)
        rows[key] = np.column_stack((values, rms, peak, norm))
    return rows, float(abs(restored - saved).max())


def run(root, contacts, prior, history, pin):
    model, _, _ = fit.lock(root, pin)
    doc, templates = graph.frozen(contacts, prior)
    source = {
        k: dict(parent=r["parent"], reduced=r["reduced"], **model["tables"][k]["coefficients"])
        for k, r in templates.items()
    }
    values = {}
    err = 0.0
    for phase, count in COUNTS.items():
        predictions, ids, _ = predict.sealed(history, earlier.PRIOR, phase)
        work = {name: [] for name in MODES}
        for j, (i, r) in enumerate(panel.selected(doc, phase, count)):
            require(
                r["key"] == ids["keys"][j]
                and i == ids["indices"][j]
                and list(ids["names"][j]) == [r["left"], r["right"]],
                "Unaligned split",
            )
            x = panel.cartesian(doc, r, True)
            rows, gap = collect(source, r, x, predictions["j72"][3 * j : 3 * j + 3])
            err = max(err, gap)
            for name in MODES:
                work[name].append(rows[name])
            if (j + 1) % 32 == 0:
                print(phase, j + 1, err, flush=True)
        for key, series in work.items():
            values[phase + "_" + key] = np.concatenate(series)
    path = root / "records/pairs.npz"
    require(not path.exists(), "Prior comparison")
    np.savez(path, **values)
    print(
        c.save(
            path.with_suffix(".json"),
            dict(signature=signature(pin), arrays=c.digest(path), baseline=err, counts=COUNTS),
        )
    )


def locked(root, pin, stamp):
    path = root / "records/pairs.npz"
    d = c.read(path.with_suffix(".json"), stamp)
    require(
        d["signature"] == signature(pin, sources_for(path.with_suffix(".json")))
        and d["arrays"] == c.digest(path)
        and d["counts"] == COUNTS,
        "Incorrect pair predictions",
    )
    with np.load(path, allow_pickle=False) as z:
        return dict(z)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "contacts", "prior", "history"):
        parser.add_argument(key, type=Path)
    parser.add_argument("pin")
    torch.set_num_threads(1)
    run(**vars(parser.parse_args()))
