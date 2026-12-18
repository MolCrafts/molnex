"""Evaluate the two graph-only heads against parent and reduced at every recorded separation."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from field_response import common as c
from field_response.common import require
from medium_contacts import panel
from molecular_anchor import evaluate as old
from molecular_anchor import graph
from molecular_anchor import pairs as previous
from native_quadrupole import evaluate as physics
from recorded_sources import sources_for
from split_readout import predict
from surface_readout import fit, linear
from symmetry_filter import evaluate as bounded

MODES = ("parent", "reduced", *linear.MODES)


def signature(pin, code=c.digest):
    return dict(
        implementation=code(__file__),
        pin=pin,
        operator=fit.signature(code),
        prior=previous.signature(old.PIN, code),
        source=old.LOCK,
        packed=code(bounded.__file__),
    )


def run(a):
    model, _, _ = fit.locked(a.root, a.pin)
    doc, base = graph.frozen(a.contacts, a.prior)
    ref = previous.locked(a.anchors, old.PIN, old.LOCK)
    variants = {
        name: {
            tag: dict(parent=r["parent"], reduced=model["tables"][tag][name]["coeff"])
            for tag, r in base.items()
        }
        for name in linear.MODES
    }
    values = {}
    for phase, count in previous.COUNTS.items():
        _, ids, _ = predict.sealed(a.history, physics.PRIOR, phase)
        work = {k: [] for k in MODES}
        for j, (i, r) in enumerate(panel.selected(doc, phase, count)):
            require(
                r["key"] == ids["keys"][j]
                and i == ids["indices"][j]
                and list(ids["names"][j]) == [r["left"], r["right"]],
                "Unmatched rows",
            )
            x = panel.cartesian(doc, r, True)
            point, anchor = physics.run_pair(base, r, x, "parent")
            work["parent"].append(bounded.pack(point, anchor - anchor))
            for mode in ("reduced", *linear.MODES):
                source = base if mode == "reduced" else variants[mode]
                y, f = physics.run_pair(source, r, x, "reduced")
                work[mode].append(bounded.pack(y, f - anchor))
            if (j + 1) % 64 == 0:
                print(phase, j + 1, flush=True)
        for key, rows in work.items():
            name = phase + "_" + key
            values[name] = np.vstack(rows)
            if key not in linear.MODES:
                np.testing.assert_allclose(values[name], ref[name], atol=1e-10, rtol=0)
    path = a.root / "records/pairs.npz"
    require(not path.exists(), "Previous comparison")
    np.savez(path, **values)
    print(
        c.save(
            path.with_suffix(".json"), dict(signature=signature(a.pin), arrays=c.digest(path))
        )
    )


def locked(root, pin, stamp):
    path = root / "records/pairs.npz"
    d = c.read(path.with_suffix(".json"), stamp)
    require(
        d["signature"] == signature(pin, sources_for(path.with_suffix(".json")))
        and c.digest(path) == d["arrays"],
        "Wrong forecast",
    )
    with np.load(path, allow_pickle=False) as z:
        return dict(z)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "anchors", "contacts", "prior", "history"):
        parser.add_argument(key, type=Path)
    parser.add_argument("pin")
    torch.set_num_threads(1)
    run(parser.parse_args())
