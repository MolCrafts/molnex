"""Rebuild the topology reference and replay the two locked choices using only static tables."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from deformation import basis, records, response, shape, trial
from field_response.common import require
from nonbonded.identity import digest, read, save
from reference import DEBYE


def write_reference(cases, dest):
    w = shape.fit([r for r in cases if r.split == "fit"])
    p = dest / "shape.npz"
    np.savez(p, **w)
    stats = {k: shape.evaluate([r for r in cases if r.split == k], w) for k in ("fit", "dev")}
    proof = dict(
        source=digest(shape.__file__),
        inputs=digest(records.__file__),
        static=records.STATIC,
        data=records.FRAMES,
        arrays=digest(p),
        coverage=float(w["coverage"]),
        stats=stats,
    )
    return save(dest / "shape.json", proof)


def run(root):
    data = records.cases(root)
    outputs = root / "records"
    dest = outputs / "replay"
    dest.mkdir(exist_ok=True)
    receipt = write_reference(data, dest)
    require(receipt == basis.SHAPE, "Reference replay changed")
    w = basis.geometry(root)
    old = read(outputs / "ablation.json", response.COEFFICIENTS)
    candidates = response.chosen(root)
    rows = [r for r in data if r.split == "dev"]
    sizes = np.array([len(r.x) for r in rows])
    labels = np.array([r.net for r in rows])
    metrics = {}
    for name in ("r1", "local", "all"):
        details = []
        changes = []
        forward_gap = 0.0
        width = 0.0
        for r in rows:
            g, x = r.g, r.x
            predicted = basis.base(g, x)
            if name != "r1":
                b = candidates[name]
                t = response.export(g, w, b)
                update = response.corrections(t, x)
                width = max(width, float(np.max(abs(t.sites))))
                changes.append(np.linalg.norm(update, axis=-1).ravel())
                extra = update.sum(1) * DEBYE
                forward_gap = max(
                    forward_gap, float(np.max(abs(extra - basis.design(g, x, w) @ b)))
                )
                predicted += extra
            err = r.target - predicted
            vals = [err]
            for mask in (g.z > 1, np.ones(len(g.z), dtype=bool)):
                rot = basis.align(x, mask)
                vals.extend([basis.differences(err, rot), basis.differences(predicted, rot)])
            details.append(vals)
        require(forward_gap < 1.0e-10, "Incorrect deployed moment")
        a, b, c, d, e = [np.concatenate(t) for t in zip(*details, strict=True)]
        v = trial.metrics(a, b, c, sizes)
        other = trial.metrics(a, d, e, sizes)
        desc = trial.describe(v, labels)
        check = old["original"] if name == "r1" else old["options"][old["selected"][name]]["stats"]
        for k, cols in desc.items():
            for col, value in cols.items():
                np.testing.assert_allclose(value, check[k][col], atol=1.0e-10, rtol=0)
        qa = None
        if changes:
            values = np.concatenate(changes)
            qa = dict(
                n=len(values),
                quantiles=np.quantile(values, [0.5, 0.95, 0.99, 0.999, 1]).tolist(),
                over_05=int((values > 0.5).sum()),
                max_site_constant=width,
            )
        metrics[name] = dict(
            primary=desc,
            all_atoms=trial.describe(other, labels),
            site_eA=qa,
            table_gap_D=forward_gap,
        )
        print(
            name,
            desc["all"]["response_D"],
            metrics[name]["all_atoms"]["all"]["response_D"],
            qa,
            flush=True,
        )
    parts = Counter(r.split for r in data)
    frames = {k: sum(len(r.x) for r in data if r.split == k) for k in parts}
    print(
        save(
            outputs / "development.json",
            dict(
                program=digest(__file__),
                response=digest(response.__file__),
                trial=response.COEFFICIENTS,
                reference=receipt,
                counts=parts,
                frames=frames,
                quantiles=[0.5, 0.95, 0.99, 0.999, 1],
                results=metrics,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--reference-only", action="store_true")
    a = p.parse_args()
    if a.reference_only:
        require(not (a.root / "records/shape.npz").exists(), "Cannot overwrite")
        print(write_reference(records.cases(a.root), a.root / "records"))
    else:
        run(a.root)
