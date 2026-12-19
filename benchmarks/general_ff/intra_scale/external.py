"""Read the same independent official models as 80 once for each held-out conformer batch."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from intra_scale import plan
from torsion_scan import common as c
from torsion_scan import external


def run(root, ref, source, selection):
    fit = c.read(root / "records/fit.json", selection)
    c.require(fit["spec"] == plan.SPEC, "Wrong selection")
    scans = plan.test_data(root, fit["design"])
    meta = external.models(ref, source)
    results = {}
    for template in plan.NAMES:
        keys = [k for k in plan.TEST if k.split("-")[0] == template]
        row = scans[keys[0]]["molecule"]
        c.require(all(scans[k]["molecule"] == row for k in keys), "Unexpected conformational map")
        x = np.concatenate([np.array(scans[k]["xyz"]) for k in keys])
        for name in external.LAYERS:
            g = external.graph(template, row, x)
            fields = external.predict(g, name, x)
            start = 0
            for k in keys:
                count = len(scans[k]["xyz"])
                segment = slice(start, start + count)
                data = {}
                for method, (e, f) in fields.items():
                    u, forces = e[segment], f[segment]
                    torque = plan.project(scans[k], x[segment], forces)
                    fd = None if k == "ethanol-map" else c.diff(u, torque[:, 0])
                    net = np.linalg.norm(forces.sum(axis=1), axis=1).max()
                    print(k, name, method, fd, net, flush=True)
                    c.require(
                        (fd is None or fd < 0.01) and net < 0.002, "Official torque or translation"
                    )
                    data[method] = dict(
                        energy=u.tolist(),
                        force=forces.tolist(),
                        torque=torque.tolist(),
                        projection=fd,
                        net=float(net),
                    )
                results.setdefault(k, {})[name] = data
                start += count
            c.require(start == len(x), "Incomplete batch")
    print(
        c.save(
            root / "records/external.json",
            dict(
                design=fit["design"],
                spec=plan.SPEC,
                selection=selection,
                prior=external.PREVIOUS,
                source=c.digest(__file__),
                engine=c.digest(external.__file__),
                versions=meta,
                layers=external.LAYERS,
                results=results,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "ref", "source"):
        p.add_argument(name, type=Path)
    p.add_argument("selection")
    run(**vars(p.parse_args()))
