"""Seal the small-model response forecasts before opening any additional references."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from compact_response import encoder, fit, readout
from compression.measure import check
from deformation import frozen, response
from deformation_check import supplement
from field_response.common import require
from nonbonded.identity import digest
from reference import ELEMENTS


@torch.inference_mode()
def run(a):
    d = supplement.load(a.panel)
    graphs = [frozen.parse(r) for r in d.cases]
    small = encoder.prior(a.student)
    weights = readout.restore(a.root)
    joint = np.concatenate([v for v, h in encoder.joint(small, graphs)])
    check(joint, graphs)
    gap = float(abs(joint - d.static["prior"]).max())
    require(gap < 1.0e-9, "Prior changed")
    base = dict(prior=joint)
    desc = {}
    codes = {}
    for k in encoder.VARIANTS:
        m = encoder.Physical(encoder.prior(a.student), k, ELEMENTS, 2, motion=True)
        outputs = list(encoder.predict(m, graphs))
        for label in fit.ARMS:
            name = k + "_" + label
            base[name] = joint
            updates = []
            for g, t in zip(graphs, outputs, strict=True):
                updates.append(readout.table(g, t, 2, weights[k], label))
            gap = max(
                gap, float(abs(np.concatenate([v[:, :6] for v in outputs]) - joint[:, 1:7]).max())
            )
            codes[name] = updates
            nn = sum(p.numel() for p in m.parameters())
            readout_count = sum(
                v.size for col, v in weights[k].items() if col not in fit.ARMS or col == label
            )
            desc[name] = dict(
                neural=nn,
                buffers=sum(t.numel() for t in m.buffers()),
                all_readout_slots=readout_count,
                physical_export=nn + readout_count,
                both_branches_esp=sum(p.numel() for p in small.parameters()) + readout_count,
            )
    require(gap < 1.0e-9, "Prior slice drift")

    def extra(i, sl):
        case = d.cases[i]
        x = np.asarray((case["x"], case["alternate"]))
        return {name: response.corrections(t[i], x) for name, t in codes.items()}

    print(desc)
    print(
        supplement.write(
            d,
            graphs,
            base,
            extra,
            a.root / "records",
            dict(
                code=digest(__file__),
                fit=readout.FITTED,
                table=digest(readout.__file__),
                profile=desc,
                prior_gap=gap,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "student", "panel"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
