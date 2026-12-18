"""Record exploratory flow predictions on the existing external cohort, without references."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from compact_flow import review
from compression import measure
from deformation import frozen
from deformation_check import supplement
from field_response.common import require
from nonbonded.identity import digest


@torch.inference_mode()
def run(a):
    refs = supplement.load(a.panel)
    graphs = [frozen.parse(r) for r in refs.cases]
    tables = {"prior": refs.static["prior"]}
    for key, m in review.load(a.root, a.student).items():
        y = measure.forward(m, graphs, 1024)
        measure.check(y, graphs)
        require(abs(y[:, 2:7] - refs.static["direct"][:, 2:7]).max() < 1.0e-10, "Noncharge change")
        tables["flow_" + key] = y
    print(
        supplement.write(
            refs,
            graphs,
            tables,
            lambda i, s: {},
            a.root / "records",
            dict(program=digest(__file__), review=digest(review.__file__), model=review.RECORD),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "student", "panel"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
