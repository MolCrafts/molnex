"""Run a blind synthetic fit on known moments without reading any new QM labels."""

from __future__ import annotations

import numpy as np
import torch

from axis_balance import umbrella as u
from axis_balance import umbrella_fit as train
from field_response.common import digest, require, save


def check(a):
    torch.set_num_threads(1)
    g, base = train.controls(a)
    name = "PF3"
    rows = [r for r in train.qm.rows(a.root, False) if r["band"] == name]
    rng = np.random.default_rng(153)
    # Keep this example well away from the soft bounds.
    w = rng.normal(0, 0.001, u.WIDTH)
    actual = {name: dict(radius=train.panel.SPECIES[name][-1], coefficients=w.tolist())}
    test = [(row, train.predict(row, g, base, actual)["umbrella"]) for row in rows]
    params, summary = train.select(test, g, base)
    stats = summary["development"]
    ratios = np.divide(stats["umbrella"]["mean"], stats["specific"]["mean"])
    require(
        ratios.max() < 0.10 and np.isfinite(u.coefficients(params)).all(), "Synthetic fit failed"
    )
    original = [(row, train.predict(row, g, base, {})["specific"]) for row in rows]
    clean, info = train.select(original, g, base)
    require(
        not any(clean["coefficients"]) and max(info["development"]["umbrella"]["mean"]) < 1e-12,
        "Unnecessary shift",
    )
    print(
        save(
            a.root / "records/verification.json",
            dict(
                program=digest(__file__),
                trainer=digest(train.__file__),
                baseline=train.PREVIOUS,
                geometry=train.qm.PANEL,
                ratios=ratios.tolist(),
                zero=True,
                examples=len(test),
            ),
        )
    )


if __name__ == "__main__":
    check(train.arguments(__doc__).parse_args())
