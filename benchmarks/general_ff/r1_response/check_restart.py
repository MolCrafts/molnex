"""Replay the interrupted A100 calibration continuously on CPU from its public seed."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from response_core import R1_ARM, initialize, optimizer_for
from response_fit import PROBE_EPOCHS, STEPS, key, update_epoch, validate, write
from tensor_source import digest, load

from r1_gate import dataset, require


def run(root, features):
    torch.set_num_threads(2)
    folder = root / "calibration" / R1_ARM
    cfg = load(folder / "config.json")
    target = folder / "smoke/last.pt"
    state = torch.load(target, weights_only=True, map_location="cpu")
    require(
        state["smoke"]
        and state["key"] == key(cfg)
        and state["epoch"] == 2 * PROBE_EPOCHS
        and state["history"] == load(folder / "smoke/metrics.json"),
        "Wrong calibration endpoint",
    )
    d, _ = dataset(root, "cpu", features)
    model = initialize(R1_ARM, d.device)
    opt, sch = optimizer_for(model, STEPS)
    rows = [dict(val=validate(model, d))]
    for ep in range(2 * PROBE_EPOCHS):
        rows.append(update_epoch(model, opt, sch, d, ep))
        print(ep + 1, rows[-1]["val"]["loss"], flush=True)
    err = []
    for i, (v, t) in enumerate(zip(rows, state["history"], strict=True)):
        if i:
            require(
                v["order"] == t["order"] and v["step"] == t["step"] and v["lr"] == t["lr"],
                "Updates differ",
            )
        err.extend([abs(v["val"][k] - t["val"][k]) for k in ("loss", "iso_mae", "fro_per_atom")])
    gap = max(float(abs(v - state["weights"][k]).max()) for k, v in model.state_dict().items())
    res = dict(
        config=key(cfg),
        checkpoint=digest(target),
        source=digest(Path(__file__)),
        epochs=len(rows) - 1,
        step=state["step"],
        error=max(err),
        weights=gap,
        validation=[r["val"]["loss"] for r in rows],
    )
    require(np.isfinite(err).all() and max(max(err), gap) < 1e-7, "Recovery mismatch " + str(res))
    print(res)
    path = root / "evidence/restart.json"
    require(not path.exists(), "Refuse overwrite")
    write(res, path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("features")
    run(**vars(p.parse_args()))
