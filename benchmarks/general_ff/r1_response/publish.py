"""Seal only the fixed last-step polarizability weights after an independent CPU replay."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from response_core import EPOCHS, R1_ARM, initialize
from response_fit import PER_EPOCH, STEPS, key, record_plan, validate
from response_gate import require_go
from tensor_source import digest, load

from r1_gate import dataset, readiness
from r1_response import readout as head
from r1_response import review
from r1_response.readout import require


def publish(root, approval, job, receipt, restart):
    torch.set_num_threads(2)
    admin = load(root / "evidence/approval.json", approval)
    status = review.completed(root, "fit1", job)
    evidence = root / "calibration" / R1_ARM
    cfg = load(evidence / "config.json")
    require_go(cfg, evidence)
    proof = readiness(root, admin["readiness"], admin["features"])
    checked = load(root / "evidence/restart.json", restart)
    directory = root / "runs" / R1_ARM
    report = load(directory / "complete.json", receipt)
    token = key(cfg)
    require(
        admin["decision"] == "GO"
        and proof["code"] == cfg["code"]
        and report["key"] == admin["key"] == checked["config"] == token
        and cfg["parent"] == head.R1
        and report["arm"] == R1_ARM
        and report["epoch"] == EPOCHS
        and report["step"] == STEPS
        and 0 < report["movement"]
        and report["train_exposures"] == 4235 * EPOCHS
        and report["last_train"] < report["first_train"]
        and checked["step"] == 176
        and max(checked["error"], checked["weights"]) < 1e-7,
        "Wrong fit",
    )
    d, audit = dataset(root, "cpu", admin["features"])
    require(audit == proof["audit"], "Changed cache")
    history = load(directory / "metrics.json", report["metrics"])
    require(
        len(history) == EPOCHS + 1
        and history[-1]["val"] == report["final"]
        and history[0]["val"] == report["initial"]
        and report["final"]["loss"] < report["initial"]["loss"],
        "Unfinished run",
    )
    for t, x in enumerate(history[1:]):
        require(
            x["step"] == (t + 1) * PER_EPOCH
            and x["epoch"] == t + 1
            and x["molecules"] == 4235
            and x["order"] == record_plan(d, t)[1]
            and x["val"]["count"] == 491
            and x["seconds"] > 0,
            "Invalid epoch",
        )
    for r, t in zip(history[:5], checked["validation"], strict=True):
        np.testing.assert_allclose(r["val"]["loss"], t, rtol=0, atol=1e-7)
    checkpoint = torch.load(directory / "last.pt", map_location="cpu", weights_only=True)
    require(digest(directory / "model.pt") == report["model"], "Changed last model")
    model = torch.load(directory / "model.pt", map_location="cpu", weights_only=True)
    require(
        model["epoch"] == EPOCHS
        and model["parent"] == head.R1
        and checkpoint["key"] == model["key"] == token
        and checkpoint["step"] == STEPS
        and not checkpoint["smoke"]
        and model["arm"] == checkpoint["arm"] == R1_ARM
        and checkpoint["history"] == history
        and checkpoint["scheduler"]["last_epoch"] == STEPS
        and all(int(it["step"]) == STEPS for it in checkpoint["optimizer"]["state"].values()),
        "Model and training checkpoint mismatch",
    )
    net = initialize(R1_ARM, "cpu")
    net.load_state_dict(model["weights"], strict=True)
    torch.testing.assert_close(model["weights"], checkpoint["weights"], atol=0.0, rtol=0.0)
    observed = validate(net, d)
    for k in observed:
        np.testing.assert_allclose(observed[k], report["final"][k], atol=1e-9, rtol=1e-10)
    w = {k: v.numpy().copy() for k, v in net.state_dict().items()}
    head.validate(w)
    output = root / "release"
    path = output / "response.npz"
    require(not path.exists() and not (output / "manifest.json").exists(), "Release present")
    np.savez(path, **w)
    stamp = digest(path)
    loaded = head.load(path, stamp)
    for name, v in w.items():
        np.testing.assert_array_equal(loaded[name], v)
    print(observed)
    meta = dict(
        schema="molnex.r1-site-response.v1",
        protocol=head.SPEC,
        parent=head.R1,
        parameters=head.N,
        bounds=[head.LOW, head.HIGH],
        thole=head.THOLE,
        sites=list(head.SITES),
        weights=stamp,
        code=head.digest(head.__file__),
        source=digest(Path(__file__)),
        step=STEPS,
        arm=R1_ARM,
        job=status["id"],
        completion=job,
        epoch=EPOCHS,
        config=token,
        training=receipt,
        calibration=approval,
        history=report["metrics"],
        checkpoint=report["model"],
        validation=observed,
        restart=restart,
    )
    h = review.exclusive(output / "manifest.json", meta)
    require(head.manifest(output / "manifest.json", h) == meta, "Unreadable manifest")
    print(h)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    for n in ("approval", "job", "receipt", "restart"):
        p.add_argument(n)
    publish(**vars(p.parse_args()))
