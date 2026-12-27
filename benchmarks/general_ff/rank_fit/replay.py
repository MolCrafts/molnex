"""Recompute all 752 development pairs from graphs, published R1 and original labels."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from fixed_fit.contract import digest, read, require, save
from generalization import development, freeze
from generalization.geometry import pull
from rank_fit import data, terms
from rigid_force import kernel, replay
from rigid_force.load import load
from rigid_force.training import Samples


def recover(base, des, production, previous, weights, readouts, h):
    """Use the original graph-level radial replay, then the scalar per-frame R1 axes."""
    require(
        h["protocol"] == data.PROTOCOL
        and h["experiment"] == data.SCHEMA
        and h["rank"] == 2
        and h["previous"] == data.PARENT
        and h["base"] == freeze.OUT,
        "Unexpected training input",
    )
    labels = load(previous, base, "dev", h["labels"]["dev"])
    a, records, encoder = replay.evaluate(base, des, production, readouts, labels)
    rows = [(label["organic"], g, x, l, r) for g, l, r, x, label in development.rows(base, des)]
    tables, sign = data.moments(weights, rows)
    start = 0
    for j, (organic, g, x, l, r) in enumerate(rows):
        if records[j] != g["pair"]:
            raise ValueError("Order mismatch")
        p = tables[l["smiles"]]
        q = tables[r["smiles"]]
        v, check = terms.fixed(p, q, x, force=organic, zero=False, scalar=True)
        sl = slice(start, start + len(x))
        start += len(x)
        change = v["polar"] - a["pol"][sl]
        a["cp"][sl] += v["delta"]
        a["pol"][sl] = v["polar"]
        if organic:
            force = v["polar_force"] - a["pol_force"][sl]
            a["cp_force"][sl] += v["delta_force"]
            a["pol_force"][sl] = v["polar_force"]
        for name in readouts:
            mutual = name.endswith("mutual")
            a[name][sl] += v["delta"] + mutual * change
            if organic:
                a["f_" + name][sl] += v["delta_force"] + mutual * force
        if (j + 1) % 128 == 0:
            print("graph replay", j + 1, start, check["residual"], flush=True)
    require(start == 22760 and len(rows) == 752, "Incomplete development")
    encoder.update(
        r1=sign, terms=digest(Path(terms.__file__)), baseline=digest(Path(replay.__file__))
    )
    return a, records, encoder


def step_zero(a, d):
    runner = Samples.__new__(Samples)
    runner.prepare(d, "cpu")
    plan, caps = runner.plan(kernel.CAPS[0])
    z = torch.zeros(kernel.SHAPE, dtype=torch.float64)
    output = runner.valid_output(runner.batchset(plan, caps, "dev"), kernel.predict, z)
    initial = runner.validation(output, z)
    scores = {m: replay.stats(a, m) for m in kernel.MODES}
    for i, arm in enumerate(kernel.ARMS):
        m = kernel.MODES[i % 2]
        np.testing.assert_allclose(a[m] - a["y"], output[:, i, 0], atol=1.0e-9, rtol=1.0e-13)
        np.testing.assert_allclose(
            a["f_" + m] - a["force"], output[:, i, 2:], atol=1.0e-9, rtol=1.0e-13
        )
        for key, x in scores[m].items():
            np.testing.assert_allclose(x, initial[arm][key], atol=1.0e-9, rtol=1.0e-13)
    return scores


def run(root, base, des, production, previous, weights, stamp, *, initial=False):
    torch.set_num_threads(1)
    data.verify(root)
    h, d = pull(root / "cache", "fitting", stamp)
    src = digest(Path(__file__))
    before = root / "evidence/initial.json"
    if initial:
        readouts = {k: freeze.require(base, k)[0] for k in kernel.MODES}
    else:
        selected, sources = replay.choose(root, base)
        init = read(before)
        require(
            sources["data"] == init["inputs"] == stamp
            and init["arrays"] == digest(before.with_suffix(".npz"))
            and init["base"] == freeze.OUT
            and init["source"] == src,
            "Changed step zero",
        )
        readouts = {k: v["weights"] for k, v in selected.items()}
    a, records, encoder = recover(base, des, production, previous, weights, readouts, h)
    replay.check(a, h, d, records)
    if initial:
        scores = step_zero(a, d)
        path = before.with_suffix(".npz")
        np.savez(path, **a)
        print(
            scores,
            save(
                before,
                dict(
                    initial=scores,
                    base=freeze.OUT,
                    inputs=stamp,
                    source=src,
                    encoder=encoder,
                    arrays=digest(path),
                    records=records,
                ),
            ),
        )
        return
    require(init["encoder"] == encoder, "R1 graph evaluator changed")
    expected = read(root / "evidence/calibration.json")["initial"]
    report = {}
    for k, rec in selected.items():
        m = k.split("_")[-1]
        actual = replay.stats(a, k)
        for key, x in actual.items():
            np.testing.assert_allclose(x, rec["metrics"][key], atol=1.0e-9, rtol=1.0e-13)
            np.testing.assert_allclose(
                init["initial"][m][key], expected[k][key], atol=1.0e-9, rtol=1.0e-13
            )
        report[k] = dict(**actual, step=rec["step"])
        print(k, report[k], flush=True)
    choice = replay.winners(selected)
    require(replay.winners(report) == choice, "Changed selection")
    dst = root / "results/development.npz"
    np.savez(dst, **a)
    print(
        choice,
        save(
            dst.with_name("replay.json"),
            dict(
                sources=sources,
                protocol=data.PROTOCOL,
                base=freeze.OUT,
                program=src,
                initial=digest(before),
                choice=choice,
                scores=report,
                arrays=digest(dst),
                records=records,
                encoder=encoder,
                native=digest(root / "evidence/native.json"),
            ),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "base", "des", "production", "previous", "weights"):
        p.add_argument(k, type=Path)
    p.add_argument("stamp")
    p.add_argument("--initial", action="store_true")
    run(**vars(p.parse_args()))
