"""Zero-step MolPy/stock-LAMMPS audit of the NH2 scalar in projected rigid frames."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

import native_angle_release as runner
import native_short_range as reader
from field_response import common as c
from native_rank import reference as ref
from native_rank.validation import bodies, peak
from pyramidal import rigid

BINARY = "000dc56629cf1656141bb13d4a901a5ea02b6dc208c228117ebf80fc8a100910"


def geometric(params, xyz):
    x, _, _, q, i, j, _, alpha, k = ref.inputs(params, xyz)
    c.require(alpha is None and len(x) == 1, "Single permanent reference only")
    fields = []
    offset = 0
    for row in params["source"]:
        n = len(row["z"])
        fields.append(rigid.lab(row, x[0, offset : offset + n]))
        offset += n
    mu, theta = (torch.cat(s).unsqueeze(0) for s in zip(*fields, strict=True))
    energy = k * ref.permanent(x, q, mu, theta / 3, i, j)
    force = -torch.autograd.grad(energy.sum(), x)[0]
    return energy.detach().numpy(), force.detach().numpy()


def case(binary, src, dest, stamp):
    d = c.read(src / "deck.json", stamp)
    settings = d["settings"]
    rank = settings["permanent_rank"]
    enabled = "gamma" in d["source"][0]
    c.require(
        not d["production"]
        and d["network_calls_per_step"] == 0
        and settings == rigid.branch(rank, enabled)
        and set(d["files"])
        == ({"system.in", "system.data"} | ({"system.prm", "system.key"} if rank else set())),
        "Unrecognized input",
    )
    text, proof = runner.engine_case(binary, src, dest, d["files"], 1)
    x, f, t = reader.frames(dest / "frames.dump", text, len(d["initial"]), 0, rank > 0)
    np.testing.assert_allclose(x[0], d["initial"], atol=1.0e-12, rtol=0.0)
    projected, g, _ = ref.evaluate(d, x)
    energy, physical = geometric(d, x)
    net, torque = bodies(d, x, f - physical)
    diff = dict(
        energy=peak(t[:, 1] - energy),
        projected=peak(projected.sum(1) - energy),
        frame_force=peak(f - g),
        group_force=peak(net),
        group_torque=peak(torque),
        total_force=peak(f.sum(1)),
        total_torque=peak(np.cross(x, f).sum(1)),
    )
    c.require(max(diff.values()) < 1.0e-5, (src.name, diff))
    force, torque = bodies(d, x, f)
    return dict(
        errors=diff,
        proof=proof,
        rank=rank,
        enabled=enabled,
        energy=float(t[0, 1]),
        force=force[0, 0].tolist(),
        torque=torque[0, 0].tolist(),
        internal=peak(f - physical),
    )


def run(a):
    torch.set_num_threads(1)
    book = c.read(a.source / "record.json", a.sha)
    c.require(c.digest(a.binary) == BINARY, "Unverified LAMMPS")
    results = {}
    for key, stamp in book.items():
        results[key] = case(a.binary, a.source / key, a.dest / key, stamp)
        print(key, results[key]["errors"])
    worst = {
        name: max(value["errors"][name] for value in results.values())
        for name in next(iter(results.values()))["errors"]
    }
    print(worst)
    print(
        c.save(
            a.dest / "record.json",
            dict(
                program=c.digest(__file__),
                binary=BINARY,
                source=a.sha,
                rigid=c.digest(rigid.__file__),
                steps=0,
                results=results,
                worst=worst,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "binary", "dest"):
        p.add_argument(name, type=Path)
    p.add_argument("sha")
    run(p.parse_args())
