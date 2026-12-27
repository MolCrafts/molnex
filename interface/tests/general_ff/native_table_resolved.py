"""Preselected 8193-point follow-up using a separate neutral mixed cell and all steps."""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

import numpy as np
import torch

from native_switches import run_engine
from native_table_box import read_frames, reference
from native_table_grid import BASE, SIGNED, race
from native_tables.examples import WATER, XW, group, mixture, request
from native_tables.export import execute
from native_tables.oracle import derivatives
from native_tables.periodic import FILES
from nonbonded.identity import digest, read, save
from nonbonded.pair_check import peak

PLAN = "090d900bef236e893e61097b4f1291e422be3763f15f4ebdf263fa46ec5d6c66"
PICK = (8193, 0.55, 0)


def neutral():
    azimuth = np.deg2rad(np.arange(3) * 120.0)
    h = np.stack((0.94 * np.cos(azimuth), 0.94 * np.sin(azimuth), -0.378 * np.ones(3)), 1)
    ammonia = np.vstack(([0.0, 0.0, 0.0], h))
    methanol = mixture()["templates"][1]
    methanol["copies"] = (np.array(methanol["copies"]) - [5.9, 3.3, -3.0]).tolist()
    return dict(
        request(
            [
                group(
                    "ammonia",
                    "[N:1]([H:2])([H:3])[H:4]",
                    ammonia,
                    [[2.7, 6.2, 12.0], [28.8, 6.7, 11.6]],
                ),
                methanol,
                group(
                    "water", WATER, XW, [[-0.22, 6.24, 11.9], [5.1, 8.78, 11.1], [13.1, 9.4, 12.1]]
                ),
            ],
            save_every=1,
        ),
        compact=True,
    )


def independent(args):
    folder = args.study / "neutral"
    execute(args.weights, neutral(), folder)
    spec = read(folder / "deck.json")
    params = read(folder / "parameters.json", spec["parameters"])
    if (
        spec["native_grid"] != PICK[0]
        or "neighbor 0.55 bin" not in (folder / "system.in").read_text()
    ):
        raise ValueError("Wrong grid")
    with tempfile.TemporaryDirectory() as d:
        work = Path(d)
        log = run_engine(folder, work, FILES, args.lmp, args.lib)
        (folder / "engine.log").write_text(log)
        x, f, info, thermo = read_frames(work, log, spec, params)
    e, _, contacts = derivatives(params, x)
    short = peak(e - thermo[:, 4])
    ref = reference(x[::32], f[::32], info, thermo[::32], params, True)
    drift = peak(thermo[:, -1] - thermo[0, -1]) / spec["molecules"]
    rigidity = 0.0
    for mol in np.unique(info[:, 1]):
        xyz = x[:, info[:, 1] == mol]
        i, j = np.triu_indices(xyz.shape[1], 1)
        distance = np.linalg.norm(xyz[:, i] - xyz[:, j], axis=-1)
        rigidity = max(rigidity, peak(distance - distance[0]))
    np.savez_compressed(folder / "audit.npz", x=x, f=f, site=info, thermo=thermo)
    stats = dict(
        raw=digest(folder / "audit.npz"),
        deck=digest(folder / "deck.json"),
        plan=PLAN,
        frames=len(x),
        independent=ref,
        short_max=short,
        rigidity=rigidity,
        drift=drift,
        contacts=contacts,
    )
    print(stats, flush=True)
    if (
        len(x) != 513
        or ref["frames"] != 17
        or ref["energy"] > 5e-5
        or ref["force"] > 5e-5
        or drift > 1e-3
        or rigidity > 1e-8
        or short > 1e-5
    ):
        raise ValueError("Independent gate failed")
    print(save(folder / "report.json", stats))


def main(args):
    args.book = read(args.study / "boxes/report.json", SIGNED)
    if digest(args.study / "evidence/grid.md") != PLAN or digest(args.lmp) != args.book["engine"]:
        raise ValueError("Review plan")
    if args.stage == "dynamic":
        if list(os.sched_getaffinity(0)) != read(args.study / "timing/choice.json")["cpu"]:
            raise ValueError("Different core")
        raw, med = race(args, [BASE, PICK], dynamics=True, trials=4)
        stats = dict(
            acceptance=PLAN,
            config=PICK,
            timing=raw,
            median_ms=med,
            speedup=med[str(BASE)] / med[str(PICK)],
        )
        print(save(args.study / "timing/resolved.json", stats), med, stats["speedup"])
    else:
        independent(args)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("dynamic", "neutral"))
    for key in ("study", "weights", "lmp"):
        p.add_argument(key, type=Path)
    p.add_argument("--lib", required=True)
    torch.set_num_threads(1)
    main(p.parse_args())
