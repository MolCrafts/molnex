"""Fit one coefficient per existing gas model to the fixed-density development ensemble."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from field_response.common import digest, read, require, save
from liquid_check import audit
from liquid_check import system as w
from liquid_response import radial
from rank_water import series


def inputs(root, mode):
    require(mode in ("S", "P"), "Unrecognized branch")
    base = root / "inputs"
    index = read(base / "index.json", series.BASE)["records"][mode]
    folder = base / mode
    info = read(folder / "inference.json", index["inference"])
    deck = read(folder / "deck.json", info["deck"])
    for file, h in deck["files"].items():
        require(digest(folder / file) == h, "Input changed " + file)
    require(digest(folder / "rigid.in") == index["program"], "Run file changed")
    return folder


def frames(path, mode, seed):
    key = series.key(mode, 36) + f"-np8-{seed}"
    return dict(audit.trajectory(path / key / "frames.dump", w.BOX, 65536, False))


def wrapped(x):
    return w.wrap_water(x)


def fit(root, source, dest):
    require(
        digest(root / "records/results.json")
        == "893e7facf9da6bcc11b35cda4a59d0a28d949866f530e5098141aa9a1d922e51",
        "Unrecognized parent study",
    )
    report = dict(
        program=digest(__file__),
        basis=digest(radial.__file__),
        inner=radial.TAIL.inner,
        outer=radial.TAIL.outer,
        target_atm=1.0,
        models={},
    )
    for mode, expected in [("S", -612.96), ("P", -2462.14)]:
        folder = inputs(root, mode)
        rows = []
        for seed in w.SEEDS:
            key = series.key(mode, 36) + f"-np8-{seed}"
            with np.load(root / "records" / (key + ".npz"), allow_pickle=False) as d:
                thermo = d["thermo"]
            require(thermo.shape == (512, 17), "Incomplete thermodynamic sample")
            data = frames(source, mode, seed)
            samples = []
            for step in range(36864, 65537, 4096):
                x = wrapped(data[step][:, :, 4:7])
                e, p, f = radial.TAIL.response(x, w.BOX)
                require(np.max(abs(f.sum((0, 1)))) < 1e-9, "Momentum defect")
                samples.append([step, float(e / w.N), float(p)])
            rows.append(
                dict(
                    seed=seed,
                    pressure=float(thermo[:, 14].mean()),
                    energy=float(thermo[:, 3].mean() / w.N),
                    samples=samples,
                )
            )
        p0 = np.mean([r["pressure"] for r in rows])
        require(abs(p0 - expected) < 0.01, "Historical mean did not reproduce")
        _, unit_e, unit_p = np.mean([r["samples"] for r in rows], axis=(0, 1))
        coeff = float((report["target_atm"] - p0) / unit_p)
        require(0 < coeff < 0.15, "Coefficient bound active, do not release")
        table = radial.TAIL.table(folder, coeff)
        output = dest.parent / f"{mode}-trial.table"
        with output.open("x") as f:
            f.write(table)
        result = dict(
            uncorrected=float(p0),
            strength=coeff,
            unit_pressure=float(unit_p),
            delta_u_per_molecule=float(unit_e * coeff),
            snapshots=rows,
            parent=digest(folder / "system.table"),
            table=digest(output),
        )
        report["models"][mode] = result
        print(
            mode, {k: v for k, v in result.items() if k not in ("snapshots", "parent", "table")}
        )
    print(save(dest, report))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "source", "dest"):
        p.add_argument(k, type=Path)
    fit(**vars(p.parse_args()))
