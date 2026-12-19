"""Per-frame checks on intermolecular contacts in the 1,000-molecule box.

Distances characterize only the recorded frames. They are not equilibrium
structure or a bound on extrema between snapshots.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import molpy as mp
import numpy as np

from native_tables import frames as codec
from periodic_verify import BOX, N, digest, edges, input_data, read


def frames(trajectory, rows):
    steps = range(0, 8001, 1000)
    with mp.io.lammps.LammpsDumpReader(trajectory) as reader:
        if len(reader) != len(steps):
            raise ValueError("Unexpected trajectory length")
        for t, frame in zip(steps, reader, strict=True):
            snap = codec.dump_rows(
                frame, codec.IDENTITY + codec.UNWRAPPED, N, step=t, box=mp.Box.cube(BOX)
            )
            np.testing.assert_array_equal(rows[:, :4], snap[:, :4])
            yield t, snap[:, 4:7].copy()


def nearest(x, mol, donor, accept):
    a = np.flatnonzero(accept)
    b = np.flatnonzero(donor)
    if len(b) == 0 or len(a) < 3:
        raise ValueError("Missing contact group")
    # Exclude every site of the donor molecule before reducing the distance.
    # Batching bounds memory without assuming a maximum acceptor count.
    cell = mp.Box.cube(BOX)
    dst = np.empty(len(b))
    for start in range(0, len(b), 128):
        ids = b[start : start + 128]
        r = cell.pairwise_distances(x[ids], x[a])
        r[mol[ids, None] == mol[a]] = np.inf
        dst[start : start + len(ids)] = r.min(axis=1)
    if not np.isfinite(dst).all():
        raise ValueError("Did not find another molecule")
    return dict(
        count=len(dst),
        min=float(dst.min()),
        p01=float(np.quantile(dst, 0.01)),
        median=float(np.median(dst)),
        lt12=int((dst < 1.2).sum()),
        lt14=int((dst < 1.4).sum()),
        lt16=int((dst < 1.6).sum()),
        lt18=int((dst < 1.8).sum()),
    )


def contacts(x, mol, labels):
    i, j, _, r = edges(x, 4.0)
    inter = mol[i] != mol[j]
    i, j, r = i[inter], j[inter], r[inter]
    k = r.argmin()
    report = dict(
        min_A=float(r[k]),
        closest=[int(i[k] + 1), int(j[k] + 1)],
        types=[str(labels[i[k]]), str(labels[j[k]])],
        lt10=int((r < 1.0).sum()),
        lt12=int((r < 1.2).sum()),
        lt14=int((r < 1.4).sum()),
    )
    oxygen = np.isin(labels, ["oh", "o", "os"])
    heavy = ~np.char.startswith(labels, "h")
    report["heavy_min_A"] = float(r[heavy[i] & heavy[j]].min())
    for key, don, acc in [
        ("alcohol_H_O", labels == "ho", oxygen),
        ("ammonium_H_O", labels == "hn", oxygen),
        ("alcohol_O_O", labels == "oh", oxygen),
        ("ammonium_N_O", labels == "n+", oxygen),
        ("ammonium_H_acetate_O", labels == "hn", labels == "o"),
        ("ammonium_N_acetate_O", labels == "n+", labels == "o"),
    ]:
        report[key] = nearest(x, mol, don, acc)
    return report


def analyze(decks, analysis):
    cloud, _ = input_data(decks / "cloud")
    types = read(decks / "cloud" / "sites.json")["types"]
    mol = cloud[:, 1].astype(int)
    labels = np.array([types[str(int(k))]["label"] for k in cloud[:, 2]])
    result = {"initial": contacts(cloud[:, 4:7], mol, labels)}
    for arm in ["point", "cloud"]:
        p = analysis / arm
        atoms, _ = input_data(decks / arm)
        np.testing.assert_array_equal(atoms[:, [0, 1, 3]], cloud[:, [0, 1, 3]])
        checks = read(p / "checks.json")
        if (
            digest(p / "trajectory.dump") != checks["trajectory"]
            or digest(decks / arm / "manifest.json") != checks["files"]
        ):
            raise ValueError("Wrong trajectory source")
        data = checks["dynamics"]
        snapshots = [
            dict(timestep=t, **contacts(x, mol, labels))
            for t, x in frames(p / "trajectory.dump", atoms)
        ]
        nve = np.array(data["nve"])
        perstep = data["loop_seconds"][-1] / data["steps_each"]
        result[arm] = dict(
            snapshots=snapshots,
            step_fs=data["step_fs"],
            nve_samples=len(nve),
            nve_temperature_mean_K=float(nve[:, 1].mean()),
            nve_pressure_mean_atm=float(nve[:, 5].mean()),
            max_drift=float(data["max_abs_drift_kcal_per_atom"]),
            charge_change=data["max_charge_change"],
            nve_ms_per_step=1e3 * perstep,
            nve_ns_per_day=86400 * data["step_fs"] * 1e-6 / perstep,
            min_A=min(d["min_A"] for d in snapshots),
            heavy_min_A=min(d["heavy_min_A"] for d in snapshots),
            lt10_max=max(d["lt10"] for d in snapshots),
            lt12_max=max(d["lt12"] for d in snapshots),
        )
    result["nve_time_ratio"] = (
        result["cloud"]["nve_ms_per_step"] / result["point"]["nve_ms_per_step"]
    )
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for key in ("decks", "analysis", "out"):
        ap.add_argument(key, type=Path)
    args = ap.parse_args()
    result = analyze(args.decks, args.analysis)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for key in ["point", "cloud"]:
        print(key, {k: v for k, v in result[key].items() if k != "snapshots"})
        for v in result[key]["snapshots"]:
            print(
                v["timestep"],
                v["types"],
                *[
                    round(c, 5)
                    for c in (
                        v["min_A"],
                        v["heavy_min_A"],
                        v["alcohol_H_O"]["min"],
                        v["ammonium_H_O"]["min"],
                        v["ammonium_N_acetate_O"]["median"],
                    )
                ],
                v["lt12"],
            )
