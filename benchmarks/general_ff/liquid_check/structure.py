"""Statistics for matched rigid water at fixed density.

All trajectory calculations are offline. Pressure and forces come from the
native classical engine. Structure uses unique inter-oxygen distances only.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import molpy as mp
import numpy as np

from liquid_check import audit
from liquid_check import system as s
from nonbonded.identity import digest, read, save

CHECK = "c229cfc4f440fc8e1c068e547346b95f319e5fb42f4d1f02687b487188cec7fb"
REF = dict(
    hvap_kcal_mol=2441.7 * 18.01528 / 4184.0,
    pressure_atm=0.0031699 / 0.101325,
    peak_A=2.80,
    height=2.57,
)
EDGES = np.arange(601) / 50.0
MID = (EDGES[1:] + EDGES[:-1]) / 2.0
SHELL = (4 * np.pi / 3) * np.diff(EDGES**3)


def histogram(x, box=s.BOX):
    """Minimum-image radial counts and S(k) on the lowest three axes."""
    if x.ndim != 3 or x.shape[-1] != 3 or box <= 2 * EDGES[-1] or not np.isfinite(x).all():
        raise ValueError("Invalid molecular positions or box")
    n = len(x[0])
    i, j = np.triu_indices(n, 1)
    count = np.zeros((len(x), len(MID)), np.int64)
    near = np.zeros(len(x))
    cell = mp.Box.cube(box)
    pairs = np.column_stack((i, j))
    for t, y in enumerate(x):
        r = cell.bond_lengths(np.asarray(y, dtype=float), pairs)
        near[t] = r.min()
        bins = np.floor(50 * r).astype(np.int64)
        count[t] = np.bincount(bins, minlength=len(MID))[: len(MID)]
    wave = np.abs(np.exp(x * (2j * np.pi / box)).sum(axis=1)) ** 2 / n
    return count, wave, near


def rdf(count, box=s.BOX, n=s.N):
    return np.mean(count, axis=0) * box**3 / ((n * (n - 1) / 2) * SHELL)


def structure(count, wave, near):
    curve = rdf(count)
    i = 115 + np.argmax(curve[115:165])
    region = curve[500:600]
    return dict(
        peak_A=float(MID[i]),
        height=float(curve[i]),
        neighbors_3_3=float(2 * count[:, :165].sum(1).mean() / s.N),
        far_mean=float(region.mean()),
        far_rms=float(np.sqrt(np.mean((region - 1.0) ** 2))),
        Smin=float(wave.mean()),
        Smin_max_axis=float(np.max(wave.mean(axis=0))),
        Smin_max_sample=float(wave.max()),
        minimum_A=float(np.min(near)),
    )


def summary(t, count, wave, near, msd):
    avg = t.mean(axis=0)
    raw = t[:, 5] - t[:, 14]
    out = dict(
        samples=len(t),
        frames=len(count),
        temperature_K=float(avg[1]),
        temp_sd_K=float(t[:, 1].std()),
        pressure_atm=float(avg[14]),
        pressure_sd_atm=float(t[:, 14].std()),
        raw_atm=float(avg[5]),
        raw_minus_com_atm=float(raw.mean()),
        raw_com_rms_atm=float(np.sqrt((raw**2).mean())),
        potential_kcal_mol=float(avg[3] / s.N),
        hvap_kcal_mol=float(s.KB * s.T - avg[3] / s.N),
        oxygen_msd_4ps_A2=float(msd.mean()),
        **structure(count, wave, near),
    )
    out["minus_reference"] = {k: out[k] - v for k, v in REF.items()}
    return out


def ranges():
    yield "all", 0, 12
    yield "first", 0, 6
    yield "last", 6, 12
    for i in range(12):
        yield f"block_{i + 1:02d}", i, i + 1


def displacements(x):
    """Mean square displacements with the mean translation removed, lag 4.096 ps."""
    delta = x[16:] - x[:-16]
    delta -= delta.mean(axis=1, keepdims=True)
    return (delta**2).sum(axis=-1).mean(axis=-1)


def analyze(t, oxygen):
    nc = s.BLOCK // 256
    nt = s.BLOCK // 64
    x = oxygen[1 + s.BURN // 256 :]
    production = t[1 + s.BURN // 64 :]
    if len(x) != nc * 12 or len(production) != nt * 12:
        raise ValueError("Incomplete retained interval")
    count, wave, near = histogram(x)
    # Both endpoints inside a block. Use the same displacements in pooled results.
    msd = np.stack([displacements(q) for q in np.split(x, 12)])
    totals = {}
    for key, lo, hi in ranges():
        sl = slice(lo * nc, hi * nc)
        totals[key] = summary(
            production[lo * nt : hi * nt], count[sl], wave[sl], near[sl], msd[lo:hi]
        )
    return dict(thermo=t, counts=count, wave=wave, minimum=near, msd=msd), totals


def aggregate(rows):
    results = {}
    for key, lo, hi in ranges():
        cols = []
        for field in ("thermo", "counts", "wave", "minimum", "msd"):
            arrays = [
                r[field][1 + s.BURN // 64 :] if field == "thermo" else r[field] for r in rows
            ]
            n = len(arrays[0]) // 12
            cols.append(np.concatenate([x[lo * n : hi * n] for x in arrays]))
        results[key] = summary(*cols)
    return results


def check(root, stamp):
    record = read(root / "records/simulation.json", stamp)
    cert = read(root / "evidence/check.json", CHECK)
    trial = read(root / "records/trial.json", cert["results"])
    h = s.reference(root, record["decks"])
    if (
        not cert["passed"]
        or cert["code"] != digest(Path(audit.__file__))
        or record["check"] != CHECK
        or any(record[k] != trial[k] for k in ("binary", "library", "code", "decks"))
    ):
        raise ValueError("Incompatible simulation")
    expected = {f"{m}-{u}" for m in s.MODELS for u in s.SEEDS}
    if set(record["details"]) != expected:
        raise ValueError("Missing/extra case")
    return record, h


def run(root, stamp):
    record, h = check(root, stamp)
    items = {}
    averages = {}
    metadata = {}
    arrays = {"radius_A": MID}
    ref = {}
    with np.load(root / "records/start.npz", allow_pickle=False) as start:
        for m in s.MODELS:
            pool = []
            for seed in s.SEEDS:
                key = f"{m}-{seed}"
                c = h["cases"][key]
                if c["seed"] != seed or c["steps"] != s.LENGTH or c["box_A"] != s.BOX:
                    raise ValueError("Inconsistent conditions")
                checks, t, first, oxygen = audit.verify(
                    root, "simulation", key, c, record["details"][key], start
                )
                if seed in ref:
                    audit.close(first[:, :, 4:10], ref[seed], 1e-12)
                else:
                    ref[seed] = first[:, :, 4:10]
                data, items[key] = analyze(t, oxygen)
                arrays[key] = rdf(data["counts"])
                file = root / "records" / (key + ".npz")
                np.savez(file, **data)
                metadata[key] = dict(integrity=checks, arrays=digest(file))
                pool.append(data)
                print(key, items[key]["all"], checks, flush=True)
            averages[m] = aggregate(pool)
            arrays[m] = rdf(np.concatenate([a["counts"] for a in pool]))
            print(m, averages[m]["all"], flush=True)
    file = root / "records/rdf.npz"
    np.savez(file, **arrays)
    payload = dict(
        program=digest(Path(__file__)),
        reference=REF,
        simulation=stamp,
        preflight=CHECK,
        items=items,
        metadata=metadata,
        average=averages,
        curves=digest(file),
    )
    print(save(root / "evidence/liquid.json", payload))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("stamp")
    run(**vars(p.parse_args()))
