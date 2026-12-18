"""Six sealed FFTW trajectories and the original time-block comparisons."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from fft_water import contract as c
from fixed_fit.contract import require
from liquid_check import audit as checks
from liquid_check import structure
from liquid_check import system as water
from nonbonded.identity import digest, read, save
from polar_liquid import matched
from rank_water import audit, prepare, series
from rank_water import results as historical


def verify(root, source, dest, engine, mode, pin, seed):
    auth = c.approved(root, engine, mode, pin)
    inputs = series.reference(root, source, mode)
    (trial,) = series.plan(mode, "production", auth["grid"], auth["ranks"], seed)
    path = dest / "production" / trial["name"]
    h = read(path / "status.json")
    require(
        h["engine"] == engine and h["replay"] == c.PLAN and h["approval"] == pin,
        "Different build or approval",
    )
    record, t, x, oxygen = audit.trial(inputs, dest, trial, auth["driver"], auth["native"], pin)
    require(
        record["stable"]
        and (record["snapshots"], record["oxygen"], record["samples"]) == (17, 257, 1025),
        "Wrong trajectory length",
    )
    if seed == 137:
        (short,) = series.plan(mode, "smoke", auth["grid"], auth["ranks"], seed)
        old, u, f, _ = audit.trial(inputs, dest, short, auth["driver"], auth["native"])
        require(old == auth["trials"][short["name"]], "Unmatched smoke trajectory")
        checks.close(t[:2], u, 1e-6)
        checks.close(x[0], f[0], 1e-9)
    ref = historical.original(source)
    base = historical.CONTROLS[mode] + "-" + str(seed)
    with np.load(source / "records/matched.npz", allow_pickle=False) as z:
        checks.close(t[0, [1, 2, 6]], z[base + "_thermo"][0, [1, 2, 6]], 1e-8)
        checks.close(structure.MID, z["radius_A"], 0)
    data = matched.split(t, oxygen)
    return (
        dict(
            permit=pin,
            engine=engine,
            plan=c.PLAN,
            record=record,
            trial=trial,
            program=digest(__file__),
            parent=prepare.PARENT,
            analysis=digest(historical.__file__),
            observations=historical.summarize([data], mode),
            previous=ref["items"][base]["all"],
        ),
        t,
        x,
        data,
    )


def one(root, source, dest, engine, mode, pin, seed):
    rec, t, x, data = verify(root, source, dest, engine, mode, pin, seed)
    path = root / "records" / (rec["trial"]["name"] + ".npz")
    require(not path.exists() and not path.with_suffix(".json").exists(), "Existing run")
    np.savez_compressed(path, **data, complete=t, first=x[0], rdf=structure.rdf(data["counts"]))
    print(
        rec["observations"]["all"], save(path.with_suffix(".json"), dict(rec, arrays=digest(path)))
    )


def pool(root, source, dest, engine, pins, stamps):
    require(
        len(pins) == len(set(pins)) == 2 and len(stamps) == len(set(stamps)) == 6,
        "Require two independent approvals and six distinct trajectories",
    )
    ref = historical.original(source)
    items = dict(ref["items"])
    summary = dict(ref["average"])
    scatter = {}
    records = {}
    contrast = {}
    poses = {}
    raw = {"radius_A": structure.MID}
    with np.load(source / "records/matched.npz", allow_pickle=False) as z:
        raw.update({k: z[k] for k in z if k.endswith("_rdf")})
    for j, mode in enumerate(series.MODES):
        groups = []
        for i, seed in enumerate(water.SEEDS):
            key = f"{mode}-{seed}"
            rec, t, x, d = verify(root, source, dest, engine, mode, pins[j], seed)
            path = root / "records" / (rec["trial"]["name"] + ".npz")
            h = read(path.with_suffix(".json"), stamps[j * 3 + i])
            require(h == dict(rec, arrays=digest(path)), "Changed water trajectory or statistics")
            with np.load(path, allow_pickle=False) as f:
                for k, val in dict(
                    d, complete=t, first=x[0], rdf=structure.rdf(d["counts"])
                ).items():
                    np.testing.assert_array_equal(f[k], val)
                    if k not in ("thermo", "first"):
                        raw[key + "_" + k] = val
            pose = x[0, :, :, 4:10]
            checks.close(poses.setdefault(seed, pose), pose, 1e-10)
            groups.append(d)
            items[key] = rec["observations"]
            records[key] = rec["record"]
        summary[mode] = historical.summarize(groups, mode)
        raw[mode + "_rdf"] = structure.rdf(np.concatenate([d["counts"] for d in groups]))
        scatter[mode] = {
            k: float(np.std([items[f"{mode}-{s}"]["all"][k] for s in water.SEEDS], ddof=1))
            for k in historical.OBS
        }
        contrast[mode] = historical.paired(items, mode, historical.CONTROLS[mode])
    contrast["P_minus_S"] = historical.paired(items, "P", "S")
    path = root / "records/results.npz"
    require(not path.exists() and not path.with_suffix(".json").exists(), "Existing pool")
    np.savez_compressed(path, **raw)
    report = dict(
        spec=c.PLAN,
        source=series.BASE,
        parent=prepare.PARENT,
        engine=engine,
        permits=dict(zip(series.MODES, pins, strict=True)),
        program=digest(__file__),
        trials=stamps,
        seeds=list(water.SEEDS),
        summary=summary,
        individual=items,
        reference=structure.REF,
        contrasts=contrast,
        seed_sd=scatter,
        record=records,
        arrays=digest(path),
    )
    for mode in series.MODES:
        print(mode, summary[mode]["all"], scatter[mode])
    print(save(path.with_suffix(".json"), report))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "source", "dest"):
        p.add_argument(k, type=Path)
    p.add_argument("engine")
    sub = p.add_subparsers(required=True)
    a = sub.add_parser("trial")
    a.add_argument("mode", choices=series.MODES)
    a.add_argument("pin")
    a.add_argument("seed", type=int, choices=water.SEEDS)
    a.set_defaults(callback=one)
    a = sub.add_parser("pool")
    a.add_argument("pins", nargs=2)
    a.add_argument("stamps", nargs=6)
    a.set_defaults(callback=pool)
    args = vars(p.parse_args())
    args.pop("callback")(**args)
