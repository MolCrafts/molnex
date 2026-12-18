"""Validate each sealed 60A trajectory, then compare equal-duration samples to 38."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from liquid_check import audit as checks
from liquid_check import structure
from liquid_check import system as water
from nonbonded.identity import digest, read, save
from polar_liquid import matched, validation
from rank_water import audit, preflight, prepare, series

PERMITS = {
    "S": "abb8ba32df1c2f9d91fe5afa5c179fe72811d50a6bb7726c8e61ab828dd29892",
    "P": "7969c8158ee9bc5ec50d0293adca99545b36406e4ecfdb8c1d4bcaa4ecdda9d9",
}
CONTROLS = {"S": "spline", "P": "mutual"}
OBS = (
    "temperature_K",
    "pressure_atm",
    "potential_kcal_mol",
    "hvap_kcal_mol",
    "peak_A",
    "height",
    "neighbors_3_3",
    "Smin",
    "oxygen_msd_4ps_A2",
)
FIELDS = ("thermo", "counts", "wave", "minimum", "msd")


def approval(root, mode):
    permit = read(root / f"evidence/{mode}.json", PERMITS[mode])
    if (
        permit["source"] != series.BASE
        or permit["plan"] != prepare.SPEC
        or permit["mode"] != mode
        or permit["variants"] != digest(Path(series.__file__))
        or permit["program"] != digest(Path(preflight.__file__))
        or permit["audit"] != digest(Path(audit.__file__))
        or not permit["approved"]
        or permit["ranks"] not in series.COUNTS
        or not permit["parallel"]["passed"]
        or any(not q["passed"] for q in permit["short"].values())
    ):
        raise ValueError("Unverified thermodynamic preflight")
    return permit


def summarize(data, mode):
    if mode not in series.MODES or len(data) not in (1, 3):
        raise ValueError("Use a single trajectory or all three seeds")
    values = matched.combine(data, True)
    for item in values.values():
        item["permanent_kcal_mol"] = item.pop("monopole_kcal_mol")
        induction = item["induction_kcal_mol"]
        if (mode == "S" and induction != 0.0) or (mode == "P" and not induction < 0.0):
            raise ValueError("Unexpected polarization in native thermo data")
    return values


def original(source):
    h = read(source / "evidence/matched.json", prepare.PARENT)
    if (
        h["source"] != matched.INDEX
        or h["program"] != digest(Path(matched.__file__))
        or h["records"] != digest(source / "records/matched.npz")
        or h["reference"] != structure.REF
        or h["step_fs"] != 1
        or h["start_exclusive"] != matched.BURN
        or h["end_inclusive"] != matched.END
        or h["block"] != matched.BLOCK
        or h["seeds"] != list(water.SEEDS)
        or h["geometry"] != validation.GEOMETRY
    ):
        raise ValueError("Different comparison, density or sampling interval")
    return h


def single(root, source, dest, mode, seed):
    a = approval(root, mode)
    inputs = series.reference(root, source, mode)
    ref = original(source)
    (case,) = series.plan(mode, "production", a["grid"], a["ranks"], seed)
    record, t, full, x = audit.trial(inputs, dest, case, a["driver"], a["native"], PERMITS[mode])
    if (
        not record["stable"]
        or record["snapshots"] != 17
        or record["oxygen"] != 257
        or record["samples"] != 1025
    ):
        raise ValueError("Unstable or incomplete run")
    if seed == 137:
        (smoke,) = series.plan(mode, "smoke", a["grid"], a["ranks"], seed)
        brief, u, frames, _ = audit.trial(inputs, dest, smoke, a["driver"], a["native"])
        if a["trials"][smoke["name"]]["status"] != brief["status"]:
            raise ValueError("Smoke inputs changed")
        checks.close(t[:2], u, 1e-6)
        checks.close(full[0], frames[0], 1e-9)
    data = matched.split(t, x)
    obs = summarize([data], mode)
    base = CONTROLS[mode] + "-" + str(seed)
    with np.load(source / "records/matched.npz", allow_pickle=False) as f:
        checks.close(t[0, [1, 2, 6]], f[base + "_thermo"][0, [1, 2, 6]], 1e-8)
        checks.close(structure.MID, f["radius_A"], 0.0)
    path = root / "records" / (case["name"] + ".npz")
    if path.exists():
        raise FileExistsError(path)
    np.savez_compressed(path, **data, complete=t, first=full[0], rdf=structure.rdf(data["counts"]))
    summary = dict(
        permit=PERMITS[mode],
        trial=case,
        record=record,
        program=digest(Path(__file__)),
        native=a["native"],
        observations=obs,
        previous=ref["items"][base]["all"],
        parent=prepare.PARENT,
        arrays=digest(path),
    )
    print(case["name"], obs["all"], save(path.with_suffix(".json"), summary))


def paired(items, left, right):
    rows = {}
    for k in OBS:
        x, y = (np.array([items[f"{v}-{s}"]["all"][k] for s in water.SEEDS]) for v in (left, right))
        delta = x - y
        rows[k] = dict(values=delta.tolist(), mean=float(delta.mean()), sd=float(delta.std(ddof=1)))
    return rows


def pool(root, source, dest, stamps):
    if len(stamps) != 6 or len(set(stamps)) != 6:
        raise ValueError("Need all independent trajectory digests in S then P order")
    ref = original(source)
    items = dict(ref["items"])
    averages = dict(ref["average"])
    records, contrast, initial, scatter = {}, {}, {}, {}
    before = source / "records/matched.npz"
    with np.load(before, allow_pickle=False) as f:
        raw = {k: f[k] for k in f.files if k.endswith("_rdf") or k == "radius_A"}
    for j, mode in enumerate(series.MODES):
        data = []
        permit = approval(root, mode)
        for i, seed in enumerate(water.SEEDS):
            (trial,) = series.plan(mode, "production", permit["grid"], permit["ranks"], seed)
            key = f"{mode}-{seed}"
            path = root / "records" / (trial["name"] + ".npz")
            r = read(path.with_suffix(".json"), stamps[3 * j + i])
            folder = dest / "production" / trial["name"]
            state = read(folder / "status.json", r["record"]["status"])
            if (
                r["permit"] != PERMITS[mode]
                or r["program"] != digest(Path(__file__))
                or r["trial"] != trial
                or r["parent"] != prepare.PARENT
                or r["arrays"] != digest(path)
                or not r["record"]["stable"]
                or state["trial"] != trial
                or any(
                    digest(folder / k) != v for k, v in (state["inputs"] | state["outputs"]).items()
                )
            ):
                raise ValueError("Changed native output")
            with np.load(path, allow_pickle=False) as f:
                xyzv = f["first"][:, :, 4:10]
                checks.close(initial.setdefault(seed, xyzv), xyzv, 1e-10)
                data.append({k: f[k] for k in FIELDS})
                for k in ("complete", "rdf", *FIELDS[1:]):
                    raw[key + "_" + k] = f[k]
            obs = summarize([data[-1]], mode)
            if obs != r["observations"]:
                raise ValueError("Unreproducible block estimates")
            records[key] = r["record"]
            items[key] = obs
        averages[mode] = summarize(data, mode)
        raw[mode + "_rdf"] = structure.rdf(np.concatenate([d["counts"] for d in data]))
        scatter[mode] = {
            k: float(np.std([items[f"{mode}-{s}"]["all"][k] for s in water.SEEDS], ddof=1))
            for k in OBS
        }
        contrast[mode] = paired(items, mode, CONTROLS[mode])
    contrast["P_minus_S"] = paired(items, "P", "S")
    path = root / "records/results.npz"
    if path.exists():
        raise FileExistsError(path)
    np.savez_compressed(path, **raw)
    report = dict(
        parent=prepare.PARENT,
        spec=prepare.SPEC,
        source=series.BASE,
        permits=PERMITS,
        program=digest(Path(__file__)),
        trials=stamps,
        seeds=list(water.SEEDS),
        summary=averages,
        individual=items,
        reference=structure.REF,
        contrasts=contrast,
        seed_sd=scatter,
        record=records,
        start_exclusive=matched.BURN,
        end_inclusive=matched.END,
        block=matched.BLOCK,
        arrays=digest(path),
    )
    print(save(path.with_suffix(".json"), report))
    for mode in series.MODES:
        print(mode, averages[mode]["all"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "source", "dest"):
        p.add_argument(k, type=Path)
    action = p.add_subparsers(dest="action", required=True)
    sub = action.add_parser("single")
    sub.add_argument("mode", choices=series.MODES)
    sub.add_argument("seed", type=int, choices=water.SEEDS)
    action.add_parser("pool").add_argument("stamps", nargs=6)
    args = vars(p.parse_args())
    (single if args.pop("action") == "single" else pool)(**args)
