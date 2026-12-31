"""Reuse the sealed molecular pressure, temperature and RDF checks from run 34."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from liquid_check import audit
from liquid_check import structure as st
from liquid_check import system as s
from nonbonded.identity import digest, read, save
from water_control import control

INPUT = "2019bc9f0a2bce8dda1dfd6827c2afc20687c31d18a52b14adf34195cad757cc"
CHECK = "db0cb8725f5e317b846a6ca5a34a6e11435779d7d007370067eed0d3e37b87e4"
PROGRAM = "0df5bd435d11822e984bf91fad6f9691c4e33d0a9da15b64ad37c37c74c39b3c"
FIELDS = (
    "pressure_atm",
    "raw_atm",
    "temperature_K",
    "hvap_kcal_mol",
    "peak_A",
    "height",
    "neighbors_3_3",
    "Smin",
    "oxygen_msd_4ps_A2",
)


def contrasts(rows):
    result = {}
    for k in FIELDS:
        original, charge, lj, both = (rows[m][k] for m in ("lj", "ewq", "ewlj", "ew"))
        values = dict(
            swap_q_original_lj=charge - original,
            swap_q_ew_lj=both - lj,
            swap_lj_original_q=lj - original,
            swap_lj_ew_q=both - charge,
            swap_both=both - original,
            interaction=both - charge - lj + original,
        )
        if (
            abs(values["swap_q_ew_lj"] - values["swap_q_original_lj"] - values["interaction"])
            > 1.0e-8
            or abs(values["swap_lj_ew_q"] - values["swap_lj_original_q"] - values["interaction"])
            > 1.0e-8
        ):
            raise ValueError("Factor contrast")
        result[k] = values
    return result


def inputs(root, base):
    h = control.reference(root, INPUT)
    cert = read(root / "evidence/check.json", CHECK)
    record = read(root / "records/trial.json", cert["trial"])
    old = read(base / "evidence/liquid.json", control.SOURCE)
    prev = read(base / "records/simulation.json", old["simulation"])
    if (
        not all(v["passed"] for v in cert["checks"].values())
        or not cert["passed"]
        or record["code"] != PROGRAM
        or record["decks"] != INPUT
        or any(prev[k] != record[k] for k in ("binary", "library"))
        or prev["code"] != record["runner"]
        or digest(base / "records/start.npz") != h["initial"]
        or old["reference"] != st.REF
    ):
        raise ValueError("Invalid reference or preflight")
    return h, record, old


def analyze(root, base, stamp):
    h, trial, original = inputs(root, base)
    all_runs = read(root / "records/simulation.json", stamp)
    if (
        not stamp
        or all_runs["check"] != CHECK
        or any(trial[k] != all_runs[k] for k in ("code", "runner", "decks", "library", "binary"))
        or set(all_runs["details"]) != {f"{m}-{k}" for m in control.MODELS for k in s.SEEDS}
    ):
        raise ValueError("Wrong conditions")
    items = {}
    metadata = {}
    average = {}
    curves = {"radius_A": st.MID}
    ref = {}
    with np.load(root / "records/start.npz", allow_pickle=False) as archive:
        start = dict(archive)
    for mode in control.MODELS:
        series = []
        for seed in s.SEEDS:
            name = f"{mode}-{seed}"
            c = h["cases"][name]
            if c["seed"] != seed or c["steps"] != s.LENGTH or c["box_A"] != s.BOX:
                raise ValueError("Changed sampling")
            detail = all_runs["details"][name]
            if read(root / "simulation" / name / "completed.json") != detail:
                raise ValueError("Missing completion")
            check, t, first, oxygen = audit.verify(root, "simulation", name, c, detail, start)
            old = original["metadata"][f"lj-{seed}"]
            filename = base / "records" / f"lj-{seed}.npz"
            if digest(filename) != old["arrays"]:
                raise ValueError("Reference data changed")
            with np.load(filename, allow_pickle=False) as f:
                audit.close(t[:, 0], f["thermo"][:, 0], 0.0)
                audit.close(t[:, 6], f["thermo"][:, 6], 1.0e-7)
            if seed in ref:
                audit.close(first[:, :, 4:10], ref[seed], 1.0e-12)
            else:
                ref[seed] = first[:, :, 4:10]
            data, items[name] = st.analyze(t, oxygen)
            curves[name] = st.rdf(data["counts"])
            file = root / "records" / (name + ".npz")
            np.savez(file, **data)
            metadata[name] = dict(integrity=check, arrays=digest(file))
            series.append(data)
            print(name, items[name]["all"], flush=True)
        average[mode] = st.aggregate(series)
        curves[mode] = st.rdf(np.concatenate([a["counts"] for a in series]))
        print(mode, average[mode]["all"], flush=True)
    path = root / "records/rdf.npz"
    np.savez(path, **curves)
    joined = original["average"] | average
    separate = original["items"] | items
    diff = {k: contrasts({m: v[k] for m, v in joined.items()}) for k, _, _ in st.ranges()}
    seeds = {
        str(seed): contrasts({m: separate[f"{m}-{seed}"]["all"] for m in joined})
        for seed in s.SEEDS
    }
    payload = dict(
        source=control.SOURCE,
        program=digest(Path(__file__)),
        preflight=CHECK,
        simulation=stamp,
        reference=st.REF,
        average=average,
        items=items,
        metadata=metadata,
        curves=digest(path),
        differences=diff,
        seeds=seeds,
    )
    print("pressure", diff["all"]["pressure_atm"])
    print("enthalpy", diff["all"]["hvap_kcal_mol"])
    print(save(root / "evidence/liquid.json", payload))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("base", type=Path)
    p.add_argument("stamp")
    analyze(**vars(p.parse_args()))
