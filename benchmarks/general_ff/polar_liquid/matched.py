"""Compare equal-duration LAMMPS records for the two static controls and mutual induction.

No dynamics is performed here. Statistics use the engine's unwrapped coordinates
and reported energies. A separate, longer analysis of both controls is retained.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from liquid_check import audit
from liquid_check import structure as st
from liquid_check import system as s
from nonbonded.identity import digest, read, save
from polar_liquid import recovery, timing, validation

PLAN = "e6a726c935e5b0d5bd67426b02fea2be03e5a691449728ecffac4cffea9af340"
INDEX = "32355403075bba69a7a1b2a25f9f732c18a27bcfd3c23235be72f82b0440e9c0"
SMOKE = "fd3103e96f261c987362ab6825a6cb7c95a86dc60ed6024f6d31158ad992ef20"
CHOICE = "a1a3130ad85206b34631c3e96563201372d0bb0386be2f670e83dc0030b507e6"
DRIVER = "5c93cc8653d4809a161fb3471b7d53d444632ca80211da468689c4802a629f4a"
STATS = "c0bc1cb101a4bc4fe5b93d9256784904ad842ecaa67ad6fc62917d67c573555a"
MESH = 36
BURN = 32768
END = 65536
BLOCK = 4096
NB = (END - BURN) // BLOCK


def inputs(root):
    trial = read(root / "evidence/smoke.json", SMOKE)
    speed = read(root / "evidence/timing.json", CHOICE)
    h, approved = timing.header(root, "matched", INDEX)
    if (
        digest(root / "evidence/running.md") != PLAN
        or digest(Path(st.__file__)) != STATS
        or trial["program"] != digest(Path(timing.__file__))
        or trial["parent"] != CHOICE
        or trial["chosen"] != MESH
        or not trial["trials"][str(MESH)]["passed"]
        or speed["chosen"] != MESH
        or MESH not in approved
        or h["steps"] != END
        or set(h["cases"]) != {str(k) for k in s.SEEDS}
        or set(h["grids"]) != {str(MESH)}
    ):
        raise ValueError("Wrong numerical checks, parameters or liquid study")
    for k, info in h["cases"].items():
        if info["seed"] != int(k) or info["base"] != "initial" or info["scale"] != 1:
            raise ValueError("Wrong start condition")
    return h


def ranges():
    yield "all", 0, NB
    yield "first", 0, NB // 2
    yield "last", NB // 2, NB
    for i in range(NB):
        yield f"block_{i + 1:02d}", i, i + 1


def split(t, oxygen):
    if t.shape != (END // 64 + 1, 17) or oxygen.shape != (END // 256 + 1, s.N, 3):
        raise ValueError("Insufficient samples")
    if not np.isfinite(t).all() or not np.isfinite(oxygen).all():
        raise ValueError("Nonfinite input")
    audit.close(t[:, 0], np.arange(0, END + 1, 64), 0.0)
    y = oxygen[BURN // 256 :]
    # Include the left boundary only as the starting point of a displacement.
    # Never take a difference between two independent trajectories.
    count, wave, near = st.histogram(y[1:])
    msd = st.displacements(y)[:: BLOCK // 256]
    if msd.shape != (NB,) or BLOCK // 256 != 16:
        raise ValueError("Incorrect 4.096 ps displacements")
    return dict(thermo=t[BURN // 64 + 1 :], counts=count, wave=wave, minimum=near, msd=msd)


def combine(data, mutual):
    out = {}
    for name, lo, hi in ranges():
        arrays = []
        for key, stride in (
            ("thermo", BLOCK // 64),
            ("counts", BLOCK // 256),
            ("wave", BLOCK // 256),
            ("minimum", BLOCK // 256),
            ("msd", 1),
        ):
            arrays.append(np.concatenate([d[key][lo * stride : hi * stride] for d in data]))
        obs = st.summary(*arrays)
        t = arrays[0]
        if mutual:
            # These are LAMMPS pair amoeba entries 4 and 5. The remaining
            # overlay includes the penetration correction, repulsion and dispersion.
            obs.update(
                monopole_kcal_mol=float(t[:, 8].mean() / s.N),
                induction_kcal_mol=float(t[:, 9].mean() / s.N),
                overlay_kcal_mol=float(t[:, 10].mean() / s.N),
            )
            audit.close((t[:, 8] + t[:, 9] + t[:, 10]) / s.N, t[:, 3] / s.N, 1e-10)
        out[name] = obs
    return out


def polar(root, h, seed, coords):
    key = str(seed)
    p = root / "trial/matched" / f"{key}-{MESH}"
    status = read(p / "status.json")
    check, t, initial, x = validation.read_trial(root, h, INDEX, key, MESH, coords)
    if (
        status["driver"] != DRIVER
        or status["spec"] != h["spec"]
        or not {"restart.a", "restart.b"} <= set(status["outputs"])
        or (p / "restart.a").stat().st_size == 0
        or (p / "restart.b").stat().st_size == 0
        or not (p / "log.lammps").read_text().splitlines()[-1].startswith("Total wall time:")
        or check["oxygen"] != END // 256 + 1
        or check["snapshots"] != END // 4096 + 1
        or check["samples"] != END // 64 + 1
    ):
        raise ValueError((key, "Incomplete native run"))
    check["milliseconds"] = 1000 * check["elapsed"] / END
    check["molpy"] = status["molpy"]
    return check, t, initial, x


def statics(source, h, rec, name, start):
    c = h["cases"][name]
    if c["steps"] != s.LENGTH or c["box_A"] != s.BOX or c["seed"] != int(name.split("-")[1]):
        raise ValueError("Incompatible static case")
    folder = source / "simulation" / name
    times = (folder / "log.lammps").read_text().split("Loop time of ")[1]
    check, t, initial, x = audit.verify(source, "simulation", name, c, rec["details"][name], start)
    check["milliseconds_long"] = 1000 * float(times.split()[0]) / s.LENGTH
    return check, t[: 1 + END // 64], initial, x[: 1 + END // 256]


def contrast(results, base):
    keys = (
        "pressure_atm",
        "hvap_kcal_mol",
        "temperature_K",
        "peak_A",
        "height",
        "neighbors_3_3",
        "Smin",
        "oxygen_msd_4ps_A2",
    )
    answer = {}
    for col in keys:
        diff = [
            results[f"mutual-{j}"]["all"][col] - results[f"{base}-{j}"]["all"][col] for j in s.SEEDS
        ]
        answer[col] = dict(
            differences=diff, mean=float(np.mean(diff)), sd=float(np.std(diff, ddof=1))
        )
    return answer


def run(root, source, simulation, liquid, identical):
    plan = inputs(root)
    rec, h = st.check(source, simulation)
    old = read(source / "evidence/liquid.json", liquid)
    if old["simulation"] != simulation or old["program"] != STATS:
        raise ValueError("Mismatched long run")
    proof = read(root / "evidence/identical.json", identical)
    if (
        proof["program"] != digest(Path(recovery.__file__))
        or proof["plan"] != recovery.PLAN
        or {k: v["step"] for k, v in proof["cases"].items()} != recovery.HISTORY
    ):
        raise ValueError("Unverified replay")
    with np.load(source / "records/start.npz", allow_pickle=False) as start:
        initial_state = dict(start)
    items = {}
    pool = {}
    raw = {"radius_A": st.MID}
    meta = {}
    initial = {}
    with np.load(root / "records/geometry.npz", allow_pickle=False) as coords:
        for m in (*s.MODELS, "mutual"):
            data = []
            for seed in s.SEEDS:
                key = f"{m}-{seed}"
                if m == "mutual":
                    check, t, first, x = polar(root, plan, seed, coords)
                else:
                    check, t, first, x = statics(source, h, rec, key, initial_state)
                if seed not in initial:
                    initial[seed] = first[:, :, 4:10]
                audit.close(initial[seed], first[:, :, 4:10], 1e-11)
                row = split(t, x)
                data.append(row)
                items[key] = combine([row], m == "mutual")
                meta[key] = check
                raw[key + "_rdf"] = st.rdf(row["counts"])
                raw[key + "_thermo"] = t
                for field in ("wave", "counts", "minimum", "msd"):
                    raw[key + "_" + field] = row[field]
                print(key, items[key]["all"], flush=True)
            pool[m] = combine(data, m == "mutual")
            raw[m + "_rdf"] = st.rdf(np.concatenate([a["counts"] for a in data]))
    file = root / "records/matched.npz"
    np.savez_compressed(file, **raw)
    results = dict(
        plan=PLAN,
        program=digest(Path(__file__)),
        source=INDEX,
        preflight=SMOKE,
        geometry=validation.GEOMETRY,
        static_simulation=simulation,
        static_long=liquid,
        overlap=identical,
        reference=st.REF,
        step_fs=1,
        start_exclusive=BURN,
        end_inclusive=END,
        block=BLOCK,
        seeds=list(s.SEEDS),
        metadata=meta,
        items=items,
        average=pool,
        records=digest(file),
        polar_minus={m: contrast(items, m) for m in s.MODELS},
        longer={m: old["average"][m]["all"] for m in s.MODELS},
    )
    print(save(root / "evidence/matched.json", results))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("source", type=Path)
    for k in ("simulation", "liquid", "identical"):
        p.add_argument(k)
    run(**vars(p.parse_args()))
