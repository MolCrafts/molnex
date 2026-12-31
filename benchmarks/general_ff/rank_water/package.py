"""Assemble the exact LAMMPS water inputs, measured samples and auditable snapshots."""

from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from fixed_fit.contract import require
from liquid_check import system as water
from nonbonded.identity import digest, read, save
from polar_liquid import matched
from rank_delivery.stage import archive
from rank_water import controls, overlap, prepare, recovery, results, series, snapshot
from water_terms import aggregate, cases

HERE = Path(__file__).resolve().parent
SWAPS = "34047f31facde2ffd7e4a2433fad528888705d5ce9b4d8cbae8921f69eaa75df"
OBS = (
    *results.OBS,
    "minimum_A",
    "raw_atm",
    "samples",
    "frames",
    "pressure_sd_atm",
    "permanent_kcal_mol",
    "monopole_kcal_mol",
    "induction_kcal_mol",
    "overlay_kcal_mol",
)
MODES = ("S", "P", "spline", "mutual", "lj", "ewq", "ewlj", "ew")


def write(path, rows):
    with path.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def cp(src, dest, stamp=None):
    dest.parent.mkdir(parents=True, exist_ok=True)
    require(
        not dest.exists() and not src.is_symlink() and src.is_file(), "Invalid copy " + str(src)
    )
    shutil.copyfile(src, dest)
    require(digest(dest) == (stamp or digest(src)), "Package copy mismatch")


def load(a):
    require(
        all(len(k) == 64 for k in (a.stamp, a.recovered, a.combined)), "Expected sealed records"
    )
    root = a.root / "records"
    main = read(root / "results.json", a.stamp)
    ok = read(root / "recovery.json", a.recovered)
    swaps = read(root / "controls.json", SWAPS)
    terms = read(a.terms / "records/combined.json", a.combined)
    require(
        main["spec"] == prepare.SPEC == digest(a.root / "evidence/spec.md")
        and main["source"] == series.BASE
        and main["program"] == digest(results.__file__)
        and main["permits"] == results.PERMITS
        and main["arrays"] == digest(root / "results.npz")
        and main["parent"] == swaps["parent"] == prepare.PARENT
        and main["trials"] == ok["trials"]
        and len(set(main["trials"])) == 6
        and main["trials"][:3] == swaps["trials"]
        and swaps["source"] == digest(controls.__file__)
        and swaps["arrays"] == digest(root / "controls.npz")
        and ok["source"] == digest(recovery.__file__)
        and set(ok["repeated"]) == set(recovery.ARCHIVES)
        and main["seeds"] == swaps["seeds"] == terms["seeds"] == list(water.SEEDS)
        and main["start_exclusive"] == swaps["start_exclusive"] == matched.BURN
        and main["end_inclusive"] == swaps["end_inclusive"] == matched.END
        and main["block"] == swaps["block"] == matched.BLOCK
        and terms["parent"] == a.stamp
        and terms["source"] == digest(aggregate.__file__)
        and terms["protocol"] == cases.SPEC
        and terms["pilot"] == aggregate.PILOT
        and terms["steps"] == list(cases.STEPS),
        "Inconsistent water records",
    )
    parents = results.original(a.source)
    require(
        all(main["summary"][k] == v for k, v in parents["average"].items())
        and all(main["individual"][k] == v for k, v in parents["items"].items())
        and main["reference"] == parents["reference"],
        "Previous averages changed",
    )
    for v in terms["results"].values():
        for row in [v["combined"], *v["seeds"].values()]:
            require(
                aggregate.decomposition(row["values"])
                == {k: row[k] for k in ("by_ensemble", "contributions")},
                "Terms differ",
            )
    return main, ok, swaps, terms


def production(root, dest, kit, mode, seed, permit, stamp):
    label = f"{mode}-{seed}"
    (case,) = series.plan(mode, "production", permit["grid"], permit["ranks"], seed)
    name = case["name"]
    entry = read(root / "records" / (name + ".json"), stamp)
    folder = dest / "production" / name
    state = recovery.output(folder, entry["record"]["status"], permit, "production", matched.END)
    require(
        case == state["trial"] == entry["trial"]
        and entry["record"]["stable"]
        and entry["permit"] == state["approval"] == results.PERMITS[mode]
        and digest(root / "records" / (name + ".npz")) == entry["arrays"],
        "Inconsistent production tags",
    )
    cp(root / "records" / (name + ".json"), kit / "proof" / "trials" / (label + ".json"), stamp)
    for k, v in state["inputs"].items():
        cp(folder / k, kit / "native" / label / k, v)
    for k in (*overlap.SAMPLES, "log.lammps", "status.json"):
        cp(
            folder / k,
            kit / "reference" / label / k,
            state["outputs"].get(k, entry["record"]["status"]),
        )
    if seed == 137:
        tag = mode + "-64"
        smoke = dest / "smoke" / name
        proof = permit["trials"][name]["status"]
        mini = recovery.output(smoke, proof, permit, "smoke", series.SMOKE)
        require(
            series.schedule((folder / "system.in").read_text(), series.SMOKE)
            == (smoke / "system.in").read_text()
            and all(mini["inputs"][k] == v for k, v in state["inputs"].items() if k != "system.in"),
            "Short example drift",
        )
        for k, v in mini["inputs"].items():
            cp(smoke / k, kit / "native" / tag / k, v)
        for k in ("status.json", *overlap.SAMPLES, "log.lammps"):
            cp(smoke / k, kit / "reference" / tag / k, mini["outputs"].get(k, proof))
    return entry


def static_case(folder, kit, permit, token):
    label = folder.name
    state = recovery.output(folder, token, permit, "pressure", 0)
    require(
        state["approval"] == aggregate.PILOT
        and state["trial"]["spec"] == cases.SPEC
        and state["trial"]["ranks"] == 4,
        "Wrong diagnostic deck",
    )
    out = kit / "snapshots" / label
    cp(folder / "status.json", out / "status.json", token)
    cp(folder / "log.lammps", out / "log.lammps", state["outputs"]["log.lammps"])
    for k, v in state["inputs"].items():
        asset = kit / "assets" / v
        if not asset.exists():
            cp(folder / k, asset, v)
    with TemporaryDirectory() as t:
        back = Path(t) / label
        snapshot.materialize(kit, label, back)
        require({q.name: digest(q) for q in back.iterdir()} == state["inputs"], "Failed round trip")


def snapshots(a, terms, permits):
    data = []
    for j, token in enumerate(terms["stamps"]):
        mode, seed = "SP"[j // 3], water.SEEDS[j % 3]
        label = f"{mode}-{seed}"
        path = a.terms / "records" / (label + ".json")
        h = read(path, token)
        cp(path, a.kit / "proof" / "diagnostics" / path.name, token)
        require(
            h["verified"]
            and h["sample"] == mode
            and h["seed"] == seed
            and h["pilot"] == aggregate.PILOT
            and h["origin"] == read(a.root / "records/results.json", a.stamp)["trials"][j]
            and set(h["rows"]) == {f"{label}-{s}" for s in cases.STEPS},
            "Diagnostic selection changed",
        )
        for step in cases.STEPS:
            slot = label + "-" + str(step)
            row = h["rows"][slot]
            for variant in cases.VARIANTS:
                folder = a.points / "pressure" / (slot + "-" + variant)
                static_case(folder, a.kit, permits[variant[0]], row["status"][variant])
                x = row["data"][variant]
                require(x["kinetic"] == 0, "Nonzero static kinetic term")
                data.append(
                    dict(
                        sample=mode,
                        seed=seed,
                        step=step,
                        variant=variant,
                        configurational_atm=x["pressure"],
                        sample_kinetic_atm=row["control"][mode * 2]["kinetic"],
                        energy_kcal_mol=x["energy"],
                        permanent_kcal_mol=x["permanent"],
                        induction_kcal_mol=x["induction"],
                        radial_kcal_mol=x["radial"],
                    )
                )
    require(
        len(data) == 384 and len(list((a.kit / "snapshots").iterdir())) == 384,
        "Missing static cases",
    )
    write(a.kit / "tables" / "snapshots.csv", data)


def datasets(a, main, swaps):
    summary = main["summary"] | swaps["summary"]
    individual = main["individual"] | swaps["individual"]
    require(
        set(summary) == set(MODES)
        and set(individual) == {f"{m}-{s}" for m in MODES for s in water.SEEDS},
        "Missing equal-duration comparisons",
    )
    with (
        np.load(a.root / "records/results.npz", allow_pickle=False) as x,
        np.load(a.source / "records/matched.npz", allow_pickle=False) as y,
        np.load(a.root / "records/controls.npz", allow_pickle=False) as z,
    ):
        radius = x["radius_A"]
        require(
            len(radius) == 600
            and np.array_equal(radius, y["radius_A"])
            and np.array_equal(radius, z["radius_A"]),
            "Changed bins",
        )
        rdf = {}
        trace = {}
        for m in MODES:
            source = z if m in swaps["summary"] else x if m in series.MODES else y
            for seed in ["all", *water.SEEDS]:
                key = m if seed == "all" else f"{m}-{seed}"
                v = source[key + "_rdf"]
                require(
                    v.shape == radius.shape and np.isfinite(v).all() and (v >= 0).all(),
                    "Invalid RDF",
                )
                rdf[key] = v
                if seed != "all":
                    t = source[key + ("_complete" if m in series.MODES else "_thermo")]
                    require(
                        t.shape == (1025, 17)
                        and np.array_equal(t[:, 0], np.arange(0, 65537, 64))
                        and np.isfinite(t).all()
                        and abs(t[513:, 14].mean() - individual[key]["all"]["pressure_atm"]) < 1e-7,
                        "Wrong trace",
                    )
                    trace[key] = t
    return dict(summary=summary, individual=individual, radius=radius, rdf=rdf, trace=trace)


def tables(folder, data, terms):
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for mode in MODES:
        for seed in ["all", *water.SEEDS]:
            series_data = (
                data["summary"][mode] if seed == "all" else data["individual"][f"{mode}-{seed}"]
            )
            for window, lo, hi in matched.ranges():
                v = series_data[window]
                rows.append(
                    dict(
                        model=mode,
                        seed=seed,
                        window=window,
                        start_exclusive_ps=(matched.BURN + matched.BLOCK * lo) / 1000,
                        end_inclusive_ps=(matched.BURN + matched.BLOCK * hi) / 1000,
                        **{k: v.get(k) for k in OBS},
                    )
                )
    write(folder / "statistics.csv", rows)
    write(
        folder / "rdf.csv",
        [
            dict(radius_A=float(r), **{k: v[i] for k, v in data["rdf"].items()})
            for i, r in enumerate(data["radius"])
        ],
    )
    trace = []
    for key, t in data["trace"].items():
        m, s = key.split("-")
        for v in t:
            trace.append(
                dict(
                    model=m,
                    seed=s,
                    step=int(v[0]),
                    time_ps=v[0] / 1000,
                    temperature_K=v[1],
                    com_pressure_atm=v[14],
                    raw_pressure_atm=v[5],
                    potential_kcal_mol=v[3] / water.N,
                    selected=int(v[0] > matched.BURN),
                )
            )
    write(folder / "thermo.csv", trace)
    components = []
    shifts = []
    for k, v in terms["results"].items():
        for seed, d in {"all": v["combined"], **v["seeds"]}.items():
            components.append(dict(quantity=k, seed=seed, **d["contributions"]))
            for m in "SP":
                shifts.append(
                    dict(quantity=k, seed=seed, sample=m, **d["by_ensemble"][m], **d["values"][m])
                )
    write(folder / "decomposition.csv", components)
    write(folder / "switches.csv", shifts)


def stage(a):
    from rank_water import viewer

    main, ok, swaps, terms = load(a)
    data = datasets(a, main, swaps)
    kit = a.kit
    kit.mkdir(parents=True)
    permits = {m: results.approval(a.root, m) for m in series.MODES}
    for j, token in enumerate(main["trials"]):
        mode, seed = "SP"[j // 3], water.SEEDS[j % 3]
        rec = production(a.root, a.dest, kit, mode, seed, permits[mode], token)
        key = f"{mode}-{seed}"
        require(
            main["record"][key] == rec["record"] and main["individual"][key] == rec["observations"],
            "Changed individual analysis",
        )
        for old, stamp in ok["repeated"].items():
            if old.rsplit(".", 1)[0] == rec["trial"]["name"]:
                require(stamp == recovery.restart(a.root, a.dest, old, token), "Unverified overlap")
    tables(kit / "tables", data, terms)
    snapshots(a, terms, permits)
    for name in ("P", "S"):
        cp(
            a.root / "evidence" / (name + ".json"),
            kit / "proof" / ("preflight-" + name + ".json"),
            results.PERMITS[name],
        )
        cp(
            a.root / "inputs" / name / "parameters.json",
            kit / "proof" / ("parameters-" + name + ".json"),
        )
    for name, token in {
        "results": a.stamp,
        "controls": SWAPS,
        "recovery": a.recovered,
        "placement": ok["checks"]["placement"],
        "rebind": ok["checks"]["rebind"],
        "failure-check": ok["checks"]["failed"],
        "rebind-check": ok["checks"]["snapshot"],
        **{"overlap-" + k: v for k, v in ok["repeated"].items()},
    }.items():
        cp(a.root / "records" / (name + ".json"), kit / "proof" / (name + ".json"), token)
    cp(a.terms / "records/combined.json", kit / "proof/combined.json", a.combined)
    cp(a.root / "evidence/spec.md", kit / "proof/66.md", prepare.SPEC)
    cp(a.terms / "evidence/spec.md", kit / "proof/69.md", cases.SPEC)
    cp(HERE / "RECOVERY.md", kit / "proof/RECOVERY.md")
    cp(HERE / "RUN.md", kit / "README.md")
    cp(HERE / "snapshot.py", kit / "snapshot.py")
    viewer.render(kit / "report.html", data, main, terms)
    certificate = archive(kit, a.out)
    print(
        certificate["bytes"],
        certificate["archive"],
        save(
            a.root / "records" / (kit.name + ".json"),
            dict(
                production=a.stamp,
                diagnostic=a.combined,
                recovery=a.recovered,
                code=digest(__file__),
                **certificate,
            ),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "source", "terms", "dest", "points", "kit", "out"):
        p.add_argument(k, type=Path)
    for k in ("stamp", "recovered", "combined"):
        p.add_argument(k)
    stage(p.parse_args())
