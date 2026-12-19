"""Archive accepted FFTW water runs and rebuild all 384 static LAMMPS decks."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from fft_water import contract as c
from fft_water import results, terms
from fixed_fit.contract import require
from liquid_check import system as water
from nonbonded.identity import digest, read, save
from polar_liquid import matched
from rank_delivery.stage import archive
from rank_water import overlap, recovery, series, snapshot
from rank_water import results as old
from rank_water.package import cp, write
from water_terms import aggregate, cases

HERE = Path(__file__).resolve().parent


def check_run(path, pin, auth, stage, steps, approval):
    state = recovery.output(path, pin, auth, stage, steps)
    require(
        state["engine"] == terms.ENGINE
        and state["replay"] == c.PLAN
        and state["plan"] == c.PARENT
        and state["approval"] == approval
        and state["trial"]["grid"] == 36,
        "Unexpected build or FFTW authorization",
    )
    return state


def trajectory(root, base, kit, mode, seed, auth, stamp):
    tag = f"{mode}-{seed}"
    (trial,) = series.plan(mode, "production", auth["grid"], auth["ranks"], seed)
    name = trial["name"]
    rec = root / "records" / (name + ".json")
    entry = read(rec, stamp)
    state_pin = entry["record"]["status"]
    path = base / "production" / name
    state = check_run(path, state_pin, auth, "production", matched.END, terms.PINS[mode])
    require(
        trial == state["trial"] == entry["trial"]
        and entry["record"]["stable"]
        and entry["engine"] == terms.ENGINE
        and entry["plan"] == c.PLAN
        and entry["permit"] == terms.PINS[mode]
        and entry["program"] == digest(results.__file__)
        and entry["analysis"] == digest(old.__file__)
        and digest(rec.with_suffix(".npz")) == entry["arrays"],
        "Incomplete 65536-step evidence",
    )
    cp(rec, kit / "proof/trials" / (tag + ".json"), stamp)

    def inputs(label, source, s, token):
        for k, h in s["inputs"].items():
            cp(source / k, kit / "native" / label / k, h)
        for k in (*overlap.SAMPLES, "log.lammps", "status.json"):
            cp(source / k, kit / "reference" / label / k, s["outputs"].get(k, token))

    inputs(tag, path, state, state_pin)
    if seed == 137:
        mini = base / "smoke" / name
        check = auth["trials"][name]["status"]
        before = check_run(mini, check, auth, "smoke", series.SMOKE, None)
        require(
            series.schedule((path / "system.in").read_text(), series.SMOKE)
            == (mini / "system.in").read_text()
            and all(
                before["inputs"][p] == h for p, h in state["inputs"].items() if p != "system.in"
            ),
            "Smoke and full simulation do not match",
        )
        inputs(mode + "-64", mini, before, check)
    return entry


def snapshot_case(base, kit, auth, tag, pin, warm):
    path = base / "pressure" / tag
    state = check_run(path, pin, auth, "pressure", 0, warm)
    trial = state["trial"]
    require(
        trial["spec"] == cases.SPEC and trial["ranks"] == 4 and trial["name"] == tag,
        "Invalid crossed pressure data",
    )
    folder = kit / "snapshots" / tag
    cp(path / "status.json", folder / "status.json", pin)
    cp(path / "log.lammps", folder / "log.lammps", state["outputs"]["log.lammps"])
    for k, h in state["inputs"].items():
        dst = kit / "assets" / h
        if not dst.exists():
            cp(path / k, dst, h)
    with TemporaryDirectory() as temp:
        dest = Path(temp) / tag
        snapshot.materialize(kit, tag, dest)
        require(
            {p.name: digest(p) for p in dest.iterdir()} == state["inputs"],
            "Snapshot round trip failed",
        )


def snapshots(root, base, kit, mode, seed, auth, pin, origin, warm, header):
    tag = f"{mode}-{seed}"
    path = root / "records" / f"terms-{tag}.json"
    d = read(path, pin)
    require(
        d["verified"]
        and d["origin"] == origin
        and d["header"] == header
        and d["pilot"] == warm
        and d["sample"] == mode
        and d["seed"] == seed
        and set(d["rows"]) == {tag + "-" + str(k) for k in cases.STEPS},
        "Incorrect sample",
    )
    cp(path, kit / "proof/trials" / path.name, pin)
    rows = []
    for step in cases.STEPS:
        key = tag + "-" + str(step)
        row = d["rows"][key]
        require(set(row["data"]) == set(row["status"]) == set(cases.VARIANTS), "Missing variant")
        for variant in cases.VARIANTS:
            snapshot_case(
                base, kit, auth[variant[0]], key + "-" + variant, row["status"][variant], warm
            )
            v = row["data"][variant]
            require(v["kinetic"] == 0, "Nonzero kinetic term on static input")
            rows.append(
                dict(
                    sample=mode,
                    seed=seed,
                    step=step,
                    variant=variant,
                    configurational_atm=v["pressure"],
                    sample_kinetic_atm=row["control"][mode * 2]["kinetic"],
                    energy_kcal_mol=v["energy"],
                    permanent_kcal_mol=v["permanent"],
                    induction_kcal_mol=v["induction"],
                    radial_kcal_mol=v["radial"],
                )
            )
    return rows


def statistics(main, diag, archive_file, target):
    traces = []
    summary = []
    rdf = {}
    for mode in series.MODES:
        for seed in ("all", *water.SEEDS):
            key = f"{mode}-{seed}"
            item = main["summary"][mode] if seed == "all" else main["individual"][key]
            for window, lo, hi in matched.ranges():
                v = item[window]
                summary.append(
                    dict(
                        mode=mode,
                        seed=seed,
                        window=window,
                        start_exclusive_ps=(matched.BURN + matched.BLOCK * lo) / 1000,
                        end_inclusive_ps=(matched.BURN + matched.BLOCK * hi) / 1000,
                        **{k: val for k, val in v.items() if isinstance(val, (int, float))},
                    )
                )
            if seed != "all":
                data = archive_file[key + "_complete"]
                np.testing.assert_array_equal(data[:, 0], np.arange(0, matched.END + 1, 64))
                for v in data:
                    traces.append(
                        dict(
                            mode=mode,
                            seed=seed,
                            step=int(v[0]),
                            time_ps=v[0] / 1000,
                            temperature_K=v[1],
                            com_pressure_atm=v[14],
                            raw_pressure_atm=v[5],
                            potential_kcal_mol=v[3] / water.N,
                            selected=int(v[0] > matched.BURN),
                        )
                    )
            col = mode if seed == "all" else key
            rdf[col] = archive_file[col + "_rdf"]
    write(target / "statistics.csv", summary)
    write(target / "thermo.csv", traces)
    write(
        target / "rdf.csv",
        [
            dict(radius_A=r, **{k: a[i] for k, a in rdf.items()})
            for i, r in enumerate(archive_file["radius_A"])
        ],
    )
    items = []
    detail = []
    for name, rows in diag["results"].items():
        for seed, row in {"all": rows["combined"], **rows["seeds"]}.items():
            items.append(dict(quantity=name, seed=seed, **row["contributions"]))
            for mode in series.MODES:
                detail.append(
                    dict(
                        quantity=name,
                        seed=seed,
                        sample=mode,
                        **row["by_ensemble"][mode],
                        **row["values"][mode],
                    )
                )
    write(target / "decomposition.csv", items)
    write(target / "switches.csv", detail)


def assemble(root, base, source, driver, target, pooled, diagnostic, warm):
    require(not target.exists() and not target.with_suffix(".zip").exists(), "Choose a new target")
    main = read(root / "records/results.json", pooled)
    diag = read(root / "records/terms.json", diagnostic)
    head = terms.header(root, driver)
    require(
        main["engine"] == terms.ENGINE
        and main["program"] == digest(results.__file__)
        and main["spec"] == c.PLAN
        and main["permits"] == terms.PINS
        and main["source"] == series.BASE
        and main["seeds"] == list(water.SEEDS)
        and main["reference"] == old.original(source)["reference"]
        and main["arrays"] == digest(root / "records/results.npz")
        and diag["parent"] == pooled
        and diag["header"] == head
        and diag["pilot"] == warm
        and diag["terms"] == digest(aggregate.__file__)
        and diag["protocol"] == cases.SPEC
        and len(main["trials"])
        == len(set(main["trials"]))
        == len(set(diag["stamps"]))
        == len(diag["stamps"])
        == 6
        and (np.asarray(diag["worst"]["closure"]) <= cases.CLOSURE).all()
        and (np.asarray(diag["worst"]["rescore"]) <= cases.TOLERANCE).all(),
        "Water data do not have the same provenance",
    )
    auth, _ = terms.controls(root, source)
    builder = c.build(root, terms.ENGINE)
    records = target / "proof"
    static = []
    for i, m in enumerate(series.MODES):
        for k, seed in enumerate(water.SEEDS):
            j = 3 * i + k
            stamp = main["trials"][j]
            entry = trajectory(root, base / "main", target, m, seed, auth[m], stamp)
            require(
                main["individual"][f"{m}-{seed}"] == entry["observations"]
                and main["record"][f"{m}-{seed}"] == entry["record"],
                "Unmatched pooled data",
            )
            static.extend(
                snapshots(
                    root,
                    base / "terms",
                    target,
                    m,
                    seed,
                    auth,
                    diag["stamps"][j],
                    stamp,
                    warm,
                    head,
                )
            )
    require(len(static) == len(list((target / "snapshots").iterdir())) == 384, "Incomplete cases")
    data = target / "tables"
    data.mkdir()
    write(data / "snapshots.csv", static)
    with np.load(root / "records/results.npz", allow_pickle=False) as d:
        statistics(main, diag, d, data)
    for name, stamp in (
        ("results.json", pooled),
        ("terms.json", diagnostic),
        ("terms-warm.json", warm),
        ("results.npz", main["arrays"]),
    ):
        cp(root / "records" / name, records / name, stamp)
    for name in (
        "engine.json",
        "S.json",
        "P.json",
        "ready-S.json",
        "ready-P.json",
        "replay.md",
        "spec.md",
        "terms.md",
        "build.sh",
    ):
        cp(root / "evidence" / name, records / name)
    for name, stamp in builder["build"].items():
        cp(root / "build" / name, records / "build" / name, stamp)
    for f in sorted((root / "records").glob("overlap-*.json")):
        cp(f, records / f.name)
    cp(Path(snapshot.__file__), target / "snapshot.py")
    cp(HERE / "REPLAY.md", target / "README.md")
    save(
        target / "bundle.json",
        dict(
            program=digest(__file__),
            trials=main["trials"],
            engine=terms.ENGINE,
            permits=terms.PINS,
            water=pooled,
            diagnostic=diagnostic,
            quantity="COM pressure at fixed volume",
            steps=matched.END,
            temperature_K=298.15,
            molecules=water.N,
            seeds=list(water.SEEDS),
            snapshots=len(static),
            steps_with_network_calls=0,
        ),
    )
    receipt = archive(target, target.with_suffix(".zip"))
    print(receipt["archive"], receipt["bytes"], len(receipt["files"]))
    print(save(target.with_name(target.name + "-archive.json"), receipt))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "base", "source", "driver", "target"):
        p.add_argument(name, type=Path)
    for name in ("pooled", "diagnostic", "warm"):
        p.add_argument(name)
    assemble(**vars(p.parse_args()))
