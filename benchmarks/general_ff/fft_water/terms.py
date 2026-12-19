"""Repeat the fixed 69 pressure decomposition using only matched FFTW frames."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from fft_water import contract as c
from fft_water import results
from fixed_fit.contract import require
from liquid_check import audit as checks
from liquid_check import system as water
from nonbonded.identity import digest, read, save
from rank_water import audit, series
from water_terms import aggregate, cases

PINS = {
    "S": "b5d288fa24439e25f5c1776868136d4c8b992dfd74d59d671f894b083957d974",
    "P": "8d1fdf00a89725cf2964b3451e1005d7fa1510aeec54f80bc9d009fc28028ba8",
}
ENGINE = "751d73aba4e13904f4d490fed1952eaa2cb5fd7f27a832ccb707a148a9003090"


def controls(root, source):
    require(digest(root / "evidence/terms.md") == cases.SPEC, "Changed diagnostic spec")
    builds = {m: c.approved(root, ENGINE, m, pin) for m, pin in PINS.items()}
    require(all(a["grid"] == 36 for a in builds.values()), "Require the same 36 mesh")
    refs = {m: series.reference(root, source, m) for m in series.MODES}
    s, p = (refs[m][0] for m in ("S", "P"))

    def permanent(folder):
        return [
            v
            for v in (folder / "system.prm").read_text().splitlines()
            if not v.startswith("polarize ")
        ]

    require(
        digest(s / "system.data") == digest(p / "system.data")
        and permanent(s) == permanent(p)
        and digest(s / "system.table") != digest(p / "system.table"),
        "Changed matched water models",
    )
    return builds, refs


def frames(a, builds, refs):
    if a.sample == cases.PILOT:
        require(not a.proof and not a.origin and a.seed is None, "Warm only")
        controls = {}
        for m, auth in builds.items():
            case = next(
                q
                for q in series.plan(m, "pressure", 36, 4)
                if q["base"] == "warm" and q["probe"] == "base"
            )
            rec, t, x, _ = audit.trial(refs[m], a.archive, case, auth["driver"], auth["native"])
            require(rec == auth["trials"][case["name"]], "Changed warm reference")
            controls[m * 2] = cases.observation(t[0], x[0])
        yield cases.PILOT, refs["S"][2]["warm"], controls
        return
    m = a.sample
    require(a.origin and a.proof and a.seed in water.SEEDS, "Missing trajectory or pilot")
    rec, t, x, _ = results.verify(a.root, a.source, a.archive, ENGINE, m, PINS[m], a.seed)
    path = a.root / "records" / (rec["trial"]["name"] + ".json")
    h = read(path, a.origin)
    require(
        h == dict(rec, arrays=digest(path.with_suffix(".npz"))), "Changed production frames"
    )
    with np.load(path.with_suffix(".npz"), allow_pickle=False) as f:
        np.testing.assert_array_equal(f["complete"], t)
    for step in cases.STEPS:
        frame = x[step // 4096]
        xyz = frame[:, :, 4:7]
        xyz = water.wrap_water(xyz)
        checks.close(t[step // 64, 0], step, 0.0)
        yield f"{m}-{a.seed}-{step}", xyz, {m * 2: cases.observation(t[step // 64], frame)}


def header(root, driver):
    build = c.build(root, ENGINE)
    return dict(
        protocol=cases.SPEC,
        plan=c.PLAN,
        engine=ENGINE,
        program=digest(driver),
        approvals=PINS,
        source=digest(__file__),
        variants=digest(cases.__file__),
        results=digest(results.__file__),
        native=build["fftw"]["native"],
        launcher=build["program"],
    )


def collect(root, work, driver, pooled, pilot, stamps):
    base = read(root / "records/results.json", pooled)
    warm = read(root / "records/terms-warm.json", pilot)
    head = header(root, driver)
    require(
        warm["header"] == head
        and warm["verified"]
        and base["engine"] == ENGINE
        and base["spec"] == c.PLAN
        and base["program"] == head["results"]
        and digest(root / "records/results.npz") == base["arrays"]
        and len(stamps) == len(set(stamps)) == 6,
        "Incorrect parents",
    )
    observed = set()
    groups = {}
    for mode in series.MODES:
        for seed in water.SEEDS:
            i = len(groups)
            tag = f"{mode}-{seed}"
            doc = read(root / f"records/terms-{tag}.json", stamps[i])
            require(
                doc["header"] == head
                and doc["verified"]
                and doc["sample"] == mode
                and doc["seed"] == seed
                and doc["pilot"] == pilot
                and doc["origin"] == base["trials"][i]
                and set(doc["rows"]) == {tag + "-" + str(k) for k in cases.STEPS},
                "Incomplete sample",
            )
            groups[tag] = doc["rows"]
            for slot, row in doc["rows"].items():
                require(
                    set(row["status"]) == set(row["data"]) == set(cases.VARIANTS),
                    "Missing parameter combination",
                )
                for key, token in row["status"].items():
                    folder = work / "pressure" / (slot + "-" + key)
                    state = read(folder / "status.json", token)
                    require(
                        state["engine"] == ENGINE
                        and state["native"] == head["native"]
                        and state["program"] == head["launcher"]
                        and state["approval"] == pilot
                        and state["pass_native"]
                        and not state["exit"]
                        and state["trial"]["steps"] == 0
                        and state["trial"]["name"] == folder.name
                        and all(
                            digest(folder / k) == v
                            for k, v in (state["inputs"] | state["outputs"]).items()
                        ),
                        "Unverified single point",
                    )
                    observed.add(token)
    require(len(observed) == 384, "Repeated or missing points")
    checks = [r["checks"] for group in groups.values() for r in group.values()]
    worst = dict(
        closure=np.max([z["closure"] for z in checks], 0),
        rescore=np.max([v for z in checks for v in z["original"].values()], 0),
    )
    require(
        (worst["closure"] <= cases.CLOSURE).all()
        and (worst["rescore"] <= cases.TOLERANCE).all(),
        "Force, pressure or energy closure failed",
    )
    stats = {}
    for name in aggregate.QUANTITIES:
        seeds = {}
        for seed in water.SEEDS:
            pair = {
                m: aggregate.means(
                    groups[f"{m}-{seed}"], m, name, base["individual"][f"{m}-{seed}"]["all"]
                )
                for m in series.MODES
            }
            seeds[str(seed)] = dict(values=pair, **aggregate.decomposition(pair))
        mean = {
            m: aggregate.average([v["values"][m] for v in seeds.values()]) for m in series.MODES
        }
        result = aggregate.decomposition(mean)
        for k, v in result["contributions"].items():
            np.testing.assert_allclose(
                np.mean([z["contributions"][k] for z in seeds.values()]), v, rtol=0, atol=1e-8
            )
        stats[name] = dict(seeds=seeds, combined=dict(values=mean, **result))
        print(name, result["contributions"])
    target = root / "records/terms.json"
    require(not target.exists(), "Existing analysis")
    print(
        save(
            target,
            dict(
                header=head,
                protocol=cases.SPEC,
                parent=pooled,
                stamps=stamps,
                pilot=pilot,
                worst={k: v.tolist() for k, v in worst.items()},
                terms=digest(aggregate.__file__),
                results=stats,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "work", "driver"):
        p.add_argument(k, type=Path)
    p.add_argument("pooled")
    p.add_argument("pilot")
    p.add_argument("stamps", nargs=6)
    collect(**vars(p.parse_args()))
