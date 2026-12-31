"""Audit fixed periodic snapshots. Only the external native driver can advance time."""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import molpy as mp
import numpy as np
import torch

from extended_box import export, fixtures, reference
from fixed_fit.contract import require
from liquid_check.system import MVV2E
from native_rank import selection
from native_rank.validation import peak
from nonbonded.identity import digest, read, save
from nonbonded.pair_export import MASS
from rank_box import audit, reader
from rank_box.reference import expand, molecular

SERIAL = "bd383267fc82e7df026037a32ad92abcc9671ec74bc4a4672e87b5e4626fc9e7"
MD = ("butane", "ether")
LABELS = {k: f"r{v[1]}-{'P' if v[2] else 'S'}" for k, v in fixtures.SETTINGS.items()}
LIMITS = dict(
    audit.LIMITS,
    constant=1e-7,
    kinetic=1e-8,
    split_energy=1e-5,
    split_force=1e-5,
    difference=1e-5,
)


def headers(source, engine, trial, record, steps):
    src = source / trial / "input"
    work = source / trial / "engine"
    h = read(src / "inference.json", record["input"])
    deck = read(src / "deck.json", h["deck"])
    params = read(src / "parameters.json", deck["parameters"])
    request = read(src / "request.json", h["request"])
    name, mode, motion = trial.split("-")
    require(
        request == fixtures.sample(name, mode, steps=steps, transform=motion), "Unexpected case"
    )
    cfg, items, elements, v = export.decode(request)
    summary = read(work / "summary.json", record["outputs"]["summary.json"])
    require(
        set(record["outputs"]) == {"log.lammps", "frames.dump", "summary.json"}
        and all(digest(work / k) == stamp for k, stamp in record["outputs"].items())
        and set(deck["files"]) == set(export.box.cell.FILES)
        and all(
            digest(work / k) == digest(src / k) == stamp for k, stamp in deck["files"].items()
        )
        and summary["inputs"] == deck["files"]
        and summary["molpy"] == "0.20.1"
        and summary["frames"] == record["frames"]
        and summary["steps"] == steps == deck["steps"]
        and summary["atoms"] == deck["atoms"]
        and engine == SERIAL
        and params["base"] == h["base"] == selection.R1
        and h["settings"] == cfg
        and h["elements"] == elements
        and h["graphs"] == len(items) == 2
        and params["frozen"] == selection.READOUTS[request["short_range"]]
        and params["extension"] == deck["extension"] == h["extension"] == export.SPEC
        and params["interaction"] == h["interaction"]
        and deck["network_calls_per_step"] == h["graph_calls_per_step"] == 0
        and len(params["instances"]) == deck["molecules"] == h["copies"] == 4
        and deck["mesh"] == list(export.box.MESH)
        and digest(src / "charges.tsv") == deck["charges"],
        "Different solver or graph inputs",
    )
    start = np.concatenate([x.reshape(-1, 3) for _, x in items.values()])
    masses = np.array([MASS[z] for row in expand(params).values() for z in row["z"]])
    kinetic = 0.5 * MVV2E * (masses @ np.square(v).sum(1))
    x, f, t, elapsed = reader.frames(work, deck, params)
    np.testing.assert_allclose(x[0], start, atol=1e-10, rtol=0)
    require(
        len(x) == record["frames"]
        and elapsed == record["elapsed"]
        and abs(t[-1, 1] - params["interaction"]["reference_pe"] - record["interaction"])
        < 1e-9,
        "Changed trajectory",
    )
    if steps:
        require(peak(x[-1] - x[0]) > 0.001 and t[0, 5] > 0.0, "Inert trajectory")
    return params, x, f, t, kinetic


def fixed(params, coords):
    result = 0.0
    for item in params["instances"]:
        i = item["start_id"] - 1
        n = len(params["templates"][item["name"]]["q"])
        x = coords[:, i : i + n]
        d = mp.Box(mp.core.Cell.undefined()).pairwise_distances(x, x)
        result = max(result, peak(d - d[0]))
    return result


def analyze(params, x, f, t, kinetic, *, graph=False, difference=True):
    arrays = []
    frozen = params["interaction"]
    offset = np.array(
        [
            sum(v["copies"] * v[k] for v in frozen["templates"].values())
            for k in ("permanent", "radial")
        ]
    )
    probes = {}
    constant = abs(float(offset.sum()) - frozen["reference_pe"])
    work = []
    for j, snapshot in enumerate(x):
        e, g, c = reference.values(params, snapshot, check_graph=graph and not j)
        u, h, original = reference.values(params, snapshot, original=True)
        arrays.append((e, g, u, h))
        for r in (c, original):
            for k in ("radial_pairs", "permanent_pairs"):
                require(
                    r[k] == sum(v["copies"] * v[k] for v in frozen["templates"].values()),
                    "Graph distance disagreement",
                )
            constant = max(constant, peak(offset - np.array([r["permanent"], r["radial"]])))
        work.append(c["nonlocal_work"])
        if not j:
            probes = dict(initial=c, original=original)
    e, g, u, h = map(np.stack, zip(*arrays, strict=True))
    tr, rot = molecular(params, x, f - h)
    alt_tr, alt_rot = molecular(params, x, g - h)
    errors = {
        key: peak(t[:, col] - e[:, k])
        for k, (key, col) in enumerate(
            zip(("permanent", "induction", "short"), (7, 8, 3), strict=True)
        )
    }
    errors.update(
        total=peak(t[:, 1] - e.sum(1)),
        site=peak(f - g),
        net=peak(f.sum(1)),
        translation=peak(tr),
        rotation=peak(rot),
        drift=peak(t[:, 6] - t[0, 6]) / len(params["instances"]),
        rigid=fixed(params, x),
        constant=constant,
        kinetic=abs(float(t[0, 5] - kinetic)),
        axes_energy=peak(e - u),
        axes_force=peak(alt_tr),
        axes_torque=peak(alt_rot),
    )
    if difference:
        errors.update(reference.derivative(params, x[0], e[0], g[0]))
    passed = all(0 <= v < LIMITS[k] for k, v in errors.items())
    return dict(
        passed=passed,
        frames=len(x),
        errors=errors,
        checks=probes,
        work=work,
        offset=offset.tolist(),
    ), dict(thermo=t, f=f, force=g)


def verify(source, stamp, expected, steps, permit, driver):
    doc = read(source / "native.json", stamp)
    require(
        len(stamp) == 64
        and set(doc["cases"]) == expected
        and not doc["failed"]
        and doc["spec"] == export.SPEC
        and doc["driver"] == digest(driver)
        and doc["fixtures"] == digest(Path(fixtures.__file__))
        and doc["export"] == digest(Path(export.__file__))
        and doc["wrapper"] == digest(driver.with_name("run_with_molpy.py"))
        and doc["permit"] == permit
        and doc["steps"] == steps
        and doc["engine"] == SERIAL,
        "Changed native cases or program",
    )
    return doc


def collect(a, ids):
    base = set(itertools.product(fixtures.BASE if not a.permit else MD, fixtures.SETTINGS))
    initial = {f"{n}-{m}-initial" for n, m in base}
    table = [(a.main, ids[0], initial)]
    steps = 128 if a.permit else 0
    if not a.permit:
        shifts = {
            f"{n}-{m}-{op}"
            for n in MD
            for m in fixtures.SETTINGS
            for op in ("translate", "reorder")
        }
        table.append((a.symmetry, ids[1], shifts))
    cases = {}
    symmetry = {n: {} for n in MD}
    failed = []
    for source, stamp, expected in table:
        doc = verify(source, stamp, expected, steps, a.permit, a.driver)
        for key, record in doc["cases"].items():
            name, mode, op = key.split("-")
            params, x, f, t, kinetic = headers(source, doc["engine"], key, record, steps)
            static = not steps and op == "initial"
            out, data = analyze(
                params,
                x,
                f,
                t,
                kinetic,
                graph=static and name == "butane" and mode in ("S2", "P2"),
                difference=static or bool(steps),
            )
            if name in MD:
                label = {"initial": "mix", "translate": "shifted", "reorder": "reordered"}[op]
                symmetry[name][label + "-" + LABELS[mode]] = (data, params)
            out["initial"] = dict(thermo=t[0].tolist(), force=f[0].tolist())
            cases[key] = out
            failures = {k: v for k, v in out["errors"].items() if not 0 <= v < LIMITS[k]}
            if failures:
                failed.append(key)
            print(
                key,
                out["passed"],
                out["frames"],
                round(out["errors"]["total"], 9),
                round(out["errors"]["site"], 9),
                failures,
                flush=True,
            )
    checks = {}
    if not steps:
        for n, d in symmetry.items():
            checks[n] = audit.symmetry(d, tuple(LABELS.values()))
    return cases, failed, checks


def run(a):
    torch.set_num_threads(1)
    is_md = bool(a.permit)
    require(
        len(a.stamps) == (1 if is_md else 2)
        and bool(a.symmetry) != is_md
        and digest(a.root / "evidence/spec.md") == export.SPEC,
        "Missing sources",
    )
    if is_md:
        signed = read(a.root / "evidence/permitted.json", a.permit)
        prior = read(a.root / "records/static.json", signed["static"])
        require(
            signed["passed"]
            and prior["reference"] == digest(Path(reference.__file__))
            and prior["analysis"] == digest(Path(__file__)),
            "Unverified static checks",
        )
    cases, failed, checks = collect(a, a.stamps)
    if is_md:
        for key, record in cases.items():
            expected = prior["cases"][key]["initial"]
            for col in ("thermo", "force"):
                np.testing.assert_allclose(
                    record["initial"][col], expected[col], atol=1e-7, rtol=0
                )
    maxima = {k: max(v["errors"].get(k, 0.0) for v in cases.values()) for k in LIMITS}
    result = dict(
        spec=export.SPEC,
        analysis=digest(Path(__file__)),
        reference=digest(Path(reference.__file__)),
        driver=digest(a.driver),
        fixtures=digest(Path(fixtures.__file__)),
        export=digest(Path(export.__file__)),
        sources=a.stamps,
        permit=a.permit,
        passed=not failed,
        failed=failed,
        cases=cases,
        symmetry=checks,
        maxima=maxima,
    )
    out = a.root / "records" / ("trajectories.json" if is_md else "static.json")
    if out.exists():
        raise FileExistsError(out)
    print(maxima)
    print(save(out, result))
    if failed:
        raise ValueError("Unmatched periodic outputs")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "driver", "main"):
        p.add_argument(k, type=Path)
    p.add_argument("stamps", nargs="+")
    p.add_argument("--symmetry", type=Path)
    p.add_argument("--permit")
    run(p.parse_args())
