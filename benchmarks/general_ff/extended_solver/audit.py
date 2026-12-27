"""Independent, per-geometry checks on a sealed native run. Never launches an engine."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from extended_box import audit as prior
from extended_solver import basis
from fixed_fit.contract import require
from nonbonded.identity import digest, read, save
from rank_box import audit as original
from rank_box import reader


def sources(a):
    md = bool(a.permit)
    parent = basis.CONTROL if md else basis.POINT
    records = read(a.previous / "records" / ("trajectories.json" if md else "static.json"), parent)
    targets = basis.permitted(a.root, a.permit, a.driver) if md else None
    expected = basis.schedule(targets)
    run = read(a.dest / "native.json", a.stamp)
    actual = [(r["case"], r["variant"], r["rep"]) for r in run["cases"]]
    require(
        len(a.stamp) == 64
        and run["program"] == basis.program(a.driver)
        and records["analysis"] == digest(Path(prior.__file__))
        and records["passed"]
        and records["reference"] == digest(Path(basis.reference.__file__))
        and records["driver"] == run["program"]["launch"]
        and digest(a.root / "evidence/spec.md") == run["spec"] == basis.SPEC
        and run["permit"] == a.permit
        and run["engine"] == prior.SERIAL
        and actual == expected,
        "Missing cases or changed sources",
    )
    proof = dict(
        spec=basis.SPEC,
        program=run["program"],
        analysis=digest(Path(__file__)),
        engine=run["engine"],
        native=a.stamp,
        cpu=run["cpu"],
        permit=a.permit,
        parent=parent,
        limits=prior.LIMITS,
    )
    return run["cases"], basis.parents(a.source, md), records["cases"], proof


def extract(base, parents, trial, i):
    case = trial["case"]
    variant = trial["variant"]
    record = trial["record"]
    folder = base / f"{i:03}-{case}-{variant}-{trial['rep']}"
    src = folder / "input"
    work = folder / "engine"
    h = read(src / "inference.json", record["input"])
    d = read(src / "deck.json", h["deck"])
    path, old, expected, params, _ = basis.base_values(case, parents[case], variant)
    require(
        expected == d
        and dict(old, deck=h["deck"]) == h
        and d["steps"] == (128 if trial["rep"] else 0)
        and (not d["steps"] or d["save_every"] == 32)
        and set(record["outputs"]) == {"frames.dump", "summary.json", "log.lammps"}
        and all(digest(work / f) == sha for f, sha in record["outputs"].items())
        and all(digest(src / f) == digest(work / f) == sha for f, sha in d["files"].items())
        and all(
            digest(src / f) == digest(path / f)
            for f in ("parameters.json", "charges.tsv", "request.json")
        ),
        "Changed inputs",
    )
    report = read(work / "summary.json")
    require(
        report["inputs"] == d["files"]
        and report["molpy"] == "0.20.1"
        and report["frames"] == record["frames"]
        and report["steps"] == d["steps"]
        and report["atoms"] == d["atoms"],
        "MolPy version or inputs",
    )
    x, f, t, elapsed = reader.frames(work, d, params)
    before, _, _, _ = reader.frames(parents[case][0] / "engine", read(path / "deck.json"), params)
    np.testing.assert_array_equal(before[0], x[0])
    require(
        len(t) == record["frames"] == (5 if trial["rep"] else 1)
        and elapsed == record["elapsed"]
        and elapsed > 0
        and abs(t[-1, 1] - params["interaction"]["reference_pe"] - record["interaction"]) < 1e-9,
        "Incomplete native reference",
    )
    return params, x, f, t


def summary(rows):
    return {k: max(r["errors"].get(k, 0) for r in rows) for k in prior.LIMITS}


def points(base, cases, parents, baseline):
    report = {}
    frames = {}
    for i, trial in enumerate(cases):
        name = trial["case"]
        params, x, f, t = extract(base, parents, trial, i)
        kinetic = baseline[name]["initial"]["thermo"][5]
        result, data = prior.analyze(params, x, f, t, kinetic, difference=name.endswith("-initial"))
        result["initial"] = {"thermo": t[0].tolist(), "force": f[0].tolist()}
        report[name] = result
        frames[name] = data, params
        errors = result["errors"]
        print(
            name, result["passed"], round(errors["total"], 8), round(errors["site"], 8), flush=True
        )
    symmetry = {}
    for case in basis.TARGET:
        k = case.removesuffix("-initial")
        label = prior.LABELS[k.split("-")[1]]
        group = {alt + "-" + label: frames[k + "-" + op] for op, alt in basis.MOTIONS.items()}
        try:
            result = original.symmetry(group, (label,))
            symmetry[k] = dict(passed=True, results=result)
        except ValueError as exc:
            symmetry[k] = dict(passed=False, error=repr(exc))
    accepted = basis.accepted(report, symmetry)
    failed = [k for k, v in report.items() if not v["passed"]]
    return dict(
        cases=report,
        failed=failed,
        symmetry=symmetry,
        accepted=accepted,
        maxima=summary(report.values()),
    )


def pair_summary(by_mode):
    s = by_mode["strict"]
    q = by_mode["quick"]
    cost = np.array([s["ms"], q["ms"]], dtype=float)
    require(
        cost.shape == (2, 3) and np.isfinite(cost).all() and (cost > 0).all(), "Missing timings"
    )
    ratio = cost[0] / cost[1]
    passed = s["passed"] and q["passed"]
    return dict(
        strict_ms=float(np.median(cost[0])),
        quick_ms=float(np.median(cost[1])),
        ratio=ratio.tolist(),
        speedup=float(np.median(ratio)),
        passed=passed,
        qualified=passed and np.median(ratio).item() > 1.0,
    )


def timed(a, cases, parents, baseline):
    priorpoints = read(a.root / "records/points.json", a.permit)
    require(priorpoints["analysis"] == digest(Path(__file__)), "Different validation")
    by_case = {}
    previous = {}
    for i, trial in enumerate(cases):
        case, variant, rep = trial["case"], trial["variant"], trial["rep"]
        ref = baseline[case] if variant == "strict" else priorpoints["cases"][case]
        params, x, f, t = extract(a.dest, parents, trial, i)
        expected = ref["initial"]
        for key, values in (("thermo", t[0]), ("force", f[0])):
            np.testing.assert_allclose(values, expected[key], atol=1e-7, rtol=0)
        row = by_case.setdefault(case, {})
        rec = trial["record"]
        fingerprint = (rec["outputs"]["frames.dump"], rec["input"], rec["interaction"])
        if rep == 1:
            r, _ = prior.analyze(params, x, f, t, expected["thermo"][5])
            r.update(first=i, ms=[], sample=[], hash=rec["outputs"]["frames.dump"])
            row[variant] = r
            previous[case, variant] = t, fingerprint
            if variant == "strict":
                require(
                    parents[case][1]["outputs"]["frames.dump"] == fingerprint[0]
                    and parents[case][1]["input"] == rec["input"],
                    "Original run did not reproduce",
                )
        else:
            control, old = previous[case, variant]
            np.testing.assert_array_equal(t, control)
            require(fingerprint == old, "Changed trajectory")
        current = row[variant]
        require(len(current["ms"]) == rep - 1, "Repeat order")
        current["ms"].append(rec["elapsed"] * 1000 / 128)
        current["sample"].append(i)
    stats = {k: pair_summary(v) for k, v in by_case.items()}
    eligible = [k for k, v in stats.items() if v["qualified"]]
    largest = summary([r["quick"] for r in by_case.values()])
    return dict(cases=by_case, summary=stats, accepted=eligible, maxima=largest)


def run(a):
    torch.set_num_threads(1)
    cases, parents, baseline, proof = sources(a)
    if a.permit:
        result = timed(a, cases, parents, baseline)
    else:
        result = points(a.dest, cases, parents, baseline)
    out = a.root / "records" / ("timings.json" if a.permit else "points.json")
    if out.exists():
        raise FileExistsError(out)
    print(result.get("failed", result.get("summary")))
    print("accepted", result["accepted"])
    print("maxima", result["maxima"])
    print(save(out, dict(proof, **result)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "previous", "source", "driver", "dest"):
        p.add_argument(k, type=Path)
    p.add_argument("stamp")
    p.add_argument("--permit")
    run(p.parse_args())
