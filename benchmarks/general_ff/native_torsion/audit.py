"""Validate flexible native output at the recorded coordinates. No stepping takes place here."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from fixed_fit.contract import require
from native_flexible import audit as prior
from native_flexible import reference as flex
from native_rank import selection
from native_rank.validation import peak
from native_torsion import contract, export, fixtures, reader, reference, topology
from nonbonded.identity import digest, read, save


def verify(a):
    control = contract.verify(a.root, a.permit, a.driver) if a.permit else None
    expected = contract.plan(control["selected"] if control else None)
    if control:
        require(
            control["analysis"] == digest(Path(__file__))
            and control["reader"] == digest(reader.__file__)
            and control["prior"] == digest(prior.__file__),
            "Changed single-point analysis",
        )
    require(
        len(a.trials) == len(a.hashes) == (1 if control else 2)
        and digest(a.root / "evidence/spec.md") == export.SPEC,
        "Unexpected trials",
    )
    result = {}
    for folder, stamp in zip(a.trials, a.hashes, strict=True):
        run = read(folder / "native.json", stamp)
        require(
            len(stamp) == 64
            and run["program"] == contract.sources(a.driver)
            and run["spec"] == export.SPEC
            and run["permit"] == a.permit
            and run["gaff2"] == fixtures.stars.GAFF2
            and run["engine"] == contract.SERIAL
            and not set(result).intersection(run["cases"]),
            "Incomplete or unverified native runs",
        )
        for label, rec in run["cases"].items():
            result[label] = (folder / label, rec)
    require(set(result) == set(expected), "Incomplete batch")
    return result, control


def extract(label, path, receipt):
    src = path / "input"
    engine = path / "engine"
    h = read(src / "inference.json", receipt["input"])
    d = read(src / "deck.json", h["deck"])
    p = read(src / "parameters.json", d["parameters"])
    req = read(src / "request.json", h["request"])
    match, quick = contract.sample(label)
    cfg, items, elements, terms, v = topology.decode(req)
    require(
        req == match
        and p["harmonic"] == terms
        and d["scale14"] == req["scale14"] == h["scale14"] == p["scale14"]
        and d["dihedrals"] == sum(len(terms[t["name"]]["dihedrals"]) for t in p["instances"])
        and d["curves"]
        == d["atom_types"] * (d["atom_types"] + 1) // (2 if "-omit-" in label else 1)
        and d.get("curve_test", 0.0) < 1.0e-10
        and p["molecule_model"] == "flexible"
        and d["extension"] == h["extension"] == p["extension"] == export.SPEC
        and h["graphs"] == len(items)
        and h["copies"] == len(p["instances"]) == d["molecules"] == 4
        and d["atoms"] == len(v)
        and d["mesh"] == ([36, 7] if quick else [64, 8])
        and h["settings"] == cfg
        and h["elements"] == elements
        and h["base"] == p["base"] == selection.R1
        and p["frozen"] == selection.READOUTS[req["short_range"]]
        and p["polarization"] == req["polarization"]
        and p["permanent_rank"] == req["permanent_rank"]
        and p["penetration"]
        and h["graph_calls_per_step"] == d["network_calls_per_step"] == 0
        and digest(src / "charges.tsv") == d["charges"]
        and d["steps"] == req["steps"]
        and d["timestep_fs"] == req["timestep_fs"]
        and d["save_every"] == req["save_every"]
        and set(d["files"]) == set(export.base.box.cell.FILES)
        and all(digest(src / f) == digest(engine / f) == q for f, q in d["files"].items())
        and set(receipt["outputs"]) == {"log.lammps", "frames.dump", "summary.json"}
        and all(digest(engine / f) == q for f, q in receipt["outputs"].items()),
        "Different template or files",
    )
    summary = read(engine / "summary.json")
    x, f, t, elapsed = reader.frames(engine, d, p)
    start = np.concatenate([c.reshape(-1, 3) for _, c in items.values()])
    np.testing.assert_allclose(x[0], start, atol=1e-10, rtol=0)
    require(
        len(t) == summary["frames"] == receipt["frames"]
        and summary["molpy"] == "0.20.1"
        and summary["inputs"] == d["files"]
        and summary["steps"] == d["steps"]
        and summary["atoms"] == d["atoms"]
        and elapsed > 0,
        "Unknown execution",
    )
    if d["steps"]:
        require(peak(x[0] - x[-1]) > 1e-3 and t[0, 5] > 0 and len(t) == 9, "Inert trajectory")
    return p, x, f, t, v, elapsed


def analyze(p, x, f, t, v, elapsed):
    values = [reference.values(p, c) for c in x]
    energies, forces, checks, corrections, geometries = zip(*values, strict=True)
    e, g = np.stack(energies), np.stack(forces)
    r, theta, phi = [np.stack(k) for k in zip(*geometries, strict=True)]
    tr, rot = reference.reference.molecular(p, x, f - g)
    mu, quad = flex.axes_error(p, x)
    cols = [7, 8, 3, 9, 10, 11]
    errors = {
        k: peak(e[:, i] - t[:, col])
        for i, (k, col) in enumerate(
            zip(("permanent", "induction", "short", "bond", "angle", "dihedral"), cols, strict=True)
        )
    }
    errors.update(
        bonded=peak(e[:, 3:].sum(1) - t[:, 4]),
        total=peak(e.sum(1) - t[:, 1]),
        site=peak(f - g),
        translation=peak(tr),
        rotation=peak(rot),
        net=peak(f.sum(1)),
        axis_mu=float(mu),
        axis_theta=float(quad),
        kinetic=peak(flex.kinetic(p, v) - t[0, 5]),
        drift=peak(t[:, 6] - t[0, 6]) / len(p["instances"]),
    )
    errors.update(reference.derivative(p, x[0], e[0], g[0]))
    dr = peak(r - r[0])
    da = peak(np.rad2deg(theta - theta[0]))
    dp = peak(np.rad2deg(np.angle(np.exp(1j * (phi - phi[0])))))
    failures = [k for k, limit in contract.LIMITS.items() if not 0 <= errors[k] < limit]
    if len(x) > 1 and (dr <= 1e-4 or da <= 0.01 or dp <= 0.01):
        failures.append("no_internal_motion")
    row = dict(
        passed=not failures,
        failed=failures,
        errors=errors,
        frames=len(t),
        elapsed=elapsed,
        bond_change_A=dr,
        angle_change_deg=da,
        proper_change_deg=dp,
        checks=checks,
        direct_unscaled=np.stack(corrections).tolist(),
        thermo=t.tolist(),
        dihedrals=np.rad2deg(phi).tolist(),
        initial=dict(thermo=t[0].tolist(), force=f[0].tolist()),
    )
    return row, dict(t=t, f=f, g=g, primary=corrections[0])


def contrast(a, omitted):
    # Actual AMOEBA multipoles and radial spline terms are reported independently.
    m, c, w = a["primary"][0]
    delta = a["t"][0] - omitted["t"][0]
    expected = np.zeros_like(delta)
    expected[2] = expected[7] = m * (5.0 / 6.0)
    expected[3] = c * (5.0 / 6.0) + w * 0.5
    expected[1] = expected[6] = expected[2] + expected[3]
    force = peak((a["f"] - omitted["f"]) - (a["g"] - omitted["g"]))
    return dict(
        energy=peak(delta - expected),
        site=force,
        native=delta[[7, 3, 1]].tolist(),
        projected=expected[[7, 3, 1]].tolist(),
        force_change=peak(a["f"] - omitted["f"]),
    )


def symmetry(data):
    out = {}
    for name, mode in contract.TAGS:
        for kind in contract.VARIANTS:
            prefix = f"{name}-{mode}-"
            a, b = [data[prefix + m + "-" + kind] for m in ("start", "shift")]
            energy = peak(a["t"] - b["t"])
            site = peak(a["f"] - b["f"])
            ref = peak(a["g"] - b["g"])
            extra = contrast(a, data[prefix + "omit-" + kind]) if mode == "P2" else None
            agree = not extra or (
                extra["site"] < 1.0e-3
                and extra["energy"] < 4.0e-4
                and extra["force_change"] > 1.0e-4
            )
            out[prefix + kind] = dict(
                energy=energy,
                site=site,
                reference=ref,
                scale14=extra,
                contrast=extra["energy"] if extra else 0.0,
                passed=energy < 4.0e-4 and site < 1.0e-3 and ref < 1.0e-7 and agree,
            )
    return out


def run(a):
    torch.set_num_threads(1)
    sources, control = verify(a)
    results = {}
    arrays = {}
    for k, (path, rec) in sources.items():
        row, data = analyze(*extract(k, path, rec))
        if control:
            point = control["cases"][k.rsplit("-", 1)[0]]
            for field in ("thermo", "force"):
                np.testing.assert_allclose(
                    row["initial"][field], point["initial"][field], atol=1e-7, rtol=0
                )
        results[k] = row
        arrays[k] = data
        print(
            k,
            row["passed"],
            row["failed"],
            format(row["errors"]["total"], ".4g"),
            format(row["errors"]["site"], ".4g"),
            format(row["errors"]["drift"], ".4g"),
            flush=True,
        )
    if control:
        checks = prior.refinement(results)
        failed = [k for k, v in checks.items() if not v["passed"]]
        failed.extend(k for k, r in results.items() if not r["passed"])
        report = dict(refinement=checks, failed=failed, selected=control["selected"])
    else:
        checks = symmetry(arrays)
        report = dict(
            symmetry=checks,
            selected=contract.select(results, checks),
            failed=[k for k, v in results.items() if not v["passed"]],
        )
    maxima = {k: max(v["errors"][k] for v in results.values()) for k in contract.LIMITS}
    report.update(
        maxima=maxima,
        limits=contract.LIMITS,
        engine=contract.SERIAL,
        spec=export.SPEC,
        analysis=digest(Path(__file__)),
        gaff2=fixtures.stars.GAFF2,
        program=contract.sources(a.driver),
        permit=a.permit,
        sources=a.hashes,
        reader=digest(reader.__file__),
        prior=digest(prior.__file__),
        cases=results,
    )
    file = a.root / "records" / ("trajectories.json" if control else "points.json")
    if file.exists():
        raise FileExistsError(file)
    print("failed", report["failed"])
    print("selected", report["selected"])
    print(maxima)
    print(save(file, report))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("driver", type=Path)
    p.add_argument("trials", nargs="+", type=Path)
    p.add_argument("--hashes", nargs="+", required=True)
    p.add_argument("--permit")
    run(p.parse_args())
