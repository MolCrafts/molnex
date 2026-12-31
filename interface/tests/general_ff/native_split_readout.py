"""MolPy + stock LAMMPS checks for separated gas-phase table readouts. No time stepping."""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import native_rerun
import paired_replay
from cluster_transfer import data
from coupled_fit import deck, profiles
from medium_contacts import panel
from native_rank.validation import LIMITS
from nonbonded.identity import digest, read, save
from rank_cluster import validation
from split_readout import assemble, curves, linear, pilot
from split_readout.kernel import checked

DESIGN = "91fa11558e5d6ef3bc3a40b95d532c6313dd33508da6ddf45f04380b4bc72a84"
STATIC = "ed10b81f6de3f6b89ec65f966c247870a121f1c9b0652e17f8af6fb9b45dcb6c"
PROBES = (5, 41)


def profile(root, static, weights, elements):
    options = SimpleNamespace(
        weights=weights, mode="joint", root=root, static=static, release=STATIC, fitted=None
    )
    return profiles.Generator(options, elements)


def observe(folder, row, gen, engine):
    plan = curves.prepare(folder, row, gen)
    text, receipt, sections = paired_replay.engine(engine, folder / "scan", folder / "engine", plan)
    paired_replay.verify(folder / "engine", plan, sections)
    params, x, f, t, en = native_rerun.reload(folder, plan, text)
    checked(
        params["interaction"] == deck.cluster.reference_zero(params)
        and params["paired"] == gen.info
        and not plan["network_calls_per_frame"],
        "Different electrostatic reference or graph access",
    )
    np.testing.assert_allclose(x, row["x"], atol=1e-10, rtol=0)
    n = row["n"]
    co = np.array(next(iter(params["molecules"].values()))["split_coefficients"])
    np.testing.assert_array_equal(co, curves.combine(gen.config, gen.full))
    energy, delta = curves.sample_values(x, n, co)
    raw = t.copy()
    raw[:, 1] -= energy
    raw[:, 3] -= energy
    clean = f - delta
    # The archived renderer's energy and force checks are independent of the
    # added table. Subtract its analytic value and gradient, then require all
    # original single-atom, torque and force tolerances to pass.
    saved = [
        validation.compare(params, x[i : i + 1], clean[i : i + 1], raw[i : i + 1], 0)
        for i in range(3)
    ]
    worst = {name: max(case["maximum"][name] for case in saved) for name in LIMITS}
    force = 0.5 * (f[:, n:].sum(1) - f[:, :n].sum(1))
    return dict(
        engine=receipt,
        sections=sections,
        scan=digest(folder / "scan/scan.json"),
        input=plan["source"],
        maximum=worst,
        prediction=np.column_stack((en, force)).tolist(),
        correction=energy.tolist(),
        profile=gen.config,
        number=row["number"],
        key=row["key"],
        graph=gen.info,
        per_frame=0,
    )


def compare(result, expected):
    error = np.max(abs(np.asarray(result["prediction"]) - expected), axis=0)
    checked(error[0] < 1e-5 and max(error[1:]) < 1e-5, ("Mismatch to packed operator", error))
    return error.tolist()


def sealed(folder, row, gen, proof):
    result = read(folder / "result.json", proof)
    plan = read(folder / "scan/scan.json", result["scan"])
    info = read(folder / "first/inference.json", result["input"])
    layout = read(folder / "first/deck.json", info["deck"])
    params = read(folder / "first/parameters.json", layout["parameters"])
    checked(result["key"] == row["key"], "Changed pose")
    checked(
        result["profile"] == gen.config
        and result["number"] == row["number"]
        and info["pair"] == row["pair"]
        and gen.info == result["graph"] == params["paired"] == info["paired"]
        and info["settings"] == params["settings"]
        and info["mode"] == gen.mode
        and info["profile"] == params["profile"] == "gas16"
        and not any(
            (
                layout["steps"],
                layout["network_calls_per_step"],
                info["graph_calls_per_step"],
                plan["network_calls_per_frame"],
                result["per_frame"],
            )
        )
        and plan["source"] == result["input"]
        and plan["files"] == layout["files"]
        and all(digest(folder / "scan" / p) == h for p, h in plan["files"].items())
        and set(result["maximum"]) == set(LIMITS)
        and all(0 <= v <= LIMITS[key] for key, v in result["maximum"].items()),
        "Unverified native table evidence",
    )
    paired_replay.verify(folder / "engine", plan, result["sections"])
    log = folder / "engine/log.lammps"
    checked(
        result["engine"] == dict(log=digest(log), dump=digest(folder / "engine/frames.dump")),
        "Different engine record",
    )
    _, x, f, _, energy = native_rerun.reload(folder, plan, log.read_text())
    n = row["n"]
    force = 0.5 * (f[:, n:].sum(1) - f[:, :n].sum(1))
    np.testing.assert_allclose(x, row["x"], atol=1e-10, rtol=0)
    np.testing.assert_array_equal(result["prediction"], np.column_stack((energy, force)))
    return result


def smoke(args):
    torch.set_num_threads(1)
    checked(digest(args.binary) == data.ENGINE, "Unexpected engine")
    d = pilot.load(args.root)
    book = assemble.load(args.root, DESIGN)
    loc, yj = pilot.probes(args.probes, d)
    base = linear.baseline(d)
    weights, _ = linear.solve(book["x"][loc], linear.targets(d["target"][loc], yj, base[loc]))
    parts, totals, _ = linear.predict(book["x"], weights, base)
    expected = {"J": parts[:, :, 0], "S": totals[:, :, 0], "P": totals[:, :, 1]}
    doc = panel.inputs(args.contacts)
    pairs = panel.selected(doc, "dev", 320)
    rows = [panel.pair_data(doc, pairs[i][0], i) for i in PROBES]
    elements = sorted(
        {z for r in rows for s in ("left", "right") for z in doc["monomers"][r[s]]["z"]}
    )
    shared = profile(args.root, args.static, args.weights, elements)
    args.work.mkdir(parents=True)
    tag = save(
        args.work / "probe.json",
        dict(
            calibration=assemble.APPROVAL,
            design=DESIGN,
            loc=loc.tolist(),
            weights=weights[:, :3].tolist(),
        ),
    )
    cache = {}
    common = {
        c: curves.Generator(shared, c, weights[:, :3], book, tag, cache) for c in curves.PROFILES
    }
    cases = {}
    for r in rows:
        index = r["number"]
        offset = 7296 + index * 3
        for key, gen in common.items():
            label = f"{key}-{index:04d}"
            f = args.work / label
            print("launch", label, flush=True)
            result = observe(f, r, gen, args.binary)
            target = expected[key][offset : offset + 3]
            difference = compare(result, target)
            proof = save(f / "result.json", result)
            sealed(f, r, gen, proof)
            cases[label] = dict(maximum=difference, record=proof)
            print(label, difference, flush=True)
        for j, s in enumerate(r["molecules"]):
            start, size = d["slices"][offset, 2 * j : 2 * j + 2]
            np.testing.assert_allclose(
                cache[s], book["site"][start : start + size], rtol=0, atol=1e-9
            )
    checked(
        len(shared.cache) == len(cache) == len({s for r in rows for s in r["molecules"]}),
        "Repeated graph passes",
    )
    print(
        save(
            args.work / "report.json",
            dict(
                controls=cases,
                probe=tag,
                profiles=curves.PROFILES,
                graphs=len(shared.cache),
                driver=digest(Path(__file__)),
                source=common["P"].info,
                engine=data.ENGINE,
                passed=True,
            ),
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "probes", "contacts", "static", "weights", "work", "binary"):
        parser.add_argument(name, type=Path)
    smoke(parser.parse_args())
