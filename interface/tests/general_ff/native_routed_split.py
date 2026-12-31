"""Verify that dropping columns, disabled heads and files preserves the three native controls."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch

import native_split_readout as runner
from medium_contacts import panel
from native_rank import export as ranks
from native_sections import tables
from nonbonded.identity import digest, read, save
from split_readout import assemble, curves, linear, pilot, predict, routed
from split_readout.kernel import checked

DRIVER = "1ead33ac4fef9b387a2a1b2356b93d7c2f12c281405fca22dbfe7230d6a3281a"
EMIT = "ffdd7c320969cef3f0613413cab1142a6890bf7398de449d43c688a2c0f27e52"
CURVE = "8bee2c76cf0fc2a0b7f488b5d4220967d06dba50f3b3f566084e2061c87a558b"
RENDER = "9f0dfa339f98f7421681a04284879c605677bbaabe5163ad6038c51c157813c9"


def signature():
    checked(
        digest(Path(curves.pair_export.__file__)) == EMIT
        and digest(Path(curves.deck.__file__)) == RENDER
        and digest(Path(curves.__file__)) == CURVE
        and digest(Path(runner.__file__)) == DRIVER,
        "Native generators changed",
    )
    return dict(
        route=digest(Path(routed.__file__)),
        driver=digest(Path(__file__)),
        dense=DRIVER,
        deck=RENDER,
        curves=CURVE,
        emitter=EMIT,
        reference=predict.CHECKS,
        binary=runner.data.ENGINE,
    )


def equivalent(a, b):
    if isinstance(a, dict):
        checked(isinstance(b, dict) and set(a) == set(b), "Different fields")
        return max((equivalent(v, b[key]) for key, v in a.items()), default=0.0)
    if isinstance(a, list):
        checked(isinstance(b, list) and len(a) == len(b), "Different table shape")
        return max((equivalent(v, w) for v, w in zip(a, b, strict=True)), default=0.0)
    if isinstance(a, float) and isinstance(b, float):
        checked(
            math.isfinite(a) and math.isfinite(b) and abs(a - b) < 1.0e-10,
            "Numerical site parameters changed",
        )
        return abs(a - b)
    checked(type(a) is type(b) and a == b, "Topology or labels changed")
    return 0.0


def prm_params(path):
    def number(token):
        try:
            val = float(token)
        except ValueError:
            return token
        return token if token.lstrip("+-").isdigit() else val

    return [[number(token) for token in line.split()] for line in path.read_text().splitlines()]


def inspect_deck(folder, params):
    # Curve labels depend on exact floating-point deduplication. Verify every
    # occurrence against the site rows before comparing the actual assignments.
    root = folder / "scan"
    by_name = tables.read_tables(root / "system.table")
    curves_by_name = set(by_name.names)
    mol = params["molecules"]
    left, right = ranks.radial(mol).values()
    delta = np.asarray(left["split_coefficients"])
    a, b = len(left["z"]), len(right["z"])
    canonical = []
    visited = {}
    assignments = set()
    zeros = 0
    worst = 0.0
    for line in (root / "system.in").read_text().splitlines():
        if line.startswith("variable isolated equal "):
            zeros += 1
            checked(
                float(line.split()[3]) == params["interaction"]["reference_pe"],
                "Different energy origin",
            )
            canonical.append("variable isolated equal")
        elif line.startswith("pair_coeff ") and " table " in line:
            _, sx, sy, style, name, tag = line.split()
            i, j = int(sx) - 1, int(sy) - 1 - a
            checked(
                0 <= i < a
                and 0 <= j < b
                and (i, j) not in assignments
                and style == "table"
                and name == "system.table"
                and tag in curves_by_name,
                "Incorrect assignment",
            )
            assignments.add((i, j))
            u, v = (left, i), (right, j)
            x = np.r_[curves.finite.pair(u, v), delta[i, j]]
            y = curves.finite.pair(v, u)
            signature = np.r_[x, y]
            if tag in visited:
                np.testing.assert_array_equal(signature, visited[tag])
            else:
                visited[tag] = signature
                curve = by_name[tag]
                r, e, f = curve.distances, curve.energies, curve.forces
                checked(
                    r[0] == curves.finite.INNER
                    and r[-1] == 19.0
                    and np.all(np.diff(r) > 0)
                    and len(curve.inconsistent) == 0,
                    "Curve knots changed",
                )
                expected = curves.adjusted(
                    r, x, y, curves.finite.ELECTRIC, taper=16.0, cut=19.0
                )
                err = float(np.max(abs(np.array(expected) - np.array([e, f]))))
                checked(err < 1.0e-9, "Table columns differ from their coefficients")
                worst = max(worst, err)
            canonical.append(f"pair_coeff {sx} {sy} table system.table")
        else:
            canonical.append(line)
    checked(
        zeros == 1 and len(assignments) == a * b and set(visited) == curves_by_name,
        "Missing or extra curve",
    )
    return canonical, dict(curves=len(visited), pairs=len(assignments), error=worst)


def parity(old, new):
    for filename in ("system.key", "system.data", "poses.dump"):
        checked(
            digest(old / "scan" / filename) == digest(new / "scan" / filename),
            ("Non-table input changed", filename),
        )
    a, b = [read(f / "first/parameters.json") for f in (old, new)]
    peak = equivalent(a["molecules"], b["molecules"])
    zero = equivalent(a["interaction"], b["interaction"])
    prm = equivalent(*(prm_params(folder / "scan/system.prm") for folder in (old, new)))
    before, info = inspect_deck(old, a)
    after, check = inspect_deck(new, b)
    checked(before == after, "Commands or terminal atom-pair mapping changed")
    return dict(peak=peak, origin=zero, tinker=prm, dense=info, routed=check)


def run(root, probes, contacts, weights, work, previous, binary):
    torch.set_num_threads(1)
    checked(digest(binary) == runner.data.ENGINE, "Different engine")
    evidence = read(previous / "report.json", predict.CHECKS)
    checked(evidence["passed"] and evidence["driver"] == DRIVER, "Different controls")
    d = pilot.load(root)
    book = assemble.load(root, runner.DESIGN)
    loc, j = pilot.probes(probes, d)
    w, _ = linear.solve(
        book["x"][loc], linear.targets(d["target"][loc], j, linear.baseline(d)[loc])
    )
    patch = read(previous / "probe.json", evidence["probe"])
    np.testing.assert_array_equal(w[:, :3], patch["weights"])
    doc = panel.inputs(contacts)
    pairs = panel.selected(doc, "dev", 320)
    work.mkdir(parents=True)
    status = {}
    for index in runner.PROBES:
        r = panel.pair_data(doc, pairs[index][0], index)
        elements = sorted({z for p in ("left", "right") for z in doc["monomers"][r[p]]["z"]})
        for key in curves.PROFILES:
            label = f"{key}-{index:04d}"
            print("start", label, elements, flush=True)
            f = work / label
            raw = read(previous / label / "result.json", evidence["controls"][label]["record"])
            graphs = routed.Graphs(weights, elements, [key])
            checked(
                ("60A/manifest.json" in graphs.files) == (key != "J")
                and len(graphs.matrices) == int(key != "J"),
                "Unexpected short-range assignment",
            )
            small = routed.select(w[:, :3], book, elements, key)
            gen = routed.Routed(graphs, key, small, evidence["probe"])
            result = runner.observe(f, r, gen, binary)
            score = runner.compare(result, np.asarray(raw["prediction"]))
            checked(
                len(graphs.cache) == len(set(r["molecules"])), "Repeated isolated graph call"
            )
            token = save(f / "result.json", result)
            runner.sealed(f, r, gen, token)
            diagnostics = parity(previous / label, f)
            maximum = diagnostics["peak"]
            status[label] = dict(
                proof=token,
                elements=elements,
                files=sorted(graphs.files),
                counts=gen.info["parameters"],
                delta=score,
                pair_error=maximum,
                equivalence=diagnostics,
                graphs=len(graphs.cache),
            )
            print(label, gen.info["parameters"]["coefficients"], maximum, score, flush=True)
    print(save(work / "report.json", dict(signature=signature(), passed=True, controls=status)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "probes", "contacts", "weights", "work", "previous", "binary"):
        p.add_argument(key, type=Path)
    run(**vars(p.parse_args()))
