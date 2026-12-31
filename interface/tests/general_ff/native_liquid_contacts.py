"""Rigid water cluster interaction controls. Keep only measurements, never trajectories."""

from __future__ import annotations

import argparse
import itertools
import re
import subprocess
import tempfile
from pathlib import Path

import molpy as mp
import numpy as np

from field_response.common import digest, read, require, save
from liquid_response import calibration, radial
from native_tables import frames

GEOMETRY = "1c3a048beede51f4f31596b8c470747443d3a9a60f3a1c41450316f6aeb9d1ed"
RESULTS = "6b2620e140cf62e0757e8d664a407ee776dd4588f1d1626ef9f104346bbf6502"
STOCK = "404aa95a56f27f2a9a862a7ba17cf555828dc0b35d2525eb11f24b0d2bc742ca"
PROJECTION = "c6a9e25f8bb9b52e7cf14c21d0d43a35c29cfb6c7244b0c09fc5f08034a949e3"
KCAL = 627.5094740631
COMBOS = ((0, 1), (1, 2), (2, 0))


def reference(root):
    rows = read(root / "records/geometry.json", GEOMETRY)["rows"]
    results = read(root / "records/results.json", RESULTS)
    labels = read(root / "records/electronic-probe.json", results["pilot"])["proofs"]
    for i, h in enumerate(results["pieces"]):
        piece = read(root / f"records/part-{i}-8.json", h)
        labels.update(piece["proofs"])
    xyz = []
    ref = []
    require(len(rows) == 96 == len(labels), "Incomplete trimer series")
    for r in rows:
        name = r["key"]
        q = read(root / "qm" / (name + ".json"), labels[name])
        require(q["xyz"] == r["xyz"] and q["key"] == name, "Geometry")
        data = q["counterpoise"]
        for k, t in data.items():
            require(
                t["converged"] and t["electrons"] == 10 * len(k) and t["charge_error"] < 1e-6,
                "Bad SCF",
            )
        e = {k: t["energy"] for k, t in data.items()}
        pair = [KCAL * (e[k] - e[k[0]] - e[k[1]]) for k in ("ab", "bc", "ca")]
        trimer = KCAL * (e["abc"] - e["a"] - e["b"] - e["c"])
        require(abs(trimer - sum(pair) - q["full"]) < 1e-7, "CP subsets")
        xyz.append(r["xyz"])
        ref.append([*pair, trimer, q["full"]])
    return np.asarray(xyz), np.asarray(ref), np.array([r["source"] for r in rows])


def des(data):
    from bonded_profiles import pairs

    spec = read(data / "des.json", pairs.PANEL["des"])
    require(digest(data / "des.npz") == spec["arrays"], "Changed water panel")
    offset = 0
    match = []
    with np.load(data / "des.npz", allow_pickle=False) as a:
        x = a["coords"]
        y = a["total"]
    for r in spec["groups"]:
        groups = [spec["catalog"][r[k]]["z"] for k in ("left", "right")]
        count = r["n"] * sum(map(len, groups))
        if groups == [[8, 1, 1], [8, 1, 1]]:
            match.append(
                (
                    x[offset : offset + count].reshape(r["n"], 2, 3, 3),
                    y[r["start"] : r["start"] + r["n"]],
                )
            )
        offset += count
    require(len(match) == 1 and len(match[0][0]) == 4869 and offset == len(x), "Water subset")
    return match[0]


def atoms(x, q):
    n = len(x)
    if x.shape != (n, 3, 3) or len(q) != 3:
        raise ValueError("Expected O,H,H sites per water")
    oxygen = 3 * np.arange(n)
    return frames.isolated(
        x.reshape(-1, 3),
        np.repeat(np.arange(1, n + 1), 3),
        np.tile([1, 2, 2], n),
        np.tile(q, n),
        [15.999, 1.008],
        50.0,
        bonds=[(o, o + i) for o in oxygen for i in (1, 2)],
        tinker=np.tile([1, 2, 3], n),
    )


def zero(binary, dest, x, folder, table, mode):
    param = read(folder / "parameters.json")
    row = param["templates"]["water"]
    (dest / "system.data").write_text(atoms(x[0], row["q"]))
    (dest / "system.table").write_text(table)
    (dest / "system.prm").write_bytes((folder / "system.prm").read_bytes())
    (dest / "system.key").write_text(
        "cutoff 24\ntaper 22\n"
        + ("polarization MUTUAL\npolar-iter 250\npolar-eps 1e-10\n" if mode == "P" else "")
    )
    base = (
        (folder / "rigid.in")
        .read_text()
        .split("timestep ")[0]
        .replace("boundary p p p", "boundary f f f")
    )
    lines = [
        base,
        "fix observe all nve",
        "thermo 1",
        "thermo_style custom step pe c_parts[4] c_parts[5]",
        "thermo_modify norm no lost error format float %.17g",
    ]
    for sample in x:
        for j, r in enumerate(sample.reshape(-1, 3), 1):
            lines.append(mp.io.lammps.LammpsAtomSet(j).position(r.tolist()))
        lines.extend(
            ["run 0 post no", 'print "OBS $(pe:%.17g) $(c_parts[4]:%.17g) $(c_parts[5]:%.17g)"']
        )
    (dest / "in.water").write_text("\n".join(lines) + "\n")
    p = subprocess.run(
        [binary, "-in", "in.water", "-log", "none"],
        text=True,
        capture_output=True,
        cwd=dest,
        check=False,
        timeout=360,
    )
    errors = [
        line
        for line in (p.stdout + p.stderr).splitlines()
        if "ERROR" in line or "WARNING" in line
    ]
    require(
        p.returncode == 0 and not errors and not p.stderr,
        str(errors[:2]) + " " + p.stdout[-400:],
    )
    v = np.array(
        [[float(s) for s in row.split()] for row in re.findall(r"^OBS (.+)$", p.stdout, re.M)]
    )
    require(v.shape == (len(x), 3) and np.isfinite(v).all(), "Missing native values")
    return v


def radial_energy(x, config):
    template = config["templates"]["water"]
    total = np.zeros(len(x))
    change = np.zeros(len(x))
    for a, b in itertools.combinations(range(x.shape[1]), 2):
        for i, j in itertools.product(range(3), repeat=2):
            left, right = (template, i), (template, j)
            r = np.linalg.norm(x[:, a, i] - x[:, b, j], axis=1)
            require(np.min(r) > 0.45 and np.max(r) < 22, "Outside gas range")
            total += radial.pair_value(
                r, radial.pair(left, right), radial.pair(right, left), config["electric"]
            )[0]
            if not i and not j:
                change += radial.TAIL.values(r)[0]
    return total, change


def engine(a, mode, x, first=False):
    folder = calibration.inputs(a.parent, mode)
    params = read(a.root / "records/projection.json", PROJECTION)["models"][mode]
    before = (folder / "system.table").read_text()
    trial = a.root / f"records/{mode}-trial.table"
    require(digest(trial) == params["table"] and digest(a.engine) == STOCK, "Changed trial")
    x = x - x.mean(axis=(1, 2), keepdims=True)
    u, correction = radial_energy(x, read(folder / "parameters.json"))
    correction *= params["strength"]
    with tempfile.TemporaryDirectory(prefix="water-") as d:
        base = zero(a.engine, Path(d), x, folder, before, mode)
        impact = zero(a.engine, Path(d), x, folder, trial.read_text(), mode)
    diff = dict(
        radial=float(np.max(abs(base[:, 0] - base[:, 1:].sum(1) - u))),
        correction=float(np.max(abs(impact[:, 0] - base[:, 0] - correction))),
        invariant=float(np.max(abs(impact[:, 1:] - base[:, 1:]))),
    )
    require(
        diff["radial"] < 5e-5 and diff["correction"] < 2e-6 and diff["invariant"] < 1e-8,
        str(diff),
    )
    if first:
        print(mode, diff, flush=True)
    return np.stack((base[:, 0], impact[:, 0]), axis=1), diff


def stats(residual):
    r = residual.reshape(-1, 2)
    return dict(
        count=len(r),
        mae=np.mean(abs(r), axis=0).tolist(),
        rmse=np.sqrt(np.mean(r * r, axis=0)).tolist(),
        bias=np.mean(r, axis=0).tolist(),
        worst=abs(r).max(0).tolist(),
    )


def run(a):
    x, y, s = reference(a.control)
    book = dict(
        geometry=GEOMETRY,
        labels=RESULTS,
        model=PROJECTION,
        engine=STOCK,
        program=digest(__file__),
        methods=["parent", "trial"],
        units="kcal/mol",
        modes={},
    )
    for mode in ("S", "P"):
        test, err = engine(a, mode, x[:1], True)
        e, diff = engine(a, mode, x)
        np.testing.assert_allclose(test, e[:1], rtol=0, atol=1e-8)
        pairs = x[:, np.asarray(COMBOS)].reshape(-1, 2, 3, 3)
        v, delta = engine(a, mode, pairs, True)
        v = v.reshape(-1, 3, 2)
        three = e - v.sum(1)
        require(abs(three[:, 0] - three[:, 1]).max() < 3e-6, "Three-body term changed")
        if mode == "S":
            require(abs(three).max() < 1e-6, "Static nonadditivity")
        report = dict(
            num_native=(1 + len(e) + 3 * len(v)) * 2, triples={}, errors=[diff, delta]
        )
        for k, idx in (("all", np.ones(len(x), bool)), ("S", s == "S"), ("P", s == "P")):
            report["triples"][k] = dict(
                pairs=stats(v[idx] - y[idx, :3, None]),
                total=stats(e[idx] - y[idx, 3, None]),
                nonadditive=stats(three[idx] - y[idx, 4, None]),
            )
        print(mode, report["triples"]["all"], flush=True)
        if a.des:
            z, truth = des(a.des)
            arr = []
            for start in range(0, len(z), 256):
                block, check = engine(a, mode, z[start : start + 256])
                arr.append(block)
                report["errors"].append(check)
            r = np.concatenate(arr) - truth[:, None]
            report["num_native"] += 2 * len(r)
            report["des"] = dict(
                all=stats(r), low=stats(r[truth <= 5]), attractive=stats(r[truth <= 0])
            )
            print(mode, report["des"], flush=True)
        book["modes"][mode] = report
    print(save(a.root / "records" / ("gas.json" if a.des else "clusters.json"), book))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "parent", "control", "engine"):
        p.add_argument(k, type=Path)
    p.add_argument("--des", type=Path)
    run(p.parse_args())
