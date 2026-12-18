"""Verify isolated intermolecular LJ continuation in temporary native tables."""

from __future__ import annotations

import argparse
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np

import native_bonded_profiles as test
from bonded_profiles import contacts, inner_wall, render, repulsion, tabulate, vdw, wall_fit
from field_response.common import digest, read, require, save
from native_tables.frames import isolated

N = 16385
LO = 0.45
HI = 10.0


def peak(a):
    return float(np.max(abs(a)))


def vector(group):
    return np.array([t[0] for m in group for t in m])


def move(groups, x):
    flat = iter(x.tolist())
    return [[(next(flat), *t[1:]) for t in m] for m in groups]


def measure(groups, options):
    result = contacts.compute(groups, options)
    return result["interaction_kcal"], np.array(result["forces_kcal_per_A"])


def check(groups, options):
    x = vector(groups)
    e, f = measure(groups, options)
    rng = np.random.default_rng(147)
    q = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    transformed = move(groups, x @ q + [1.02, -0.43, 0.67])
    y, z = measure([m[::-1] for m in transformed[::-1]], options)
    scale = 1 + peak(f)
    errors = [
        abs(e - y) / (1 + abs(e)),
        peak(z[::-1] - f @ q) / scale,
        peak(f.sum(0)) / scale,
        peak(np.cross(x - x.mean(0), f).sum(0)) / scale,
    ]
    for direction in np.eye(x.size).reshape((-1, *x.shape)):
        eps = 1.0e-5
        left, right = (
            measure(move(groups, x + h * direction), options)[0] for h in (-eps, eps)
        )
        errors.append(abs((left - right) / (2 * eps) - (f * direction).sum()) / scale)
    require(max(errors) < 2e-7, ("Work or covariance", max(errors)))
    return max(errors)


def native(lmp, groups, settings):
    table = []
    types = {}
    ids, kinds, charges = [], [], []
    add = render.line
    for j, m in enumerate(groups, 1):
        for _, z, charge, s, e in m:
            kinds.append(types.setdefault((z, s, e), len(types) + 1))
            ids.append(j)
            charges.append(charge)
    data = isolated(vector(groups), ids, kinds, charges, np.ones(len(types)), 15.0)
    commands = [
        "units real",
        "atom_style full",
        "boundary f f f",
        "read_data system.data",
        add("pair_style hybrid/overlay coul/cut", HI, "table spline", N),
        add("pair_coeff * * coul/cut"),
    ]
    for (a, i), (b, j) in combinations_with_replacement(types.items(), 2):
        sigma = (a[1] + b[1]) / 2
        epsilon = np.sqrt(a[2] * b[2])
        kind = int(a[0] == 1) + int(b[0] == 1)
        # Put the analytic LJ inflection midway between neighboring input knots.
        # The outward force has an extremum there. Check every tabulated secant.
        q = (sigma * (26 / 7) ** (1 / 6) - LO) / (HI - LO)
        count = next(n for n in range(N, N + 4096) if 0.43 < ((n - 1) * q) % 1 < 0.57)
        radius = np.linspace(LO, HI, count)
        v, g = repulsion.evaluate(radius, sigma, epsilon, np.full(count, kind, int), settings)
        sec = -np.diff(v) / np.diff(radius)
        require(np.all((sec[:-1] - g[1:-1]) * (sec[1:] - g[1:-1]) <= 0), "Inconsistent table")
        name = f"PAIR{i}_{j}"
        table.extend([name, add("N", count, "R", LO, HI), ""])
        table.extend(
            f"{k} {r:.16g} {u:.16g} {w:.16g}"
            for k, (r, u, w) in enumerate(zip(radius, v, g, strict=True), 1)
        )
        table.append("")
        commands.append(add("pair_coeff", i, j, "table pair.table", name))
    commands += [
        "neighbor 1.0 nsq",
        "neigh_modify exclude molecule/intra all",
        "fix integrate all nve",
        "thermo 1",
        "thermo_style custom step pe ebond eangle edihed eimp evdwl ecoul ke etotal temp",
        "thermo_modify norm no format float %.17g lost error",
        "run 0",
        "write_dump all custom forces.dat id fx fy fz modify sort id "
        'format line "%d %.17g %.17g %.17g"',
    ]
    files = {
        "system.in": "\n".join(commands) + "\n",
        "system.data": data,
        "pair.table": "\n".join(table) + "\n",
    }
    out, force = test.engine(lmp, files, 0)
    e, f = measure(groups, settings)
    de = abs(out[0, 1] - e)
    df = peak(force - f)
    rel_f = df / (1 + peak(f))
    rel_e = de / (1 + abs(e))
    require(max(rel_f, rel_e) < 2.0e-6, ("Native interpolation", de, df, rel_e, rel_f))
    return [float(de), df, float(rel_e), rel_f]


def dimer(table, name, d):
    if name == "methane":
        x = np.vstack(
            (
                np.zeros(3),
                np.array(
                    [[1.0, 1.0, 1.0], [-1.0, -1.0, 1.0], [-1.0, 1.0, -1.0], [1.0, -1.0, -1.0]]
                )
                * 1.09
                / np.sqrt(3),
            )
        )
    else:
        x = np.array([[0.0, 0.0, 0.0], [0.957, 0.0, 0.0], [-0.239, 0.927, 0.0]])
    z = table["templates"][name]["z"]

    def pose(v):
        return dict(
            template=name,
            atoms=[
                [i + 1, zi, *r] for i, (zi, r) in enumerate(zip(z, v.tolist(), strict=True))
            ],
        )

    return contacts.atoms(table, dict(instances=[pose(x), pose(x + [0.37, 0.12, d])]))


def run(a):
    require(digest(a.lmp) == test.ENGINE, "Wrong engine")
    old = read(a.soft / "records/lock.json", inner_wall.ORIGINAL)
    model = a.root / "records/lock.json"
    proof = read(model)
    require(
        proof["original"] == inner_wall.ORIGINAL
        and proof["rules"] == list(map(list, contacts.SHORT))
        and old["curve"] == digest(repulsion.__file__)
        and old["program"] == digest(wall_fit.__file__),
        "Changed contacts",
    )
    table = tabulate.export(
        dict(templates={"methane": "C", "water": "O"}), a.weights, a.models, "internal"
    )
    require(vdw.COULOMB == contacts.COULOMB, "Coulomb units")
    vectors = {}
    for label, settings in (("146", old["rules"]), ("147", proof["rules"])):
        values = []
        cov = []
        hits = set()
        radial = 0
        for i, opt in enumerate(settings):
            u = np.r_[
                np.geomspace(0.05, 1.5, 160), opt[0] * np.array([1 - 1e-10, 1, 1 + 1e-10])
            ]
            v, g = repulsion.evaluate(u, 1.0, 1.0, np.full(len(u), i), settings)
            t = np.array([contacts.radial(r, 1.0, 1.0, opt) for r in u])
            radial = max(
                radial,
                peak((t[:, 0] - v) / (1 + abs(v))),
                peak((t[:, 1] - u * g) / (1 + abs(u * g))),
            )
        require(radial < 2.0e-12, "Scalar radial evaluation")
        for name in ("methane", "water"):
            for r in (1.90, 2.44, 3.05, 4.75):
                groups = dimer(table, name, r)
                for x, z, _, s, _ in groups[0]:
                    for y, zj, _, sj, _ in groups[1]:
                        i = int(z == 1) + int(zj == 1)
                        if np.linalg.norm(np.array(x) - y) < settings[i][0] * (s + sj) / 2:
                            hits.add(i)
                cov.append(check(groups, settings))
                values.append(native(a.lmp, groups, settings))
        require(hits == {0, 1, 2}, "Insufficient class coverage")
        vectors[label] = dict(
            cases=len(values),
            radial=radial,
            work=max(cov),
            native_max=np.max(values, 0).tolist(),
            classes=sorted(hits),
        )
        print(label, vectors[label], flush=True)
    print(
        save(
            a.root / "records/native.json",
            dict(
                program=digest(__file__),
                evaluation=digest(contacts.__file__),
                lock=digest(model),
                engine=test.ENGINE,
                fields=["abs_E", "abs_F", "scaled_E", "scaled_F"],
                results=vectors,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "soft", "weights", "models", "lmp"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
