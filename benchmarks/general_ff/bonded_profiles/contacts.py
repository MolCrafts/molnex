"""Energy and forces for a nonperiodic cluster of two or more separate, frozen molecules."""

from __future__ import annotations

import math

from bonded_profiles import render

# The three settings apply to heavy/heavy, hydrogen/heavy and hydrogen/hydrogen.
SHORT = ((0.84, 4.0), (0.78, 2.5), (0.78, 1.5))
COULOMB = 332.06371


def radial(r, sigma, epsilon, option):
    """Return LJ energy and r times the outward force in kcal/mol."""
    u = r / sigma
    if option is None or u >= option[0]:
        p = u**-6
        return epsilon * 4 * p * (p - 1), epsilon * 24 * p * (2 * p - 1)
    b, k = option
    a = b**-6
    v = 4 * a * (a - 1)
    g = 24 * a * (2 * a - 1)
    slope = 144 * a * (4 * a - 1) - k * g
    t = math.log(b / u)
    e = math.expm1(k * t)
    correction = (g * e + slope * (t * (1 + e) - e / k)) / k
    return epsilon * (v + correction), epsilon * (g + slope * t) * (1 + e)


def atoms(table, poses):
    render.require(
        table["profile"] == "internal" and len(poses["instances"]) >= 2,
        "Use an internal table and at least two molecular instances",
    )
    # Reuse the exporter's complete connectivity, coefficient and overlap validation.
    render.render(table, poses)
    groups = []
    for item in poses["instances"]:
        row = table["templates"][item["template"]]
        x = render.geometry(row, item)
        groups.append(
            list(
                zip(x, row["z"], row["charge_e"], row["sigma_A"], row["epsilon_kcal"], strict=True)
            )
        )
    return groups


def compute(groups, settings=SHORT):
    import molpy as mp
    import numpy as np

    space = mp.Box(mp.core.Cell.undefined())
    count = sum(len(group) for group in groups)
    force = [[0.0, 0.0, 0.0] for _ in range(count)]
    coulomb = []
    lj = []
    modified = 0
    shortest = math.inf
    prior = []
    for group in groups:
        if not prior:
            prior.extend(group)
            continue
        coords = np.asarray([atom[0] for atom in group], dtype=float)
        previous = np.asarray([atom[0] for atom in prior], dtype=float)
        distances = space.pairwise_distances(coords, previous)
        for i, (x, z, q, s, eps) in enumerate(group):
            index = i + len(prior)
            for j, (y, zj, qj, sj, ej) in enumerate(prior):
                r = float(distances[i, j])
                render.require(r > 0.25 and math.isfinite(r), "Intermolecular overlap")
                shortest = min(shortest, r)
                sig = 0.5 * (s + sj)
                spec = None if settings is None else settings[int(z == 1) + int(zj == 1)]
                if spec and r < spec[0] * sig:
                    modified += 1
                v, g = radial(r, sig, math.sqrt(eps * ej), spec)
                el = COULOMB * q * qj / r
                coulomb.append(el)
                lj.append(v)
                scale = (el + g) / r**2
                for a in range(3):
                    component = scale * (x[a] - y[a])
                    force[index][a] += component
                    force[j][a] -= component
        prior.extend(group)
    render.require(coulomb, "Need at least two molecules")
    return dict(
        molecules=len(groups),
        atom_pairs=len(coulomb),
        modified_pairs=modified,
        minimum_A=shortest,
        coulomb_kcal=math.fsum(coulomb),
        vdw_kcal=math.fsum(lj),
        interaction_kcal=math.fsum(coulomb) + math.fsum(lj),
        forces_kcal_per_A=force,
    )


def evaluate(table, poses, core, forces=False):
    render.require(core in ("lj", "inner"), "Unknown core")
    result = compute(atoms(table, poses), SHORT if core == "inner" else None)
    if not forces:
        result.pop("forces_kcal_per_A")
    return dict(core=core, intermolecular_only=True, **result)
