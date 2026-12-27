"""Split the Ewald real-space term by molecule id and add it to native splines.

The same Alpha must be used by both tables and the reciprocal solver. All
internal separations are checked before export and fixed by the rigid bodies.
The reciprocal contribution of the primary intramolecular image is removed
analytically. No extra special-bond exclusion is applied.
"""

from __future__ import annotations

import itertools

import molpy as mp
import numpy as np
from scipy.special import erf, erfc

from native_tables.periodic import TOL, pair
from nonbonded.pair_export import CUT, INNER, REAL, pair_value

ALPHA = 0.36
INTRA = 2049
INTER = 8193
SKIN = 0.55


def terms(r, a, b, internal):
    g = ALPHA * r
    y = -erf(g) if internal else erfc(g)
    pq = REAL * a[0] * b[0]
    value = pq * y / r
    force = pq * (y + 2.0 / np.sqrt(np.pi) * g * np.exp(-(g**2))) / r**2
    if not internal:
        e, f = pair_value(r, a, b, REAL)
        value += e
        force += f
    if not np.isfinite([value, force]).all():
        raise ValueError("Nonfinite radial function")
    return value, force


def knots(out, tag, a, b, internal):
    # Real forces approach zero smoothly for the external table. Internal
    # corrections end at a finite value. Supply both derivative conditions.
    # The very small real-space tail can add a force extremum close to 12 Å.
    # Vary the spacing there separately. Every stored ordinate and derivative
    # is still evaluated analytically, including inside the switching region.
    for trial in range(256):
        n = 2401 + (trial * 43) % 509
        m = 21 + (trial * 11) % 83
        r = np.concatenate(
            (np.linspace(INNER, CUT - 0.1, n)[:-1], np.linspace(CUT - 0.1, CUT, m))
        )
        e, f = terms(r, a, b, internal)
        if not len(mp.io.lammps.LammpsPairTable(tag, r, e, f).inconsistent):
            break
    else:
        raise ValueError("Inconsistent radial mesh " + tag)

    def slope(x):
        h = 1.0e-5
        _, v = terms(x + h * np.array([-2, -1, 1, 2]), a, b, internal)
        return (v[0] - 8 * v[1] + 8 * v[2] - v[3]) / (12 * h)

    curve = mp.io.lammps.LammpsPairTable(tag, r, e, f, fprime=(slope(INNER), slope(CUT)))
    out.write(str(curve))
    return len(curve)


def render(folder, types, solver, steps, every):
    bindings = []
    lengths = {}
    with (folder / "system.table").open("w") as out:
        out.write(f"# UNITS: real  COMMENT: split molecular Ewald, gewald={ALPHA}\n")
        for i, j in itertools.combinations_with_replacement(range(len(types)), 2):
            a, b = types[i], types[j]
            p, q = pair(a, b), pair(b, a)
            for slot in (1, 2):
                tag = f"M{slot}_{i + 1}_{j + 1}"
                lengths[tag] = knots(out, tag, p, q, slot == 1)
                bindings.append(f"pair_coeff {i + 1} {j + 1} table {slot} system.table {tag}")
    tolerance = 1e-7 if solver == "pppm" else TOL[solver]
    order = " order 7" if solver == "pppm" else ""
    text = f"""units real
atom_style full
boundary p p p
bond_style zero
special_bonds lj/coul 1.0 1.0 1.0
read_data system.data
bond_coeff *
pair_style hybrid/molecular table spline {INTRA} {solver} table spline {INTER} {solver}
{chr(10).join(bindings)}
pair_modify table 0
kspace_style {solver} {tolerance}
kspace_modify gewald {ALPHA}{order}
neighbor {SKIN} bin
neigh_modify delay 0 every 1 check yes
timestep 0.1
fix bodies all rigid/nve molecule
thermo {every}
thermo_style custom step pe ecoul elong evdwl emol ke etotal
thermo_modify norm no lost error format float %.17g
dump audit all custom {every} frames.dump id mol type q xu yu zu fx fy fz
dump_modify audit sort id format float %.17g
run {steps}
"""
    extra = dict(internal_grid=INTRA, method="molecular", ewald_alpha=ALPHA)
    if solver == "pppm":
        extra["assignment_order"] = 7
    return text, lengths, INTER, tolerance, extra
