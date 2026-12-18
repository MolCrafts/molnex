"""Compile two fixed molecular graphs to native text decks for a finite rigid dimer.

No dynamics or engine import. Cross tables are never assigned to an internal
pair. In the induced case intra-only permanent terms beyond four bonds survive
as a rigid-body constant. Account for that offset when comparing gas-phase
interaction energies. This is not a liquid-system mixing rule.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import molpy as mp
import numpy as np
from spherical import valence_delta

from nonbonded.descriptors import parameters
from nonbonded.identity import digest, parse, read, save
from nonbonded.induction import ELECTRIC, THOLE, alpha, exclusions
from nonbonded.sealed import LOCK, OUT, require

INNER = 0.45
TAPER = 9.0
CUT = 12.0
FAR = 14.0
NATIVE = 32769
REAL = 332.06371
MASS = {
    1: 1.008,
    6: 12.011,
    7: 14.007,
    8: 15.999,
    9: 18.998403,
    15: 30.973762,
    16: 32.06,
    17: 35.45,
    35: 79.904,
    53: 126.90447,
}
NAMES = ("left", "right")


def smooth(r, taper=TAPER, cut=CUT):
    x = (cut - r) / (cut - taper)
    return np.where(
        r.real <= taper,
        1.0,
        np.where(r.real >= cut, 0.0, x**3 * (10.0 + x * (-15.0 + 6.0 * x))),
    )


def pair_value(r, a, b, k, *, taper=TAPER, cut=CUT):
    # Columns q, core, grid, A, B, C, D. The bare q-q part runs in a native kernel.
    z = np.asarray(r, dtype=float) + 1.0e-20j
    qa, ca, ka, aa, ba, da, ra = a
    qb, cb, kb, ab, bb, db, rb = b
    x = np.sqrt(ba * bb) * z
    v = aa * ab * (1.0 + x + x * x / 3.0) * np.exp(-x) - da * db / (z**6 + (ra + rb) ** 6)
    delta = valence_delta(z, (ca, ca - qa, ka), (cb, cb - qb, kb))
    out = (v + k * delta / z) * smooth(z, taper, cut)
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite cross table")
    return out.real, -out.imag / 1.0e-20


def _inconsistent(x, e, f):
    return mp.io.lammps.LammpsPairTable("mesh", x, e, f).inconsistent.astype(
        np.intp, copy=False
    )


class _NoRefinement(ValueError):
    """No local extremum grid met all secant and spacing bounds."""


def _refine_extrema(first, a, b, k, taper, cut, evaluate=pair_value):
    """Bracket force extrema when no uniform input grid passed the secant check.

    The file uses explicit distances (no R or RSQ flag). Replace each problematic
    knot by two points around a local quadratic estimate of the extremum. Keep
    the spacing bounded and recompute both columns analytically at every point.
    """
    max_step = (cut - INNER) / (first - 1)
    for n in range(first, first + 32):
        x = np.linspace(INNER, cut, n)
        e, f = evaluate(x, a, b, k, taper=taper, cut=cut)
        bad = _inconsistent(x, e, f)
        if not len(bad):
            return x, e, f
        if np.any(np.diff(bad) == 1):
            continue
        denom = f[bad - 1] - 2 * f[bad] + f[bad + 1]
        if np.any(denom == 0):
            continue
        phase = np.clip((f[bad - 1] - f[bad + 1]) / (2 * denom), -1 / 3, 1 / 3)
        h = (cut - INNER) / (n - 1)
        centers = x[bad] + h * phase
        left = np.delete(x, bad)
        for scale in (1 / 3, 0.375, 0.42):
            grid = np.sort(np.concatenate((left, centers - h * scale, centers + h * scale)))
            gap = np.diff(grid)
            if gap.min() < 0.2 * h or gap.max() > max_step + 1e-13:
                continue
            e, f = evaluate(grid, a, b, k, taper=taper, cut=cut)
            if not len(_inconsistent(grid, e, f)):
                return grid, e, f
    raise _NoRefinement("No consistent explicit-distance mesh for the analytic curve")


def sample_curve(
    tag, a, b, k, *, taper=TAPER, cut=CUT, evaluate=pair_value, refine_first=False
):
    """Sample both columns and the endpoint slope with one energy/force evaluator."""
    # Preserve analytic energies and forces. Select knots that pass the engine's
    # force-versus-secant diagnostic near inflection points.
    if not INNER < taper < cut:
        raise ValueError("Invalid switch interval")
    # Keep the maximum knot spacing when extending a finite single point.
    first = 2401 if cut == CUT else 1 + int(np.ceil(2400 * (cut - INNER) / (CUT - INNER)))
    # For composite potentials it is often cheaper to bracket all the
    # extrema immediately than to search many uniform grids. Never change
    # the force-column or spacing acceptance criteria on this fast path.
    refined = None
    if refine_first:
        try:
            refined = _refine_extrema(first, a, b, k, taper, cut, evaluate)
        except _NoRefinement:
            pass
    if refined is not None:
        x, e, f = refined
    else:
        for n in range(first, first + 4096):
            x = np.linspace(INNER, cut, n)
            e, f = evaluate(x, a, b, k, taper=taper, cut=cut)
            if not len(_inconsistent(x, e, f)):
                break
        else:
            if refine_first:
                raise ValueError("No consistent mesh for the composite curve")
            x, e, f = _refine_extrema(first, a, b, k, taper, cut, evaluate)
    h = 1.0e-5
    _, edge = evaluate(INNER + h * np.array([-2, -1, 1, 2]), a, b, k, taper=taper, cut=cut)
    slope = (edge[0] - 8 * edge[1] + 8 * edge[2] - edge[3]) / (12 * h)
    if e[-1] != 0.0 or f[-1] != 0.0:
        raise ValueError("Switch is discontinuous")
    return mp.io.lammps.LammpsPairTable(tag, x, e, f, fprime=(slope, 0.0))


def emit_curve(out, tag, a, b, k, **kwargs):
    curve = sample_curve(tag, a, b, k, **kwargs)
    out.write(str(curve))
    return len(curve)


def common_row(row, mutual, *, dinitrogen=False):
    raw = parse(row["smiles"])
    if (
        any(raw[k] != row[k] for k in ("z", "net"))
        or not set(raw["z"]) <= set(MASS)
        or (len(raw["z"]) < 3 and not (dinitrogen and raw["key"] == "[N]#[N]"))
    ):
        raise ValueError("Rigid fixture requires at least three supported atoms per molecule")
    q, core, grid = (np.asarray(row[k], float) for k in ("q", "core", "grid"))
    if (
        not np.isfinite([q, core, grid]).all()
        or np.min(core) <= 0
        or np.min(core - q) <= 0
        or np.min(grid) <= 0
    ):
        raise ValueError("Invalid density")
    data = {k: raw[k] for k in ("z", "smiles", "net", "bonds")}
    data.update(q=q.tolist(), core=core.tolist(), grid=grid.tolist())
    if mutual:
        data.update(alpha=alpha(row, "element").tolist(), thole=THOLE)
    return data


def graph_row(row, coef, mutual):
    data = common_row(row, mutual)
    data["abcd"] = parameters(row, coef).tolist()
    return data


def make_tables(root, rows, mode):
    if mode not in {"mutual", "static"}:
        raise ValueError(mode)
    candidate = require(root)[mode]
    return {
        name: graph_row(r, np.asarray(candidate["weights"]), mode == "mutual")
        for name, r in zip(NAMES, rows, strict=True)
    }


def sites(row):
    return np.column_stack([row[k] for k in ("q", "core", "grid", "abcd")])


def cross_inputs(a, b):
    """Gather the two directed sets of site fields once when making pair curves."""
    if ("category" in a) != ("category" in b):
        raise ValueError("Inconsistent cross tables")

    def directed(left, right):
        n, m = len(left["z"]), len(right["z"])
        common = np.column_stack([left[k] for k in ("q", "core", "grid")])
        extra = np.asarray(left["abcd"], float)
        if "category" in left:
            labels = np.asarray(right["category"])
            idx = np.asarray(left["blocks"])
            if (
                extra.shape != (n, len(idx), 4)
                or labels.shape != (m,)
                or idx.ndim != 1
                or not np.issubdtype(labels.dtype, np.integer)
                or not np.issubdtype(idx.dtype, np.integer)
                or not np.array_equal(idx, np.unique(labels))
                or np.min(idx) < 0
                or np.max(idx) > 7
            ):
                raise ValueError("Wrong partner map")
            abcd = extra[:, np.searchsorted(idx, labels)]
        else:
            if extra.shape != (n, 4):
                raise ValueError("Bad table shape")
            abcd = np.broadcast_to(extra[:, None, :], (n, m, 4))
        t = np.concatenate((np.broadcast_to(common[:, None, :], (n, m, 3)), abcd), axis=2)
        if not np.isfinite(t).all() or np.min(t[:, :, 1:]) <= 0:
            raise ValueError("Invalid pair coefficients")
        return t

    return directed(a, b), directed(b, a).transpose(1, 0, 2)


def validate(tables, xyz):
    xyz = np.asarray(xyz, dtype=float)
    space = mp.Box(mp.core.Cell.undefined())
    start = 0
    for name in NAMES:
        t = tables[name]
        x = xyz[start : start + len(t["z"])]
        if (
            len(x) != len(t["z"])
            or np.linalg.matrix_rank(mp.op.center_points(x)[0], tol=1.0e-5) < 2
        ):
            raise ValueError("Expected a non-linear fragment")
        bonds = space.bond_lengths(x, t["bonds"])
        if min(bonds) < 0.55 or max(bonds) > 2.8:
            raise ValueError("Incompatible geometry")
        start += len(x)
    if xyz.shape != (start, 3) or not np.isfinite(xyz).all():
        raise ValueError("Invalid coordinates")
    low, high = space.pair_distance_bounds(xyz)
    if high >= CUT or low <= INNER:
        raise ValueError("Outside finite-dimer domain")


def fields(tables, *, names=NAMES):
    from native_moments import INTERMOLECULAR, spherical_parameters

    sites = ((tables[k], tables[k]["q"], tables[k]["alpha"], THOLE, False) for k in names)
    return spherical_parameters("MOLNEX-DIMER", INTERMOLECULAR, sites, MASS)


def geometry(tables, xyz, on, *, names=NAMES):
    """A finite cluster with one LAMMPS type per site, in instance order."""
    xyz = np.asarray(xyz, dtype=np.float64)
    z, charges, mol_ids, edges = [], [], [], []
    for molecule, name in enumerate(names, 1):
        row = tables[name]
        offset = len(z)
        n = len(row["z"])
        if n < 1 or len(row["q"]) != n:
            raise ValueError("Inconsistent site count")
        topology = mp.Topology(n)
        for a, b in row["bonds"]:
            if not 0 <= a < n or not 0 <= b < n or a == b or topology.are_bonded(a, b):
                raise ValueError("Invalid molecular bond")
            topology.add_bonds([(a, b)])
            edges.append((a + offset, b + offset))
        if topology.n_components != 1:
            raise ValueError("Disconnected molecular template")
        mol_ids.extend([molecule] * n)
        z.extend(row["z"])
        charges.extend(row["q"])
    size = len(z)
    if (
        not size
        or xyz.shape != (size, 3)
        or not np.isfinite(xyz).all()
        or not np.isfinite(charges).all()
    ):
        raise ValueError("Invalid cluster coordinates or charges")
    ids = np.arange(1, size + 1, dtype=np.uint64)
    atoms = dict(
        id=ids,
        mol_id=np.asarray(mol_ids, dtype=np.uint64),
        type_id=ids,
        charge=np.zeros(size) if on else np.asarray(charges, dtype=np.float64),
        mass=np.asarray([MASS.get(v, mp.Element.by_number(int(v)).mass) for v in z]),
        x=xyz[:, 0],
        y=xyz[:, 1],
        z=xyz[:, 2],
    )
    if on:
        atoms[str(mp.core.keys.TINKER_TYPE)] = ids
    blocks = {"atoms": atoms}
    if edges:
        i, j = np.asarray(edges, dtype=np.uint64).T
        blocks["bonds"] = dict(atomi=i, atomj=j, type_id=np.ones(len(i), dtype=np.uint64))
    frame = mp.Frame(blocks=blocks)
    frame.box = mp.Box.bounding(xyz, padding=[20.0] * 3, pbc=[False] * 3)
    output = bytearray()
    mp.io.write_lammps_data(output, frame, atom_style="amoeba" if on else "full", units="real")
    return output.decode("ascii")


def program(coeff, on, steps, *, far=FAR):
    from native_moments import POLAR_HEADER

    if not isinstance(steps, int) or steps < 0 or steps > 4096:
        raise ValueError(steps)
    style = "amoeba" if on else "full"
    extra = POLAR_HEADER if on else ""
    readarg = ' fix kind NULL "Tinker Types"' if on else ""
    base = "amoeba include mpole/rspace polar/rspace bond dihedral" if on else f"coul/cut {far}"
    args = "amoeba system.prm system.key" if on else "coul/cut"
    exclude = "" if on else " exclude molecule/intra all"
    special = (
        "special_bonds lj/coul 0.5 0.5 0.5 one/five yes"
        if on
        else "special_bonds lj/coul 0 0 0"
    )
    parts = "compute parts all pair amoeba\n" if on else ""
    diagnostics = " c_parts[4] c_parts[5]" if on else ""
    # A zero-step evaluation needs no rigid body and must not diagonalize
    # a nearly singular inertia tensor. LAMMPS still expects a time fix.
    integrator = "bodies all rigid/nve molecule" if steps else "evaluate all nve"
    return f"""units real
boundary f f f
atom_style {style}
bond_style zero
dihedral_style none
{extra}read_data system.data{readarg}
bond_coeff *
pair_style hybrid/overlay {base} table spline {NATIVE}
pair_coeff * * {args}
{chr(10).join(coeff)}
{special}
neighbor 2.0 bin
neigh_modify every 1 delay 0 check yes{exclude}
{parts}timestep 0.1
fix {integrator}
thermo 1
thermo_style custom step pe ecoul evdwl emol ke etotal{diagnostics}
thermo_modify norm no lost error format float %.17g
dump audit all custom 1 frames.dump id x y z fx fy fz
dump_modify audit sort id format float %.17g
run {steps}
""" + ("" if steps else "unfix evaluate\n")


def intra_energy(row, x):
    ii, jj = np.triu_indices(len(x), 1)
    use = ~exclusions(row)[ii, jj]
    ii, jj = ii[use], jj[use]
    q = np.asarray(row["q"])
    return ELECTRIC * float(np.sum(q[ii] * q[jj] / np.linalg.norm(x[ii] - x[jj], axis=-1)))


def export(dest, tables, xyz, steps):
    if any("category" in r for r in tables.values()):
        raise ValueError("Wrong schema")
    emit_deck(dest, tables, xyz, steps, LOCK, OUT)


def emit_deck(dest, tables, xyz, steps, lock, frozen):
    xyz = np.asarray(xyz, float)
    validate(tables, xyz)
    left, right = [tables[k] for k in NAMES]
    on = "alpha" in left
    if ("alpha" in right) != on:
        raise ValueError("Inconsistent mode")
    dest.mkdir(parents=True, exist_ok=False)
    files = ["system.in", "system.data", "system.table"]
    coeff = []
    curves = {}
    n = len(left["z"])
    with (dest / "system.table").open("w") as f:
        f.write("# UNITS: real  CONTRIBUTOR: MolNex  COMMENT: dimer penetration and vdW\n")
        aij, bij = cross_inputs(left, right)
        for i in range(1, n + 1):
            for j in range(n + 1, n + 1 + len(right["z"])):
                a, b = aij[i - 1, j - n - 1], bij[i - 1, j - n - 1]
                key = tuple(a) + tuple(b)
                if key not in curves:
                    tag = f"C{len(curves)}"
                    count = emit_curve(f, tag, a, b, ELECTRIC if on else REAL)
                    curves[key] = (tag, count)
                coeff.append(f"pair_coeff {i} {j} table system.table {curves[key][0]}")
    (dest / "system.data").write_text(geometry(tables, xyz, on))
    (dest / "system.in").write_text(program(coeff, on, steps))
    offset = 0.0
    if on:
        files.extend(["system.prm", "system.key"])
        (dest / "system.prm").write_text(fields(tables))
        (dest / "system.key").write_text(
            "cutoff 14\ntaper 12\npolarization MUTUAL\npolar-iter 250\npolar-eps 1e-10\n"
        )
        offset = intra_energy(left, xyz[:n]) + intra_energy(right, xyz[n:])
    save(
        dest / "parameters.json",
        dict(
            frozen=frozen,
            input=lock,
            molecules=tables,
            initial=xyz.tolist(),
            polarization=on,
            permanent_rank=0,
            units=["angstrom", "e", "kcal/mol"],
            bare_internal=offset,
        ),
    )
    save(
        dest / "deck.json",
        dict(
            files={k: digest(dest / k) for k in files},
            parameters=digest(dest / "parameters.json"),
            network_calls_per_step=0,
            steps=steps,
            curves=len(curves),
            pairs=len(coeff),
            minimum=INNER,
            taper=TAPER,
            cut=CUT,
            native_grid=NATIVE,
        ),
    )


def infer(root, production, request, dest):
    from medium.contact_sites import site
    from medium.shards import load
    from nonbonded.tables import MANIFEST

    raw = read(request)
    if set(raw) != {"mode", "steps", "molecules"} or len(raw["molecules"]) != 2:
        raise ValueError("Expected two explicit-H mapped graphs")
    instances = raw["molecules"]
    catalog = {v["smiles"]: parse(v["smiles"]) for v in instances}
    domain = sorted(set(z for x in catalog.values() for z in x["z"]))
    model, _ = load(production / "shards/b8m", domain, "joint", expected_hash=MANIFEST)
    import torch

    with torch.inference_mode():
        rows = {k: site(s, model)[0] for k, s in catalog.items()}
    selected = make_tables(root, [rows[v["smiles"]] for v in instances], raw["mode"])
    export(dest, selected, np.concatenate([v["xyz"] for v in instances]), raw["steps"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "production", "request", "out"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    infer(a.root, a.production, a.request, a.out)
