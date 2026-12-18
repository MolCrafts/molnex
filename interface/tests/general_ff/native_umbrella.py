"""Independent energy, force, virial and switch checks for the optional 153 overlay."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import molpy as mp
import numpy as np
import torch

import native_axis_balance as probes
import native_recovered as recovered
import native_three_work as native
from axis_balance import motion, panel, umbrella, umbrella_codec, umbrella_fit, umbrella_overlay
from axis_balance.umbrella_panel import SPECIES
from deformation_native import codec, validation
from field_response.common import digest, read, require, save
from native_rank import reference
from native_rank.validation import peak
from native_tables import frames as native_frames
from nonbonded.induction import ELECTRIC
from permanent_export import topology
from recorded_sources import sources_for
from three_axis import export, fixtures, forecast, moments

BINARY = "4d6d17d6c9bfd3b89bdade6759ac6251e5f5da35010069323398567c56d97f2e"
SYNTHETIC = "adeda2f6367cb5d3a98777e76fe98ceb8fe3f14c51a87dfe3ec8f75e0a89bd12"


def derivatives(rows, tables, params, xyz):
    """Differentiate the vacuum Coulomb tensor contraction including the two response terms."""
    x = torch.tensor(xyz, dtype=torch.float64, requires_grad=True)
    sizes = [len(row["z"]) for row in rows]
    labels = np.repeat(np.arange(len(sizes)), sizes)
    i, j = map(torch.as_tensor, np.nonzero(np.triu(labels[:, None] != labels[None], 1)))
    require(peak((x[i] - x[j]).detach().norm(dim=1).numpy()) < 22, "Beyond test cutoff")
    q = x.new_tensor([v for row in rows for v in row["q"]])
    moments_by_mol = []
    for row, table, r in zip(rows, tables, x.split(sizes), strict=True):
        mu, theta = moments.lab(row, r)
        mu = mu + validation.delta(table, r) + umbrella.delta(row, r, params)
        moments_by_mol.append((mu, theta))
    mu, t = (torch.cat(arr)[None] for arr in zip(*moments_by_mol, strict=True))
    e = ELECTRIC * reference.permanent(x[None], q, mu, t / 3, i, j).sum()
    f = -torch.autograd.grad(e, x)[0]
    require(torch.isfinite(e) and torch.isfinite(f).all(), "Nonfinite independent work")
    return e.item(), f.detach().numpy()


def verify(rows, tables, params, measured, centers, transforms, trace):
    x, f, t, w = measured
    r = x - x.mean(axis=1, keepdims=True)
    m = np.einsum("kni,knj->kij", r, f)
    stress = np.stack(
        [(m[:, a, b] + m[:, b, a]) / 2 for a, b in native.parent.work.COMPONENTS], axis=1
    )
    err = dict(
        net=peak(f.sum(axis=1)), torque=peak(np.cross(r, f).sum(1)), virial=peak(w - stress)
    )
    indices = [*centers.values(), *trace, *(s[1] for s in transforms)]
    e0, f0 = zip(*(derivatives(rows, tables, params, x[j]) for j in indices), strict=True)
    err.update(energy=peak(t[indices, 1] - e0), force=peak(f[indices] - f0))
    if transforms:
        err.update(
            equivariance=max(peak(f[i, order] @ rot - f[j]) for i, j, order, rot in transforms),
            invariance=max(peak(t[i, 1] - t[j, 1]) for i, j, _, _ in transforms),
        )
    checks = []
    for i in centers.values():
        series = t[i + 1 : i + 1 + 2 * (x[i].size + 6), 1]
        work = (series[1::2] - series[::2]) / (2 * native.STEP)
        checks.append((peak(work[:-6] - f[i].ravel()), peak(work[-6:] - w[i])))
    err["atomic_fd"], err["strain_fd"] = map(float, np.max(checks, axis=0))
    for j in range(0, len(trace), 5):
        block = trace[j : j + 5]
        for values in (t[:, 1], f, w):
            large = max(peak(values[k] - values[block[2]]) for k in (block[0], block[4]))
            small = max(peak(values[k] - values[block[2]]) for k in (block[1], block[3]))
            require(
                small <= 0.002 * large + 1.0e-9, ("Discontinuous through plane", large, small)
            )
    require(
        all(d < (1.0e-5 if k.endswith("_fd") else 1.0e-8) for k, d in err.items()),
        ("Native derivative mismatch", err),
    )
    return err


def invalid(lmp, deck):
    bad = "Invalid MNX deformation table"
    mode = "MNX umbrella option and data disagree"

    system = mp.io.read_lammps_data(
        deck["system.data"].encode(), atom_style="amoeba", atom_sections=umbrella_codec.SECTIONS
    )

    def field(k, atom, value):
        frame = system.copy()
        a = frame["atoms"]
        group, col = divmod(k, umbrella_codec.WIDTH)
        key = umbrella_codec.STAR_SECTIONS[f"MNXstar{group}"][col]
        values = a[key].copy()
        require(a["id"][atom - 1] == atom, "Unexpected atom order")
        values[atom - 1] = value
        a[key] = values
        data = native_frames.encode(frame, amoeba=True, atom_sections=umbrella_codec.SECTIONS)
        return {"system.data": data.decode()}

    changes = {}
    for name, old, new, error in (
        ("mode", "mpole/mnx153", "mpole/mnx129", mode),
        ("property", "d2_mnx_star12 ", "d2_no_star12 ", mode),
        (
            "double",
            "mpole/mnx153 bond",
            "mpole/mnx153 polar/rspace bond",
            "Unsupported MNX umbrella configuration",
        ),
        ("parent", "d2_mnx_deform ", "d2_other ", "MNX mode and table disagree"),
    ):
        script = deck["system.in"]
        require(script.count(old) == 1, "Ambiguous test input")
        changes[name] = ({"system.in": script.replace(old, new)}, error)
    for name, col, atom, v in (
        ("version", 0, 1, 152),
        ("tag", 1, 1, 2),
        ("molecule", 2, 1, 2),
        ("distance", 3, 1, 1.9999),
        ("bounds", 4, 1, 50.001),
        ("tail_bounds", 103, 1, -50.001),
        ("inactive", 11, 2, 1),
        ("wrong_center", 3, 2, 1.37),
    ):
        changes[name] = (field(col, atom, v), bad)
    for name, (edit, error) in changes.items():
        with tempfile.TemporaryDirectory(prefix="reject-153-") as folder:
            for path, content in {**deck, **edit}.items():
                Path(folder, path).write_text(content)
            p = subprocess.run(
                [lmp, "-log", "none", "-in", "system.in"],
                cwd=folder,
                capture_output=True,
                text=True,
                timeout=45,
                check=False,
            )
            log = p.stdout + p.stderr
            require(p.returncode > 0 and error in log, (name, log[-1200:]))
    return sorted(changes)


def two_active():
    """Two stars with distinct radii and nonzero coefficients in one interaction."""
    frames = []
    centers = {}

    def pair(h, skew=False):
        left = probes.pair("NCl3", h, skew)[0]
        right = probes.pair("PBr3", -0.191, True)[0] + [0.44, -0.21, 5.8]
        return left, right

    for label, h in (("near", 0.025), ("bent", -0.26)):
        x = np.concatenate(pair(h, True))
        centers[label] = len(frames)
        frames.append(x)
        directions = native.parent.directions(x)
        frames.extend(
            x + native.STEP * np.stack((directions, -directions), axis=1).reshape(-1, *x.shape)
        )
    return pair, (np.array(frames), centers, [], [])


def one(a, name, top, graphs, baseline, params):
    if name == "dual":
        names = ("NCl3", "PBr3")
        pair, tests = two_active()
    else:
        names = (name, "H2O")

        def pair(h, skew=False):
            return probes.pair(name, h, skew)

        tests = probes.probes(name)
    positions, centers, transforms, trace = tests
    rows, tables = zip(*(motion.apply(graphs[k], baseline) for k in names), strict=True)
    for key, row, table in zip(names, rows, tables, strict=True):
        if key in ("H2O", "NMe3"):
            require(row is graphs[key] and not np.any(table.sites), "Control changed")

    def raw(h, skew):
        xyz = pair(h, skew)
        export.bind(top, fixtures.geometry(top, names, xyz))
        return export.native(top, rows, xyz, "graph")

    original = raw(0.0, False)
    parent = codec.inject(original, rows, tables)
    active = umbrella_codec.inject(original, rows, tables, params)

    def properties(deck):
        frame = mp.io.read_lammps_data(
            deck["system.data"].encode(),
            atom_style="amoeba",
            atom_sections=umbrella_codec.SECTIONS,
        )
        a = frame["atoms"]
        return np.column_stack(
            [a[k] for cols in umbrella_codec.SECTIONS.values() for k in cols]
        )

    fixed = properties(active)
    for h, skew in ((-0.39, True), (0.002, False), (0.31, True)):
        change = umbrella_codec.inject(raw(h, skew), rows, tables, params)
        require(
            all(change[k] == active[k] for k in ("system.prm", "system.in"))
            and np.array_equal(properties(change), fixed),
            "Parameters depend on coordinates",
        )
    with tempfile.TemporaryDirectory(prefix="test-umbrella-") as d:

        def run(exe, tag, deck, poses):
            return native.parent.native(exe, Path(d, tag), deck, poses)[0]

        measured = run(a.lmp, "umbrella", active, positions)
        errors = verify(rows, tables, params, measured, centers, transforms, trace)
        ids = list(centers.values())
        short = positions[ids]
        old = run(a.parent, "old", parent, short)
        new = run(a.lmp, "parent", parent, short)
        zero = run(a.lmp, "zero", umbrella_codec.inject(original, rows, tables, {}), short)
        errors["old_switch"] = max(peak(x - y) for x, y in zip(old, new, strict=True))
        errors["disabled"] = max(peak(x - y) for x, y in zip(old, zero, strict=True))
        if name not in (*SPECIES, "dual"):
            errors["ordinary"] = max(
                peak(measured[k][ids, 1:] - old[k][:, 1:])
                if k == 2
                else peak(measured[k][ids] - old[k])
                for k in range(4)
            )
        require(
            max(errors[k] for k in ("old_switch", "disabled", "ordinary") if k in errors)
            < 1e-9,
            "Legacy switch changed",
        )
    rejected = invalid(a.lmp, active) if name == "NF3" else []
    print(name, len(positions), errors, flush=True)
    return dict(
        active=len(positions),
        controls=3 * len(short),
        errors=errors,
        transforms=len(transforms),
        atomic=len(ids) * short[0].size,
        strain=6 * len(ids),
        traces=len(trace) // 5,
        rejected=rejected,
    )


def run(a):
    torch.set_num_threads(1)
    require(
        digest(a.lmp) == BINARY and digest(a.parent) == recovered.EXTENDED,
        "Unexpected binaries",
    )
    check = read(a.root / "records/verification.json", SYNTHETIC)
    require(
        check["trainer"]
        == sources_for(a.root / "records/verification.json")(umbrella_fit.__file__)
        and check["zero"],
        "Unverified fit",
    )
    records = a.root / "records"
    if a.synthetic:
        g, baseline = umbrella_fit.controls(a)
        rng = np.random.default_rng(153)
        params = {
            k: dict(
                radius=panel.SPECIES[k][-1],
                coefficients=rng.normal(0, 0.009, umbrella.WIDTH).tolist(),
            )
            for k in SPECIES
        }
        token = None
        output = records / "native-synthetic.json"
    else:
        g, baseline, params, lock = umbrella_fit.frozen(a)
        token = digest(records / "lock.json")
        output = records / "native.json"
        for row in umbrella_fit.qm.rows(a.root, True):
            values = umbrella_fit.predict(row, g, baseline, params)
            require(
                umbrella_fit.signature(row, values) == lock["predictions"][row["uid"]],
                "Changed forecast",
            )
    require(not output.exists(), "Already checked")
    old, data, source = native.load(a.tables, 2)
    graphs = {k: data["tables"][ref] for k, ref in old.refs.items()}
    graphs.update(g)
    request = fixtures.request(2, ("H2O", "NMe3"))
    request["templates"].update({k: forecast.smiles(*v[:2]) for k, v in panel.SPECIES.items()})
    top = topology.decode(request)
    results = {
        name: one(a, name, top, graphs, baseline, params)
        for name in (*panel.SPECIES, "NMe3", "dual")
    }
    totals = {
        k: sum(v[k] for v in results.values())
        for k in ("active", "controls", "atomic", "strain", "traces", "transforms")
    }
    require(len(results) == 10 and len(results["NF3"]["rejected"]) == 12, "Missing cases")
    print(
        totals,
        save(
            output,
            dict(
                lock=token,
                synthetic=a.synthetic,
                source=source,
                engine=BINARY,
                parent=recovered.EXTENDED,
                program=digest(__file__),
                overlay=digest(umbrella_overlay.__file__),
                header=digest(umbrella_overlay.HEADER),
                implementation=digest(umbrella.__file__),
                codec=digest(umbrella_codec.__file__),
                validation=digest(validation.__file__),
                totals=totals,
                results=results,
            ),
        ),
        flush=True,
    )


if __name__ == "__main__":
    cli = umbrella_fit.arguments(__doc__)
    for name in ("tables", "lmp", "parent"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--synthetic", action="store_true")
    run(cli.parse_args())
