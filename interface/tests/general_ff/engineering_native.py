"""Test engineering tables against the independent analytic research implementation.

All coordinates and native files pass through MolPy. No generated decks,
thermo logs, dumps or trajectories survive a run. Supply a stock LAMMPS and
the optional MNX129 extension for the higher-rank electrostatic examples.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[3] / "benchmarks" / "general_ff"
sys.path.insert(0, str(SOURCE / "engineering"))
import harness as h


def frozen(args, request, target, calibration):
    from bonded_profiles import mixture, models, moment_export, separated_export, tabulate
    from molzoo.general_ff.assets import PROFILES
    from molzoo.general_ff.validation import read

    model = args.kit / h.CLASSICAL / "models"
    weights = args.kit / h.COMPACT / "weights"
    name, stamp = PROFILES[target.readout]
    if target.projection == "standard":
        proof = read(model / name, stamp)
        nets = mixture.networks(model, proof)
        tables = models.pair_tables(model / "contact.json")
        table, graphs = tabulate.assemble(
            request, nets, weights, tables, target.profile, proof["settings"], calibration
        )
        table["source"] = stamp
        return table, graphs
    mod = moment_export if target.projection == "moments" else separated_export
    loaded = mod.load(model, target.readout)
    return mod.assemble(request, weights, loaded, target.profile, calibration)


def compare(args, request, cases, targets, *, dynamics=(), calibration=None):
    import numpy as np

    import native_bonded_profiles as ref
    from molzoo.general_ff import Parameterizer, render
    from molzoo.general_ff.validation import encode, require

    schedules = {
        k: Parameterizer(args.kit, batched=flag).build_many(
            request, targets, calibration=calibration
        )
        for k, flag in (("default", False), ("batched", True))
    }
    output = {}
    for target in targets:
        original, graphs = frozen(args, request, target, calibration)
        profile = ref.h.PROFILES[target.profile]
        expected = {
            name: ref.reference(original, graphs, poses, profile) for name, poses in cases.items()
        }
        results = {}
        for key, compiled in schedules.items():
            table = compiled[target]
            difference = h.max_delta(original, table)
            err_e, err_f = (1e-8, 2e-7) if key == "default" else (1e-3, 1e-3)
            require(difference < (1e-9 if key == "default" else 1e-3), "Table drift")
            bound = render.PreparedTable(table)
            errors = []
            checks = {}
            for label, poses in cases.items():
                e, f = expected[label]
                deck = bound.render(poses, forces=True)
                rows, forces = ref.engine(args.lmp, deck, 0)
                require(len(rows) == 1 and forces.shape == f.shape, "Wrong output shape")
                de = float(np.max(abs(rows[0, 1:8] - np.r_[e.sum(), e])))
                df = float(np.max(abs(forces - f)))
                require(de < err_e and df < err_f, f"{target.key} {key} {label} {de=} {df=}")
                errors.append((de, df, label))
                if label in dynamics:
                    steps = 512
                    thermo, _ = ref.engine(
                        args.lmp, bound.render(poses, steps=steps, forces=True), steps
                    )
                    drift = float(np.max(abs(thermo[:, 9] - thermo[0, 9])))
                    ratio = drift / max(float(thermo[:, 8].max()), 1.0)
                    peak = float(thermo[:, 10].max())
                    require(ratio < 0.005 and peak < 2000, f"Unstable smoke test {label}")
                    checks[label] = dict(
                        steps=steps,
                        dt_fs=0.1,
                        max_drift_kcal_mol=drift,
                        relative_to_peak_ke=ratio,
                        max_K=peak,
                    )
            worst_e = max(errors)
            worst_f = max(errors, key=lambda r: r[1])
            results[key] = dict(
                max_energy_component_kcal_mol=worst_e[0],
                energy_case=worst_e[2],
                max_force_component_kcal_mol_A=worst_f[1],
                force_case=worst_f[2],
                max_table_delta=difference,
                byte_identical=encode(original) == encode(table),
                singles=len(errors),
                nve=checks,
            )
        print(target.key, len(cases), "cases per schedule", file=sys.stderr, flush=True)
        output[target.key] = results
    return output


def _run_electrostatic(exe, files, size):
    import numpy as np

    from molzoo.general_ff.validation import require
    from native_tables import frames

    with tempfile.TemporaryDirectory(prefix="mnx-single-") as tmp:
        for name, text in files.items():
            Path(tmp, name).write_text(text)
        run = subprocess.run(
            [str(exe), "-log", "none", "-in", "system.in"],
            cwd=tmp,
            capture_output=True,
            text=True,
            timeout=45,
        )
        text = run.stdout + run.stderr
        require(run.returncode == 0 and "ERROR" not in text, text[-1800:])
        lines = text.splitlines()
        energies = [
            float(lines[i + 1].split()[1])
            for i, s in enumerate(lines)
            if s.split()[:2] == ["Step", "PotEng"]
        ]
        require(len(energies) == 1 and np.isfinite(energies).all(), "Wrong energy output")
        data = frames.single_dump(
            Path(tmp, "frames.dump"), ("id", "x", "y", "z", *frames.FORCE), size, step=0
        )
        np.testing.assert_array_equal(data[:, 0], np.arange(1, size + 1))
        return energies[0], data[:, 1:4], data[:, 4:]


def _point_reference(rows, pos):
    import molpy as mp
    import numpy as np

    owners = np.repeat(np.arange(len(rows)), [len(r["z"]) for r in rows])
    i, j = np.nonzero(np.triu(owners[:, None] != owners[None, :], 1))
    q = np.concatenate([t["q"] for t in rows])
    delta = pos[i] - pos[j]
    distance = mp.op.vector_lengths(delta)
    terms = mp.core.constants.COULOMB_REAL * q[i] * q[j] / distance
    pair_force = (terms / distance**2)[:, None] * delta
    force = np.zeros_like(pos)
    np.add.at(force, i, pair_force)
    np.add.at(force, j, -pair_force)
    return terms.sum(), force


def compact(args):
    import numpy as np

    from compact_response import export
    from effective_point import effective
    from molzoo.general_ff.electrostatics import MODES, Electrostatics, tables
    from molzoo.general_ff.validation import encode, read, require

    base = args.kit / h.COMPACT / "examples"
    poses = read(base / "poses.json")
    results = {}
    request = h.example(args)[0]
    for schedule in ("default", "batched"):
        compiler = Electrostatics(args.kit, batched=schedule == "batched")
        data = compiler.build_many(request, MODES)
        reports = {}
        for m, book in data.items():
            root = base / m.key
            ref = tables.read_table(root / "table")
            dt = h.max_delta(ref, book)
            require(dt < 1e-9, "Changed electrostatic parameters")
            for on in (False, True) if m.responsive else (False,):
                label = "on" if on else "off"
                original = {p.name: p.read_text() for p in (root / label).iterdir()}
                files = tables.render(book, poses, on=on)
                require(files.keys() == original.keys(), "Wrong native file list")
                if schedule == "default":
                    require(files == original, f"Changed deck {m.key} {label}")
                report = dict(
                    table_match=encode(book) == encode(ref),
                    max_table_delta=dt,
                    input_match=files == original,
                    files=len(files),
                    run=False,
                )
                reports[m.key + "-" + label] = report
                exe = args.extended if m.rank else args.lmp
                if exe is None:
                    continue
                if m.variant == "effective":
                    rows, xyz, _ = effective.inputs(root / "table", poses, on=False)
                else:
                    rows, updates, xyz, _ = export.inputs(root / "table", poses, on=on)
                pos = np.concatenate(xyz)
                if m.rank:
                    from deformation_native.validation import derivatives

                    e, f = derivatives(rows, updates, pos)
                else:
                    e, f = _point_reference(rows, pos)
                pe, measured, forces = _run_electrostatic(exe, files, len(pos))
                np.testing.assert_allclose(measured, pos, rtol=0, atol=1e-11)
                de, df = float(abs(pe - e)), float(abs(forces - f).max())
                net = float(abs(forces.sum(axis=0)).max())
                require(max(de, df, net) < 1e-7, f"Wrong electrostatics {m.key} {de=} {df=}")
                report.update(
                    run=True,
                    energy_kcal_mol=pe,
                    energy_error_kcal_mol=de,
                    force_error_kcal_mol_A=df,
                    net_force_kcal_mol_A=net,
                )
        results[schedule] = reports
    return results


def run(args):
    import native_bonded_profiles as ref
    from molzoo.general_ff import Target
    from molzoo.general_ff.spec import PROFILES, PROJECTIONS, READOUTS

    report = {}
    parts = args.part or ("compact", "example", "calibrated", "ordinary")
    defaults = [Target(r, p) for r in READOUTS for p in PROFILES]
    if "compact" in parts:
        report["compact"] = compact(args)
    if "example" in parts:
        top, cases = ref.panel(args.kit / h.COMPACT)
        report["example"] = compare(
            args, top, cases, defaults, dynamics=("mixture", "phenol", "nitrile")
        )
    if "calibrated" in parts:
        top, poses = h.example(args)
        targets = [Target(r, p, m) for r in READOUTS for p in PROFILES[1:] for m in PROJECTIONS]
        report["calibrated"] = compare(
            args, top, {"mixture": poses}, targets, calibration=h.calibration(poses)
        )
    if "ordinary" in parts:
        top = h.named(h.ordinary())
        cases = {
            k: {"instances": [ref.extra_pose(k, text)]} for k, text in top["templates"].items()
        }
        report["ordinary"] = compare(args, top, cases, defaults)
    return report


def main():
    p = h.parser(__doc__)
    p.add_argument("--lmp", type=Path, required=True)
    p.add_argument("--extended", type=Path, help="LAMMPS with the local-frame and MNX129 patch")
    p.add_argument(
        "--part", action="append", choices=("compact", "example", "calibrated", "ordinary")
    )
    args = p.parse_args()
    args.lmp = args.lmp.resolve(strict=True)
    if args.extended:
        args.extended = args.extended.resolve(strict=True)
    h.initialize(args)
    # Only the reference test needs the independent autograd implementation.
    sys.path.extend((str(SOURCE), str(SOURCE / "scaling")))
    env = h.environment(args)
    for name, exe in (("stock", args.lmp), ("extended", args.extended)):
        if exe:
            help_text = subprocess.check_output([str(exe), "-h"], text=True, timeout=30)
            env[name] = dict(sha256=h.sha(exe), version=help_text.strip().splitlines()[0])
    report = run(args)
    h.finish(dict(environment=env, results=report), args)


if __name__ == "__main__":
    main()
