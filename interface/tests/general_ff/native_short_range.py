"""Run the signed, finite rigid-dimer nonbonded regression matrix on native LAMMPS."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import molpy as mp
import numpy as np

from native_switches import run_engine
from native_tables.frames import FORCE, POSITION, dump_rows
from nonbonded.fixtures import TURN, examples
from nonbonded.identity import digest, read, save
from nonbonded.pair_check import check, peak
from nonbonded.pair_export import export, infer, make_tables
from nonbonded.sealed import LOCK, OUT, require


def frames(path, log, n, steps, mutual):
    count = steps + 1
    with mp.io.lammps.LammpsDumpReader(path) as dump:
        data = np.stack(
            [
                dump_rows(frame, ("id",) + POSITION + FORCE, n, step=i)[:, 1:]
                for i, frame in zip(range(count), dump, strict=True)
            ]
        )
    header = "Step PotEng E_coul E_vdwl E_mol KinEng TotEng".split()
    if mutual:
        header += ["c_parts[4]", "c_parts[5]"]
    lines = log.splitlines()
    (start,) = [i for i, r in enumerate(lines) if r.split() == header]
    series = np.loadtxt(lines[start + 1 : start + 1 + count], ndmin=2)
    if (
        series.shape != (count, len(header))
        or not np.isfinite(data).all()
        or not np.isfinite(series).all()
    ):
        raise ValueError("Invalid thermo or dump")
    np.testing.assert_array_equal(series[:, 0], np.arange(count))
    np.testing.assert_array_equal(series[:, 4], np.zeros(count))
    np.testing.assert_allclose(series[:, 1], series[:, 2] + series[:, 3], atol=1e-10, rtol=0)
    np.testing.assert_allclose(series[:, 6], series[:, 1] + series[:, 5], atol=1e-10, rtol=0)
    if mutual:
        np.testing.assert_allclose(
            series[:, 2], series[:, 7] + series[:, 8], atol=1e-10, rtol=0
        )
    return data[:, :, :3], data[:, :, 3:], series


def verify(folder, signed, mutual, lock=LOCK, output=OUT):
    spec = read(folder / "deck.json", signed)
    p = read(folder / "parameters.json", spec["parameters"])
    if (
        p["frozen"] != output
        or p["input"] != lock
        or p["polarization"] != mutual
        or p["permanent_rank"]
        or spec["network_calls_per_step"] != 0
    ):
        raise ValueError("Bad frozen terms")
    files = ["system.in", "system.data", "system.table"]
    if mutual:
        files += ["system.prm", "system.key"]
    if set(spec["files"]) != set(files) or any(
        digest(folder / f) != spec["files"][f] for f in files
    ):
        raise ValueError("Bad native files")
    return spec, p, files


def comparison(mode, runs, n):
    _, f0, e0 = runs["formaldehyde-" + mode]
    _, fr, er = runs["rotated-" + mode]
    _, fs, es = runs["swapped-" + mode]
    return dict(
        rotated_energy=peak(er[0, 1:] - e0[0, 1:]),
        rotated_force=peak(fr[0] - f0[0] @ TURN),
        swapped_energy=peak(es[0, 1:] - e0[0, 1:]),
        swapped_force=peak(fs[0] - np.roll(f0[0], -n, axis=0)),
    )


def test_case(root, production, folder, name, x, a, b, steps, mode):
    """Only run decks freshly generated from a hash-pinned model or our fixtures."""
    expected = make_tables(root, (a, b), mode)
    if steps == 512:
        n = len(a["q"])
        path = folder.parent / (folder.name + ".json")
        save(
            path,
            dict(
                mode=mode,
                steps=steps,
                molecules=[
                    dict(smiles=r["smiles"], xyz=p.tolist())
                    for r, p in ((a, x[:n]), (b, x[n:]))
                ],
            ),
        )
        infer(root, production, path, folder)
        path.replace(folder / "request.json")
    else:
        export(folder, expected, x, steps)
    actual = read(folder / "parameters.json")["molecules"]
    discrepancy = 0.0
    for m, ref in expected.items():
        if ref.keys() != actual[m].keys():
            raise ValueError("Changed output")
        for k, v in ref.items():
            if k in {"q", "core", "grid", "abcd", "alpha"}:
                discrepancy = max(discrepancy, peak(np.asarray(v) - actual[m][k]))
            elif actual[m][k] != v:
                raise ValueError((name, k))
    if discrepancy > 1e-10:
        raise ValueError(discrepancy)
    return digest(folder / "deck.json"), discrepancy


def matrix(args, generate, lock, output):
    info, runs = {}, {}
    out = args.output
    out.mkdir(exist_ok=False, parents=True)
    for name, x, a, b, steps in examples(args.root):
        for mode in ("static", "mutual"):
            tag = f"{name}-{mode}"
            folder = out / tag
            stamp, diff = generate(
                args.root, args.production, folder, name, x, a, b, steps, mode
            )
            manifest, p, files = verify(folder, stamp, mode == "mutual", lock, output)
            if steps != manifest["steps"]:
                raise ValueError("Step mismatch")
            if name == "formaldehyde":
                n = len(a["q"])
            with tempfile.TemporaryDirectory() as d:
                work = Path(d)
                log = run_engine(folder, work, files, args.lmp, args.lib)
                s = frames(work / "frames.dump", log, len(x), steps, mode == "mutual")
                runs[tag] = s
                np.savez_compressed(folder / "audit.npz", x=s[0], f=s[1], thermo=s[2])
                report = check(p, *s, name == "formaldehyde")
                report.update(
                    deck=stamp,
                    model_table_diff=diff,
                    from_graph=steps == 512,
                    trajectory=digest(folder / "audit.npz"),
                )
                info[tag] = report
                print(tag, report["metrics"], flush=True)
    symmetry = {m: comparison(m, runs, n) for m in ("static", "mutual")}
    if len(info) != 18:
        raise ValueError("Incomplete matrix")
    maxima = {
        k: max(v["metrics"][k] for v in info.values())
        for k in next(iter(info.values()))["metrics"]
    }
    print("MAX", maxima, flush=True)
    print("SYM", symmetry, flush=True)
    limits = dict(
        energy=1e-5,
        force=1e-4,
        direct=1e-6,
        diff_force=1e-5,
        engine_diff=1e-4,
        point=1e-7,
        induction=1e-6,
        short_range=1e-5,
        offset=1e-7,
        net=1e-7,
        torque=1e-6,
        reference_net=1e-8,
        rigidity=1e-8,
        drift=1e-3,
    )
    if (
        set(maxima) != set(limits)
        or any(v > limits[k] for k, v in maxima.items())
        or any(max(v.values()) > 1e-7 for v in symmetry.values())
    ):
        raise ValueError("One or more numerical checks failed")
    print(
        save(
            out / "report.json",
            dict(
                engine=digest(args.lmp),
                selection=output,
                cases=info,
                symmetry=symmetry,
                maxima=maxima,
                limits=limits,
                frames=sum(v["steps"] + 1 for v in info.values()),
            ),
        )
    )


def run(args):
    require(args.root)
    matrix(args, test_case, LOCK, OUT)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "production", "output", "lmp"):
        cli.add_argument(k, type=Path)
    cli.add_argument("--lib", required=True)
    run(cli.parse_args())
