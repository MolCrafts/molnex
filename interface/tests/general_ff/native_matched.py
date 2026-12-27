"""Export neutral or charged dimers for native isolated intermolecular component checks."""

from __future__ import annotations

import argparse
import concurrent.futures
import shutil
import tempfile
from pathlib import Path

import molpy as mp
import numpy as np
from matched_source import MATCHED
from splinter_prepare import digest, load, save

from bulk_md import series
from native_cloud import execute
from native_tables import frames

ARMS = ("original", "point", "cloud", "b7s", "b7e")
PAIR = "lj/cut/coul/cut"


def settings(box, active):
    raw = (box / "cloud.settings").read_text().split("bond_style ", 1)[0]
    spec = load(box / "manifest.json")
    if digest(box / "cloud.settings") != spec["engine_files"]["system.in.settings"]:
        raise ValueError("Wrong LJ source")
    styles = f"hybrid/overlay {PAIR} 10 30 table spline 16385" if active else f"{PAIR} 10 30"
    lj_key = f"pair {PAIR} " if active else ""
    lines = [f"pair_style {styles}", f"pair_modify {lj_key}shift yes"]
    for row in raw.splitlines():
        fields = row.split()
        if not fields or fields[0] != "pair_coeff":
            continue
        if fields[3] == "table":
            if active:
                if digest(box / fields[4]) != spec["engine_files"][fields[4]]:
                    raise ValueError("Changed table")
                lines.append(row)
        elif fields[3] == "lj/cut/coul/long":
            lines.append(row.replace("lj/cut/coul/long ", f"{PAIR} " if active else ""))
        else:
            raise ValueError("Unexpected pair style")
    if len(lines) != 2 + 120 * (1 + int(active)):
        raise ValueError("Incomplete cross terms")
    return lines


def deck(root, k, arm, out):
    a, b, n = MATCHED[k]
    entry = load(root / "analysis/mapping.json")
    source = root / "source"
    box = source / "box"
    left = entry["prot"][a]["atoms"]
    sites = left + entry["lig"][b]["atoms"]
    with np.load(source / f"blocks/{k}.npz") as archive:
        xyz = archive["coords"]
    if xyz.shape != (n, len(sites), 3) or not (np.abs(xyz) < 45.0).all():
        raise ValueError("Unexpected geometry")
    source_frame = mp.io.read_lammps_data(box / "cloud.data", atom_style="full")
    base = source_frame["atoms"]
    lookup = {}
    for t, m, label in zip(
        base["type_id"].tolist(), base["mass"].tolist(), base["type"].tolist(), strict=True
    ):
        if lookup.setdefault(t, (m, label)) != (m, label):
            raise ValueError("Inconsistent reference type masses")
    if set(lookup) != set(range(1, 16)):
        raise ValueError("Incomplete cloud mass inventory")
    masses, names = zip(*(lookup[t] for t in range(1, 16)), strict=True)
    data = frames.isolated(
        xyz[0],
        1 + (np.arange(len(sites)) >= len(left)),
        [p["type"] for p in sites],
        [p[arm] for p in sites],
        masses,
        45.0,
        inventory=names,
    )
    lines = [
        "units real",
        "boundary f f f",
        "atom_style full",
        "read_data system.data",
        "dielectric 1.0000346111527092",
        *settings(box, arm == "cloud"),
        "neighbor 2 bin",
        "neigh_modify exclude molecule/intra all",
        "fix hold all nve",
        "thermo 1",
        "thermo_style custom step atoms pe evdwl ecoul",
        "thermo_modify norm no lost error format float %.17g",
    ]
    for idx, frame in enumerate(xyz):
        if idx:
            for j, pos in enumerate(frame, 1):
                lines.append(mp.io.lammps.LammpsAtomSet(j).position(pos.tolist()))
        lines += [
            "run 0 post no",
            "write_dump all custom forces.dump id mol type q x y z fx fy fz "
            "modify sort id append yes format float %.17g",
        ]
    out.mkdir(parents=True)
    (out / "system.data").write_text(data)
    (out / "system.in").write_text("\n".join(lines) + "\n")
    return sites, xyz, len(left)


def run(root, engine, libs, dest, k, arm):
    out = dest / str(k) / arm
    sites, xyz, na = deck(root, k, arm, out)
    n = len(sites)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        if arm == "cloud":
            shutil.copytree(root / "source/box/tables", work / "tables")
        for key in ["system.data", "system.in"]:
            shutil.copyfile(out / key, work / key)
        log = execute(work, engine, libs, "system.in", out)
        groups = series(log, "Step Atoms PotEng E_vdwl E_coul".split())
        if len(groups) != len(xyz) or any(v.shape != (1, 5) for v in groups):
            raise ValueError("Unexpected observations")
        terms = np.concatenate(groups)
        np.testing.assert_array_equal(terms[:, 1], n)
        f = []
        with mp.io.lammps.LammpsDumpReader(work / "forces.dump") as dump:
            for item, x in zip(dump, xyz, strict=True):
                a = frames.dump_rows(item, frames.SITES + frames.FORCE, n, pbc=[False] * 3)
                np.testing.assert_array_equal(a[:, 1], 1 + (np.arange(n) >= na))
                np.testing.assert_array_equal(a[:, 2], [q["type"] for q in sites])
                np.testing.assert_array_equal(a[:, 3], [q[arm] for q in sites])
                np.testing.assert_allclose(a[:, 4:7], x, rtol=0, atol=1e-12)
                f.append(a[:, 7:])
    force = np.stack(f)
    with np.load(root / f"analysis/{k}.npz") as ref:
        gap = float(abs(terms[:, 2] - ref[arm]).max())
        delta = float(abs(force - ref[arm + "_force"]).max())
        vd = ref["lj"] + ref["correction"] if arm == "cloud" else ref["lj"]
        el = ref["point_elec"] if arm == "cloud" else ref[arm + "_elec"]
        lj_gap = float(abs(terms[:, 3] - vd).max())
        coul_gap = float(abs(terms[:, 4] - el).max())
    if not (max(gap, lj_gap, coul_gap) < 1e-5 and delta < 1e-4):
        raise ValueError((k, arm, gap, delta, lj_gap, coul_gap))
    path = out / "native.npz"
    np.savez_compressed(
        path, energy=terms[:, 2], vdwl=terms[:, 3], coul=terms[:, 4], force=force
    )
    result = dict(
        block=k,
        model=arm,
        frames=len(xyz),
        energy=gap,
        force=delta,
        lj_table=lj_gap,
        electrostatics=coul_gap,
        data=digest(out / "system.data"),
        script=digest(out / "system.in"),
        observed=digest(path),
    )
    print(k, arm, len(xyz), gap, delta, flush=True)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ("root", "engine", "dest"):
        p.add_argument(key, type=Path)
    p.add_argument("--library-path", default="")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--trial", action="store_true")
    opts = p.parse_args()
    checks = (
        [(508, "cloud"), (508, "original")]
        if opts.trial
        else [(k, t) for k in MATCHED for t in ARMS]
    )
    with concurrent.futures.ThreadPoolExecutor(opts.workers) as pool:
        futures = [
            pool.submit(
                run, opts.root, opts.engine.resolve(), opts.library_path, opts.dest, k, t
            )
            for k, t in checks
        ]
        records = [r.result() for r in futures]
    summary = dict(
        engine=digest(opts.engine),
        cases=len(records),
        frames=sum(r["frames"] for r in records),
        maxima={
            name: max(r[name] for r in records)
            for name in ["energy", "force", "lj_table", "electrostatics"]
        },
        records=records,
    )
    save(summary, opts.dest / "checks.json")
    print(summary["maxima"], flush=True)
