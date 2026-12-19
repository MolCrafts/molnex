"""Load a generated charge include into an existing simulation and compare native forces."""

from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path

import numpy as np
from pair_panel import digest, read, write

from bulk_md import series
from native_cloud import execute
from native_medium import ENGINE, LIBRARY, checked_engine
from native_tables import frames

ORIGINAL = "f167e8ab3b3b532e6de720d3c18b65c9f8d8852e077a8cc77542bb13a18f73ff"
COMMAND = """fix hold all nve
kspace_style ewald 1e-7
thermo_style custom step atoms pe ecoul elong
thermo_modify norm no lost error format float %.17g
run 0
write_dump all custom out.dump id type q x y z fx fy fz modify sort id format float %.17g
"""


def observe(args, deck, info, out, extra=None):
    out.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        if set(info["native"]) != {
            "system.data",
            "system.in",
            "system.in.init",
            "system.in.settings",
        }:
            raise ValueError("Expected a periodic fixed-charge system")
        for name, h in info["native"].items():
            shutil.copyfile(deck / name, work / name)
            if digest(work / name) != (ORIGINAL if extra and name == "system.data" else h):
                raise ValueError("System file mismatch")
        text, sep, _ = (work / "system.in").read_text().partition("kspace_style ewald 1e-7")
        if not sep:
            raise ValueError("Expected Ewald test")
        if extra:
            path, h = extra
            shutil.copyfile(path, work / "charges.in")
            if digest(work / "charges.in") != h:
                raise ValueError("Charge table mismatch")
            text += "include charges.in\n"
        (work / "in.compare").write_text(text + COMMAND)
        shutil.copyfile(work / "in.compare", out / "in.compare")
        log = execute(work, args.engine.resolve(), args.library_path, "in.compare", out)
        (e,) = series(log, "Step Atoms PotEng E_coul E_long".split())
        data = frames.single_dump(
            work / "out.dump", ("id", *frames.SITES[2:], *frames.FORCE), 7800, step=0
        )
        if (
            e.shape != (1, 5)
            or e[0, 1] != 7800
            or data.shape != (7800, 9)
            or not np.isfinite(data).all()
        ):
            raise ValueError("Incomplete native results")
        np.testing.assert_array_equal(data[:, 0], np.arange(1, 7801))
        return e[0, 2:], data


def run(args):
    checked_engine(args.engine.resolve())
    folder = args.root / "table"
    proof = read(folder / "proof.json")
    box = args.root / "periodic"
    catalog = read(box / "exports.json")
    out = folder / "native-check"
    runs = {}
    for name in ("effective", "point"):
        fixed = box / "exports" / name
        original = read(fixed / "export.json", catalog[name]["export"])
        extra = folder / ("box-table-" + name)
        table = read(extra / "export.json", proof[extra.name]["export"])
        if (
            table["weight_manifest"] != original["weight_manifest"]
            or table["subnetwork"]["profile"] != name
            or set(table["native"]) != {"charges.in"}
        ):
            raise ValueError("Invalid Medium charge selection")
        include = (extra / "native/charges.in", table["native"]["charges.in"])
        energy, data = observe(args, fixed / "native", original, out / name / "direct")
        other, with_set = observe(args, args.box, original, out / name / "include", include)
        np.testing.assert_array_equal(data[:, :2], with_set[:, :2])
        np.testing.assert_array_equal(data[:, 3:6], with_set[:, 3:6])
        np.testing.assert_allclose(data[:, 2], with_set[:, 2], atol=1e-10, rtol=0)
        np.testing.assert_allclose(data[:, 6:], with_set[:, 6:], atol=1e-8, rtol=0)
        np.testing.assert_allclose(energy, other, atol=1e-8, rtol=0)
        runs[name] = dict(
            charges=float(abs(data[:, 2] - with_set[:, 2]).max()),
            forces=float(abs(data[:, 6:] - with_set[:, 6:]).max()),
            energy=float(abs(energy - other).max()),
            original=original["native"]["system.data"],
            include=include[1],
        )
        print(name, [runs[name][k] for k in ("charges", "forces", "energy")], flush=True)
    write(
        out / "verification.json",
        dict(engine=ENGINE, library=LIBRARY, parent=ORIGINAL, atoms=7800, runs=runs),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "box", "engine"):
        p.add_argument(k, type=Path)
    p.add_argument("--library-path")
    run(p.parse_args())
