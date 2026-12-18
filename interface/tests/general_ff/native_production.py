"""Check that graph-only HCNO tables commute with periodic replication in LAMMPS."""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np

from bulk_md import digest
from native_conditioned import SOURCES
from native_large_charge import observe, offline, read, write_large
from native_medium import ENGINE, LIBRARY, checked_engine


def check_export(folder, model, copies, plan):
    info = read(folder / "export.json")
    sub = info["subnetwork"]
    if not (
        info["inferences"] == 4
        and info["inference_batches"] == 1
        and info["molecules"] == 1000 * copies
        and info["model"] == "b8m"
        and info["variant"] == "charge_table"
        and set(info["native"]) == {"charges.in"}
        and info["weight_manifest"] == sub["manifest"] == model["manifest"]
        and sub["source"] == model["source"]
        and sub["profile"] == "effective"
        and sub["used"] == plan["selected"]
        and len(sub["used"]) == 6
        and sub["elements"] == [1, 6, 7, 8]
        and sub["retained"] == 20445184
        and info["flags"] == dict(permanent_rank=0, polarization=False, penetration=False)
        and info["learned_response"] is None
    ):
        raise ValueError("Changed template count, shard selection or physical options")
    for section in ("records", "native"):
        base = folder / section
        actual = {p.relative_to(base).as_posix(): digest(p) for p in base.rglob("*") if p.is_file()}
        if actual != info[section]:
            raise ValueError("Changed stored table")
    return info


def enlarge(a, work, original, release, plan):
    spec = read(original / "records/request.json")
    copies = a.repeat**3
    if spec["net_charge"] != 0 or len(spec["templates"]) != 4:
        raise ValueError("Unexpected topology")
    for t in spec["templates"]:
        ids = t["ids"]
        t["ids"] = [[k + 7800 * j for k in line] for j in range(copies) for line in ids]
    p = work / "expanded.json"
    p.write_text(json.dumps(spec, separators=(",", ":"), allow_nan=False))
    dst = work / "table"
    cli, latency = offline(
        a, work, "export_system", [p, dst, "--model", "b8m", "--weights", a.weights]
    )
    info = check_export(dst, release, copies, plan)
    if (
        cli != {k: v for k, v in info.items() if k not in ("subnetwork", "native", "records")}
        or info["request"] != digest(p)
        or info["subnetwork"] != read(original / "export.json")["subnetwork"]
    ):
        raise ValueError("Invalid expanded graph request or inference")
    base = read(original / "records/templates.json")
    expected = {name: dict(t, molecules=t["molecules"] * copies) for name, t in base.items()}
    if read(dst / "records/templates.json") != expected:
        raise ValueError("Template parameters depend on copy count")
    return dst, info, latency


def run(a):
    checked_engine(a.engine.resolve())
    release = read(a.kit / "proof/release.json")
    original = a.root / "table/box-table-effective"
    plan = read(a.weights / "selection.json")
    if (
        digest(original / "export.json") != digest(a.kit / "proof/box-table-effective.json")
        or len(list(a.weights.rglob("*.pt"))) != 6
        or read(a.root / "analysis/frozen.json")["source"] != release["source"]
    ):
        raise ValueError("Unverified small-cell prediction or slice")
    check_export(original, release, 1, plan)
    dest = a.root / "scale" / str(a.repeat)
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "report.json").exists():
        raise FileExistsError(dest)
    n = 7800 * a.repeat**3
    with tempfile.TemporaryDirectory(dir=a.work) as scratch:
        work = Path(scratch)
        for name, stamp in SOURCES.items():
            shutil.copyfile(a.kit / "examples/box" / name, work / name)
            if digest(work / name) != stamp:
                raise ValueError("Unrecognized template topology")
        shutil.copyfile(original / "native/charges.in", work / "charges.in")
        expanded = write_large(a, work, dest, False)
        charged = write_large(a, work, dest, True)
        print("replicated", n, flush=True)
        table, export, gen = enlarge(a, work, original, release, plan)
        print("exported", gen, flush=True)
        bound = work / "bound.data"
        receipt, binding = offline(
            a, work, "bind_charges", [table, expanded, a.kit / "examples/box-types.json", bound]
        )
        if (
            receipt["source"] != digest(expanded)
            or receipt["output"] != digest(bound)
            or receipt["atoms"] != n
            or receipt["bonds"] != 6800 * a.repeat**3
            or receipt["receipt"] != digest(table / "export.json")
        ):
            raise ValueError("Inconsistent topology or binding")
        print("bound", binding, flush=True)
        q = np.loadtxt(original / "records/charges.tsv", usecols=(0, 2), skiprows=1)
        np.testing.assert_array_equal(q[:, 0], np.arange(1, 7801))
        expected = np.tile(q[:, 1], a.repeat**3)
        x, before = observe(a, work, dest, "preloaded", charged, expected)
        y, after = observe(a, work, dest, "bound", bound, expected)
        np.testing.assert_array_equal(x[:, [0, 1, 2, 4, 5, 6]], y[:, [0, 1, 2, 4, 5, 6]])
        errors = dict(
            charge=float(abs(x[:, 3] - y[:, 3]).max()),
            force=float(abs(x[:, 7:] - y[:, 7:]).max()),
            energy=float(abs(np.subtract(before["energy"], after["energy"])).max()),
        )
        if not (errors["charge"] <= 1e-10 and errors["force"] <= 1e-8 and errors["energy"] <= 1e-6):
            raise ValueError(errors)
        print("native differences", errors, flush=True)
        data = dict(
            engine=ENGINE,
            library=LIBRARY,
            code=digest(Path(__file__)),
            repeat=a.repeat,
            atoms=n,
            export=export,
            bound=receipt,
            timing=dict(export=gen, bind=binding),
            precharged=before,
            direct=after,
            errors=errors,
            bytes={
                k: f.stat().st_size
                for k, f in dict(
                    data=bound,
                    table=table / "records/charges.tsv",
                    include=table / "native/charges.in",
                    templates=table / "records/templates.json",
                ).items()
            },
            decks={f.name: digest(f) for f in dest.glob("in.*") if f.suffix != ".log"},
        )
        (dest / "report.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "kit", "weights", "work", "engine"):
        p.add_argument(key, type=Path)
    p.add_argument("--library-path")
    p.add_argument("--dependencies", default="")
    p.add_argument("--repeat", type=int, choices=(2, 5), required=True)
    run(p.parse_args())
