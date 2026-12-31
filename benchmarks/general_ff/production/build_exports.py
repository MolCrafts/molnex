"""Prepare ready-to-run static files using the separately pinned package on PYTHONPATH."""

from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

import molpy as mp
import numpy as np
import torch

import export_system as api
from bind_charges import bind
from medium.systems import create
from medium.validate_reference import checked, digest, read
from native_tables import frames
from slice_medium import extract
from train import save_json


def atoms(file):
    frame = mp.io.read_lammps_data(file, atom_style="full")
    data = frames.sites(frame, images="ix" in frame["atoms"])
    if len(data) != 7800 or data.shape[1] < 7 or not np.isfinite(data).all():
        raise ValueError("Incomplete real-unit system")
    data = data[data[:, 0].argsort()]
    np.testing.assert_array_equal(data[:, 0], np.arange(1, 7801))
    return data


def binding(root, kit, files, name):
    table = files / name
    kind = name.removeprefix("box-table-")
    source = kit / "examples/box/system.data"
    original = atoms(source)
    bound = root / "table" / ("bound-" + kind + ".data")
    audit = bind(table, source, kit / "examples/box-types.json", bound)
    observed = atoms(checked(bound, audit["output"]))
    rebuilt = atoms(files / kind / "native/system.data")
    with (table / "records/charges.tsv").open() as h:
        rows = list(csv.DictReader(h, delimiter="\t"))
    np.testing.assert_array_equal([int(r["id"]) for r in rows], np.arange(1, 7801))
    q = np.asarray([float(r["q_e"]) for r in rows])
    np.testing.assert_allclose(q, observed[:, 3], rtol=0, atol=1e-12)
    np.testing.assert_allclose(q, rebuilt[:, 3], rtol=0, atol=1e-10)
    np.testing.assert_array_equal(
        np.delete(original, 3, axis=1), np.delete(observed, 3, axis=1)
    )
    if abs(q.sum()) > 1e-9 or len(rows) != audit["atoms"]:
        raise ValueError("Table binding did not preserve the net charge")
    return dict(audit, maximum=float(abs(q - rebuilt[:, 3]).max()), net=float(q.sum()))


def stage(root, kit, hcno):
    frozen = read(root / "analysis/frozen.json")
    proof = kit / "proof"
    issued = read(proof / "release.json")
    if (
        Path(api.__file__).resolve() != kit / "src/export_system.py"
        or digest(Path(api.__file__)) != issued["exporter"]
        or api.B8M != issued["manifest"]
        or api.B8M != frozen["manifest"]
        or issued["source"] != frozen["source"]
    ):
        raise ValueError("Incorrect exporter path or model version")
    examples = kit / "examples"
    files = root / "periodic/exports"
    weights = kit / "weights"
    catalog = read(proof / "catalogue.json")
    if len(catalog) != 15:
        raise ValueError("Incomplete example catalogue")
    create(root, examples, weights)
    records = {}
    for name, case in catalog.items():
        dest = files / name
        req = examples / (case["example"] + ".json")
        if not dest.exists():
            api.build_system(req, weights, case["model"], dest, compact=case["compact"])
        export = dest / "export.json"
        report = read(export)
        if (
            report["request"] != digest(req)
            or report["model"] != case["model"]
            or report["compact"] != case["compact"]
            or report["weight_manifest"] != api.B8M
            or report["subnetwork"]["source"] != issued["source"]
        ):
            raise ValueError("Example belongs to a different model")
        for section in ("native", "records"):
            base = dest / section
            actual = {
                p.relative_to(base).as_posix(): digest(p)
                for p in base.rglob("*")
                if p.is_file()
            }
            if actual != report[section] or any(
                s.endswith((".so", ".pt", ".py", ".ckpt")) for s in actual
            ):
                raise ValueError("Unexpected dependency or content")
        frozen_report = proof / (name + ".json")
        if frozen_report.exists():
            checked(frozen_report, digest(export))
        else:
            shutil.copyfile(export, frozen_report)
        if case["kind"] == "table":
            table = root / "table" / name
            if not table.exists():
                shutil.copytree(dest, table)
            checked(table / "export.json", digest(export))
            if report["subnetwork"]["profile"] not in ("effective", "point") or set(
                report["native"]
            ) != {"charges.in"}:
                raise ValueError("Expected an independent native charge include")
            records[name] = dict(
                export=digest(export),
                molecules=report["molecules"],
                inferences=report["inferences"],
                retained=report["subnetwork"]["retained"],
            )
        print(
            "export",
            name,
            report["molecules"],
            report["inferences"],
            report["subnetwork"]["profile"],
            report["subnetwork"]["retained"],
            len(report["native"]),
            flush=True,
        )
    if len(records) != 4:
        raise ValueError("Missing explicit charge tables")
    for name, meta in records.items():
        if name.startswith("box-table-"):
            if meta["molecules"] != 1000 or meta["inferences"] != 4:
                raise ValueError("Expected one inference per graph in the box")
            meta["binding"] = binding(root, kit, files, name)
    save_json(records, root / "table/proof.json")
    save_json(records, proof / "binding.json")
    if not hcno.exists():
        extract(examples / "box-table.json", weights, "b8m", hcno)
    request = read(proof / "box-table-effective.json")
    sub = request["subnetwork"]
    plan = read(hcno / "selection.json")
    if (
        sub["used"] != plan["selected"]
        or sub["retained"] != 20445184
        or len(plan["selected"]) != 6
        or plan["elements"] != [1, 6, 7, 8]
        or plan["profile"] != "effective"
    ):
        raise ValueError("Invalid HCNO slice")
    print("HCNO", plan["retained"], plan["bytes"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "kit", "hcno"):
        p.add_argument(arg, type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    stage(a.root.resolve(), a.kit.resolve(), a.hcno.resolve())
