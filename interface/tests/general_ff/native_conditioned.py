"""Verify reference charges in two independent native inputs and short NVT/NVE runs."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np

from bulk_md import digest, evaluate_dynamics, input_rows, programs
from native_cloud import execute
from native_medium import ENGINE, LIBRARY, checked_engine
from native_medium_table import ORIGINAL, observe
from native_tables.frames import patch

SOURCES = {
    "system.data": ORIGINAL,
    "system.in": "f28d8f56ba44b8607ea6b6bbb1778cc854965c3cf93bd520e03b0854b715e982",
    "system.in.init": "3c08b061a669c40e476b80cafb71079378b7a31b36cccbb8b21c65c60bfe754d",
    "system.in.settings": "58329bfb5e3fc0dc561e4ae6e22d3168a06c8e55e6f902a379c482b3d2e88ea6",
}


def checked_deck(box, table):
    record = json.loads((table / "export.json").read_text())
    if (
        record["model"] != "b8mg"
        or record["atoms"] != 7800
        or record["molecules"] != 1000
        or record["inferences"] != 4
        or record["inference_batches"] != 1
        or set(record["native"]) != {"charges.in"}
        or record["neural_calls_per_step"] != 0
    ):
        raise ValueError("Expected a static 7,800-atom table")
    for name, marker in SOURCES.items():
        if digest(box / name) != marker:
            raise ValueError("Changed inputs")
    for k in ("charges.tsv", "templates.json", "request.json"):
        if record["records"][k] != digest(table / "records" / k):
            raise ValueError(k)
    include = table / "native/charges.in"
    if digest(include) != record["native"]["charges.in"]:
        raise ValueError("Changed native charge file")
    return include, digest(include)


def rewritten(box, table, out):
    atoms = input_rows(box)
    req = json.loads((table / "records/request.json").read_text())
    schema = json.loads((table / "records/templates.json").read_text())
    expected = {}
    for item in req["templates"]:
        name = item["name"]
        site = schema[name]
        for k, ids in enumerate(item["ids"], 1):
            if len({atoms[i - 1, 1] for i in ids}) != 1:
                raise ValueError("Mixed molecules")
            for index, id_ in enumerate(ids):
                expected[id_] = (name, k, index + 1, site["z"][index], site["q_e"][index])
    table_file = table / "records/charges.tsv"
    with table_file.open() as f:
        records = list(csv.DictReader(f, delimiter="\t"))
    if len(records) != len(atoms) or len(expected) != len(atoms):
        raise ValueError("Missing IDs")
    type_to_z = {1: 6, 2: 6, 3: 1, 4: 1, 5: 1, 6: 1, 7: 7, 8: 8, 9: 8, 10: 8}
    original = (box / "system.data").read_bytes()
    updates = {}
    for i, r in enumerate(records):
        entry = (
            r["template"],
            int(r["copy"]),
            int(r["map"]),
            int(r["atomic_number"]),
            float(r["q_e"]),
        )
        if (
            int(r["id"]) != i + 1
            or int(atoms[i, 0]) != i + 1
            or entry != expected[i + 1]
            or type_to_z[int(atoms[i, 2])] != entry[3]
        ):
            raise ValueError("Atom identity mismatch")
        updates[i + 1] = entry[4]
    out.mkdir()
    for name in SOURCES:
        if name != "system.data":
            shutil.copyfile(box / name, out / name)
    (out / "system.data").write_bytes(patch(original, updates))
    new = input_rows(out)
    np.testing.assert_array_equal(new[:, [0, 1, 2, 4, 5, 6]], atoms[:, [0, 1, 2, 4, 5, 6]])
    return new, dict(native={k: digest(out / k) for k in SOURCES})


def run(a):
    checked_engine(a.engine.resolve())
    include = checked_deck(a.box, a.table)
    a.output.mkdir(exist_ok=False, parents=True)
    target = a.output / "rewritten"
    atoms, new = rewritten(a.box, a.table, target)
    one, data = observe(a, target, new, a.output / "direct")
    two, applied = observe(a, a.box, new, a.output / "include", include)
    np.testing.assert_array_equal(data[:, [0, 1, 3, 4, 5]], applied[:, [0, 1, 3, 4, 5]])
    np.testing.assert_allclose(atoms[:, 3], applied[:, 2], atol=1e-10, rtol=0)
    np.testing.assert_allclose(data[:, 2], applied[:, 2], atol=1e-10, rtol=0)
    np.testing.assert_allclose(one, two, atol=1e-8, rtol=0)
    np.testing.assert_allclose(data[:, 6:], applied[:, 6:], atol=1e-8, rtol=0)
    single = dict(
        energy=float(abs(one - two).max()),
        force=float(abs(data[:, 6:] - applied[:, 6:]).max()),
        charge=float(abs(data[:, 2] - applied[:, 2]).max()),
    )
    print("single", single, flush=True)
    proof = dict(
        engine=ENGINE,
        library=LIBRARY,
        count=len(atoms),
        source=SOURCES,
        include=include[1],
        direct=new,
        table=digest(a.table / "export.json"),
        single=single,
        energy=one.tolist(),
    )
    if a.dynamics:
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            for name in SOURCES:
                shutil.copyfile(a.box / name, work / name)
            shutil.copyfile(include[0], work / "charges.in")
            raw = programs(work)["in.dynamics"]
            script = raw.replace("kspace_style pppm", "include charges.in\nkspace_style pppm")
            if script.count("include charges.in") != 1:
                raise ValueError("Unexpected dynamics script")
            (work / "in.dynamics").write_text(script)
            (a.output / "in.dynamics").write_text(script)
            log = execute(work, a.engine.resolve(), a.library_path, "in.dynamics", a.output)
            result = evaluate_dynamics(work, log, atoms)
            if (
                result["max_abs_drift_kcal_per_atom"] >= 0.002
                or result["max_charge_change"] > 1e-10
            ):
                raise ValueError("Unstable trajectory")
            shutil.copyfile(work / "trajectory.dump", a.output / "trajectory.dump")
            proof.update(
                dynamics=result,
                trajectory=digest(work / "trajectory.dump"),
                script=digest(work / "in.dynamics"),
            )
            print(
                "drift",
                result["max_abs_drift_kcal_per_atom"],
                result["max_charge_change"],
                flush=True,
            )
    (a.output / "verification.json").write_text(
        json.dumps(proof, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("box", "table", "output", "engine"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--library-path")
    parser.add_argument("--dynamics", action="store_true")
    run(parser.parse_args())
