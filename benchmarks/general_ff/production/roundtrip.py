"""Compare shuffled LAMMPS IDs in public CLI files against the exact QM-scoring tables."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

from production.verify_contract import checked, read, require

PANEL = "f4aba577abd73d69e9efca4d85a54d8a88e6b7fc38d95e69277bd76131581778"
MODELS = {"effective": "b8m", "point": "b8m-physical"}


def request(rows):
    n = sum(len(r["z"]) for r in rows)
    ids = sorted(range(1, n + 1), key=lambda i: hashlib.sha256(f"R1|{i}".encode()).digest())
    templates = []
    start = 0
    for r in rows:
        stop = start + len(r["z"])
        templates.append(dict(name=r["uid"], smiles=r["smiles"], ids=[ids[start:stop]]))
        start = stop
    return dict(
        profile="lammps-real-fixed-table-v1",
        templates=templates,
        net_charge=sum(r["net"] for r in rows),
        electrostatics=dict(permanent_rank=0, polarization=False, penetration=False),
    )


def compare(rows, spec, output, expected):
    """Check ID, map, element, charge and template for every atom in two independent formats."""
    n = sum(len(r["z"]) for r in rows)
    lookup = {}
    for record, template in zip(rows, spec["templates"], strict=True):
        name = record["uid"]
        z, q = record["z"], expected[name]
        require(template["name"] == name, "Template identity")
        for j, (atom, element, target) in enumerate(zip(template["ids"][0], z, q, strict=True), 1):
            lookup[atom] = (name, j, element, float(target))
    require(sorted(lookup) == list(range(1, n + 1)), "Mismatched site numbering")
    native = (output / "native/charges.in").read_text().splitlines()
    require(len(native) == n + 2, "Unexpected include size")
    by_id = {}
    for row in native[2:]:
        cmd, kind, index, parameter, value = row.split()
        require((cmd, kind, parameter) == ("set", "atom", "charge"), "Invalid native instruction")
        by_id[int(index)] = float(value)
    require(by_id.keys() == lookup.keys(), "Native ID mismatch")
    charges = {r["uid"]: [] for r in rows}
    errors = []
    with (output / "records/charges.tsv").open(newline="") as file:
        for idx, atom in enumerate(csv.DictReader(file, delimiter="\t"), 1):
            name, j, element, target = lookup[idx]
            value = float(atom["q_e"])
            require(
                int(atom["id"]) == idx
                and atom["template"] == name
                and int(atom["map"]) == j
                and int(atom["copy"]) == 1
                and int(atom["atomic_number"]) == element
                and value == by_id[idx]
                and math.isfinite(value)
                and abs(value - target) <= 1e-10,
                "Atom or charge mismatch",
            )
            errors.append(abs(value - target))
            charges[name].append(value)
    net = max(abs(math.fsum(charges[r["uid"]]) - r["net"]) for r in rows)
    require(len(errors) == n and net <= 1e-10, "Missing charge or molecular drift")
    return dict(atoms=n, maximum=max(errors), net=net)


def run(root, work, prepare=False):
    rows = read(checked(root / "independent/panel.json", PANEL))["records"]
    spec = request(rows)
    file = work / "request.json"
    if prepare:
        work.mkdir(exist_ok=True, parents=True)
        with file.open("x") as stream:
            stream.write(json.dumps(spec) + "\n")
        return
    import torch

    require(read(file) == spec, "Different mixed system request")
    selected = read(root / "analysis/selected.json")
    tables = torch.load(
        checked(root / "analysis/selected.pt", selected["tables"]),
        map_location="cpu",
        weights_only=True,
    )
    result = dict(panel=PANEL, tables=selected["tables"], records={})
    for mode, model in MODELS.items():
        out = work / mode
        item = read(out / "export.json")
        checked(file, item["request"])
        require(
            item["model"] == model
            and item["subnetwork"]["profile"] == mode
            and item["subnetwork"]["source"] == selected["source"]
            and item["weight_manifest"] == selected["manifest"]
            and item["inferences"] == item["molecules"] == len(rows)
            and item["subnetwork"]["elements"] == sorted({z for r in rows for z in r["z"]})
            and item["flags"] == spec["electrostatics"],
            "Wrong mixed-system export",
        )
        for folder in ("records", "native"):
            for name, stamp in item[folder].items():
                checked(out / folder / name, stamp)
        expected = {}
        for row in rows:
            table = tables[row["uid"]]
            q = table["effective"] if mode == "effective" else table["physical"]["charge"]
            expected[row["uid"]] = q.tolist()
        summary = compare(rows, spec, out, expected)
        result["records"][mode] = dict(**summary, export=item)
        print(mode, summary, item["inferences"], item["inference_batches"], flush=True)
    dest = root / "analysis/roundtrip.json"
    require(not dest.exists() or read(dest) == result, "Different earlier map audit")
    dest.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("--prepare", action="store_true")
    a = p.parse_args()
    run(a.root, a.work, a.prepare)
