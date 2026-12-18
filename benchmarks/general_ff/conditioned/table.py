"""Static charge tables with one explicit reference in mapped atom order."""

from __future__ import annotations

import math
from pathlib import Path

import molpy as mp
import numpy as np
import torch

import chemistry
from conditioned.adapter import LIMIT, Conditioned
from medium.batch import blocks, pack
from medium.charge_table import PROFILE as GRAPH_PROFILE
from medium.charge_table import graph_for, parse, reorder
from medium.shards import load
from packed import sha
from reference import VERSION
from train import load_weights, save_json

PROFILE = "lammps-real-reference-charge-v1"
PARENT = "7d3c23ff063f3e698abfaafdf85b65029cdc57fcb1ec7af04050b9cb4ac9566c"
ADAPTER = "reference.pt"
ADDED = 180495


def coordinates(points, mol):
    if (
        not isinstance(points, list)
        or len(points) != mol.n_atoms
        or not 1 <= len(points) <= LIMIT
        or any(
            not isinstance(row, list)
            or len(row) != 3
            or any(type(a) not in (int, float) or not math.isfinite(a) for a in row)
            for row in points
        )
    ):
        raise ValueError(
            "Supply one finite xyz triple in angstrom per atom in map order, up to 70 atoms"
        )
    x = np.asarray(points, dtype=np.float64)
    mp.perceive.validate_stereo(mol, x)
    x, _ = mp.op.center_points(x)
    space = mp.Box(mp.core.Cell.undefined())
    if len(x) > 1 and space.pair_distance_bounds(x)[0] < 0.35:
        raise ValueError("Missing separation or wrong length units, use angstrom")
    lengths = space.bond_lengths(x, mol.topology().bonds())
    if np.any((lengths < 0.4) | (lengths > 4.0)):
        raise ValueError("Implausible bond length, check map, units and boundary unwrapping")
    return torch.from_numpy(x)


def parse_reference(spec):
    if (
        not isinstance(spec, dict)
        or spec.get("profile") != PROFILE
        or not isinstance(spec.get("templates"), list)
    ):
        raise ValueError("Expected an explicit one-conformer reference table")
    basic = dict(spec, profile=GRAPH_PROFILE, templates=[])
    refs = {}
    for raw in spec["templates"]:
        if (
            not isinstance(raw, dict)
            or "reference_angstrom" not in raw
            or not isinstance(raw.get("name"), str)
        ):
            raise ValueError("Every template requires reference_angstrom in map order")
        item = dict(raw)
        refs[item["name"]] = item.pop("reference_angstrom")
        basic["templates"].append(item)
    elements, groups = parse(basic)
    graphs = []
    for entries in groups.values():
        name, mol, _ = entries[0]
        xyz = coordinates(refs[name], mol)
        for alias, other, _ in entries[1:]:
            z = coordinates(refs[alias], other)
            match = chemistry.correspondence(mol, other)
            if len(match) != len(xyz):
                raise ValueError("Ambiguous mapping")
            z = z[list(match)]
            box = mp.Box(mp.core.Cell.undefined())
            if not np.allclose(
                box.pairwise_distances(xyz.numpy(), xyz.numpy()),
                box.pairwise_distances(z.numpy(), z.numpy()),
                atol=1e-8,
                rtol=0,
            ):
                raise ValueError(
                    "Supply one shared reference per topology and list all copies under ids"
                )
        graphs.append(dict(graph_for(mol), x=xyz))
    return basic, elements, groups, graphs


def load_model(folder, elements, manifest, stamp, key, steps):
    folder = Path(folder)
    parent, report = load(folder / "b8m", elements, "effective", expected_hash=manifest)
    path = folder / ADAPTER
    if path.is_symlink() or sha(path) != stamp or report["source"] != PARENT:
        raise ValueError("Unrecognized reference correction or Medium parent")
    ck = load_weights(path, "cpu")
    if (
        ck["arm"] != "b8mg"
        or ck["key"] != key
        or ck["step"] != steps
        or ck["labels"] != VERSION
        or ck["parents"] != {"b8m2": PARENT}
    ):
        raise ValueError("Reference correction is incompatible with parent")
    net = Conditioned(parent).double()
    state = ck["weights"]
    for k, v in net.adapter.state_dict().items():
        if not (
            k in state
            and state[k].dtype == v.dtype
            and state[k].shape == v.shape
            and torch.isfinite(state[k]).all()
        ):
            raise ValueError("Unusable tensor " + k)
    net.adapter.load_state_dict(state, strict=True)
    if sum(a.numel() for a in net.trainable()) != ADDED:
        raise ValueError("Unexpected adapter dimensions")
    return net.eval().requires_grad_(False), report


@torch.inference_mode()
def infer(net, graphs, limit=512):
    values = []
    passes = 0
    for batch in blocks(graphs, limit):
        b = pack(batch)
        b["x"] = torch.cat([g["x"] for g in batch])
        corrected, base = net(b, reference=True)
        lengths = [len(g["z"]) for g in batch]
        values.extend(zip(corrected.split(lengths), base.split(lengths), strict=True))
        passes += 1
    return values, passes


def tables(net, groups, graphs):
    values, passes = infer(net, graphs)
    rows = []
    items = {}
    copies = 0
    for (key, entries), (q, q0) in zip(groups.items(), values, strict=True):
        for name, mol, instances in entries:
            charges = reorder(entries[0][1], mol, q.tolist())
            graph_q = reorder(entries[0][1], mol, q0.tolist())
            z = [a["atomic_number"] for a in mol.atoms]
            items[name] = dict(
                canonical=key,
                z=z,
                q_e=charges,
                graph_q_e=graph_q,
                correction_rms_e=float((q - q0).square().mean().sqrt()),
                formal=chemistry.net_charge(mol),
                molecules=len(instances),
            )
            for copy, ids in enumerate(instances, 1):
                rows.extend((k, z[j], charges[j], name, copy, j + 1) for j, k in enumerate(ids))
                copies += 1
    return sorted(rows), items, copies, passes


def write_table(dest, raw, net, plan, request):
    _, _, groups, graphs = request
    rows, items, copies, passes = tables(net, groups, graphs)
    net_e = math.fsum(t[2] for t in rows)
    if abs(net_e - request[0]["net_charge"]) > 1e-10 * copies:
        raise ValueError("System charge mismatch")
    rec = dest / "records"
    native = dest / "native"
    rec.mkdir(parents=True)
    native.mkdir()
    (rec / "request.json").write_bytes(raw)
    save_json(items, rec / "templates.json")
    with (rec / "charges.tsv").open("w") as table, (native / "charges.in").open("w") as include:
        table.write("id\tatomic_number\tq_e\ttemplate\tcopy\tmap\n")
        include.write(
            "# Static effective charges. Include after read_data with the identical atom map.\n"
        )
        include.write(f'if "$(count(all)) != {len(rows)}" then "quit 1"\n')
        for atom, z, q, name, n, site in rows:
            table.write(f"{atom}\t{z}\t{q:.17g}\t{name}\t{n}\t{site}\n")
            include.write(f"set atom {atom} charge {q:.17g}\n")
    data = dict(
        model="b8mg",
        profile=PROFILE,
        subnetwork=plan,
        atoms=len(rows),
        molecules=copies,
        inferences=len(groups),
        inference_batches=passes,
        units="real",
        charge_sum=net_e,
        neural_calls_per_step=0,
        records={k.name: sha(k) for k in sorted(rec.iterdir())},
        native={"charges.in": sha(native / "charges.in")},
    )
    save_json(data, dest / "export.json")
    return data
