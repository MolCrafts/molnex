"""Prepare B8-M R1 features for the optional response head. No testing labels enter training."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from profile_direct import combine
from response_core import SITES
from response_fit import atomic
from response_gate import SIZES, verified

import chemistry
import scaffold_registry as registry
from chemistry import features, mapped_mol
from native_rank import selection
from native_tables import inference
from nonbonded.identity import digest, read, save
from predict import graph

SPEC = "236b3eefef686a56b58c190eabc1e1e898f4fc41e1c68687a0390c59b2a2e1fe"
PARENT = selection.R1
SETTINGS = dict(permanent_rank=2, penetration=True, polarization=True, short_range="off")
SIZE = 512


def require(value, message):
    if not value:
        raise ValueError(message)


def network(weights, sites=SITES, settings=SETTINGS):
    plan = selection.plan(weights, settings, sorted(sites))
    require(plan["base"] == PARENT and plan["short_range"] is None, "Expected pure R1 weights")
    net, _, _ = selection.load(weights, plan)
    net.eval().requires_grad_(False)
    return net, plan


def encode_one(row, tensor):
    s = row["smiles"]
    mol = mapped_mol(s)
    z = tensor["z"]
    require(
        row["uid"] == tensor["uid"]
        and len(z) == row["atoms"]
        and [a["atomic_number"] for a in mol.atoms] == z
        and set(z) <= set(SITES)
        and registry.matches(mol, row["group"])
        and chemistry.net_charge(mol) == 0
        and mol.topology().n_components == 1,
        "Changed atom map, site, charge or scaffold",
    )
    return graph(z, features(mol))


@torch.inference_mode()
def grouped(network, graphs):
    calls = []
    handle = network.backbone.register_forward_hook(lambda m, p, y: calls.append(y))
    try:
        batch = combine(graphs)
        network(batch, reference=True)
    finally:
        handle.remove()
    n = batch["n"].tolist()
    require(
        len(calls) == 1
        and calls[0].shape == (sum(n), SIZE)
        and calls[0].dtype == torch.float64
        and torch.isfinite(calls[0]).all(),
        "Invalid R1 output",
    )
    return calls[0].split(n)


def check_graph(ref, raw, index, tensor):
    n = len(ref["z"])
    for key, expect in dict(
        node=ref["node"],
        xyz=torch.tensor(tensor["x"], dtype=torch.double),
        element=torch.tensor([SITES.index(z) for z in tensor["z"]]),
    ).items():
        require(torch.equal(raw[key][index, :n], expect), "Misaligned " + key)
    eq = ref["equivalent"]
    avg = (eq[:, None] == eq[None, :]).double()
    avg /= avg.sum(1, keepdim=True)
    require(
        torch.equal(avg, raw["avg"][index, :n, :n])
        and torch.equal(raw["target"][index], torch.tensor(tensor["A"], dtype=torch.double))
        and torch.equal(raw["mask"][index], torch.arange(raw["mask"].size(1)) < n),
        "Wrong sites or target",
    )


@torch.inference_mode()
def hidden(records, tensors, model, raw, pack_size=96):
    each = []
    ties = []
    result = torch.zeros((*raw["mask"].shape, SIZE), dtype=torch.double)
    for offset in range(0, len(records), pack_size):
        part = records[offset : offset + pack_size]
        graphs = [encode_one(r, tensors[r["uid"]]) for r in part]
        values = grouped(model, graphs)
        _, _, _, _, h = inference.evaluate_graph(part[0]["smiles"], model)
        each.append(float(abs(values[0].numpy() - h).max()))
        for j, (r, g, f) in enumerate(zip(part, graphs, values, strict=True), offset):
            check_graph(g, raw, j, tensors[r["uid"]])
            n = len(f)
            # Site tying is applied to response logits. R1's unsymmetrized internal
            # activations need not coincide for resonance-equivalent atoms.
            ties.append(float((raw["avg"][j, :n, :n] @ f - f).abs().max()))
            result[j, :n] = f
        if (offset // pack_size) % 4 == 0:
            print("encoded", offset + len(part), max(each), max(ties), flush=True)
    require(max(each) < 1e-10 and torch.isfinite(result).all(), "Backbone batch disagreement")
    return result, dict(batches=len(each), individual=max(each), latent_ties=max(ties))


def original(source, section, allowed, limit):
    manifest, graphs = verified(source)
    rows = [r for r in graphs["records"] if (r["part"] in SIZES) == (section == "main")]
    raw = torch.load(source / "cache" / (section + ".pt"), map_location="cpu", weights_only=True)
    require(
        raw["uid"] == [r["uid"] for r in rows] and raw["part"] == [r["part"] for r in rows],
        "Cache order",
    )
    ids = [i for i, r in enumerate(rows) if r["part"] in allowed]
    if limit:
        ids = ids[:limit]
    records = [rows[i] for i in ids]
    raw = {
        k: v[ids].contiguous()
        for k, v in raw.items()
        if isinstance(v, torch.Tensor) and k != "context"
    }
    tensors = {v["uid"]: v for v in read(source / "analysis/tensors.json", manifest["table"])}
    return manifest, records, raw, tensors


def prepare(root, source, weights, pilot=False):
    require(digest(root / "evidence/spec.md") == SPEC, "Wrong design")
    torch.set_num_threads(2)
    model, plan = network(weights)
    allowed = {"train", "validation"}
    manifest, records, raw, tensors = original(source, "main", allowed, 96 if pilot else None)
    raw["context"], audit = hidden(records, tensors, model, raw)
    if pilot:
        print(plan["retained_r1_parameters"], len(records), audit)
        return
    raw.update(uid=[r["uid"] for r in records], part=[r["part"] for r in records], parent=PARENT)
    require(len(records) == 4726 and set(raw["part"]) == allowed, "Need train and validation only")
    output = root / "cache/features.pt"
    receipt = root / "evidence/features.json"
    require(not output.exists() and not receipt.exists(), "Features already materialized")
    atomic(raw, output)
    print(
        save(
            receipt,
            dict(
                spec=SPEC,
                plan=plan,
                inputs=digest(source / "cache/manifest.json"),
                graphs=manifest["graphs"],
                table=manifest["table"],
                sets=manifest["sets"],
                train=manifest["training_atoms"],
                features=digest(output),
                program=digest(__file__),
                graph_count=len(records),
                audit=audit,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "source", "weights"):
        p.add_argument(name, type=Path)
    p.add_argument("--pilot", action="store_true")
    prepare(**vars(p.parse_args()))
