"""Prepare neutral explicit-H graphs and cache frozen features in source atom order."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import molpy as mp
import numpy as np
import torch
from audit_charges import rows
from large_data import SPLIT_ALL, verified
from profile_direct import combine
from scale_report import frozen

import chemistry
import scaffold_registry as registry
from chemistry import features, group_key, mapped_mol
from predict import graph
from tensor_source import REGISTER, digest, load, save
from train import atomic_save

SITES = (1, 6, 7, 8, 16, 17)
PARENT = "dfb7eb9dba28ca47025874c2dea3e5cb7c5c18752d48ddbaafa2f462bd1e2659"
TABLE = "8528b443e8edaa83649b9d63231f03b8376028ea4b79d74a1887ccec05d21dee"
EXCLUDE = "923eff5f047452b194e5ea47f140c101"


def original(scale):
    sets = load(verified(scale, "split-all.json", SPLIT_ALL))
    trained = set()
    total = 0
    for i in range(8):
        for uid, group, learn, _ in rows(scale, i, sets):
            if learn and uid != EXCLUDE:
                trained.add(group)
                total += 1
    if total != 2438720 or len(trained) != 484694:
        raise ValueError("Unexpected pretraining allocation")
    return registry.project(trained)


def reconstruct(z, x):
    if not set(z) <= set(SITES) or (sum(z) % 2):
        raise ValueError("elements or electron count")
    mol = chemistry.geometry_graph(z, x, 1.30, confirm=(1.25,))
    chemistry.localize(mol, charge=0)
    smiles = chemistry.mapped_text(mol)
    rebuilt = mapped_mol(smiles)
    if chemistry.numbers(rebuilt) != z or not np.array_equal(
        chemistry.adjacency(mol, use_order=True), chemistry.adjacency(rebuilt, use_order=True)
    ):
        raise ValueError("round-trip mismatch")
    return smiles, rebuilt


def partition(source, group, method):
    if source == "qm7b":
        fraction = int(group[:8], 16) / 2**32
        return "train" if fraction < 0.7 else "validation" if fraction < 0.8 else "test"
    if source == "showcase_1":
        return "showcase"
    return "extra_" + method


def make_record(r, trained):
    smiles, mol = reconstruct(r["z"], r["x"])
    g = group_key(mol)
    split = partition(r["source"], g, r["method"])
    if split == "test" and g in trained:
        raise AssertionError("Pretraining leakage")
    return dict(
        uid=r["uid"],
        smiles=smiles,
        group=g,
        part=split,
        pretrained=g in trained,
        atoms=len(r["z"]),
        method=r["method"],
    )


def describe(records):
    out = {}
    seen = {r["group"] for r in records if r["part"] == "train"}
    for name in sorted({r["part"] for r in records}):
        part = [r for r in records if r["part"] == name]
        out[name] = dict(
            molecules=len(part),
            scaffolds=len({r["group"] for r in part}),
            atoms=sum(r["atoms"] for r in part),
            pretrained=sum(r["pretrained"] for r in part),
            fit_overlap=sum(r["group"] in seen for r in part),
        )
    return out


def array(z, x, features, encoding):
    n = len(z)
    ele = torch.tensor([SITES.index(k) for k in z])
    group = features["equivalent"].long()
    same = (group[:, None] == group[None, :]).to(torch.float64)
    avg = same / same.sum(1, keepdim=True)
    return dict(
        element=ele,
        node=features["node"],
        context=encoding,
        mask=torch.ones(n, dtype=torch.bool),
        avg=avg,
        xyz=torch.tensor(x, dtype=torch.float64),
    )


@torch.inference_mode()
def encode(records, tensors, network, dest):
    width = 32 if max(r["atoms"] for r in records) <= 32 else 64
    cache = {}
    audit = []
    for off in range(0, len(records), 128):
        pack = records[off : off + 128]
        graphs = [graph(tensors[r["uid"]]["z"], features(mapped_mol(r["smiles"]))) for r in pack]
        merged = combine(graphs)
        context = network.encoder(merged).split(merged["n"].tolist(), 0)
        for idx, (r, gg, h) in enumerate(zip(pack, graphs, context, strict=True)):
            raw = tensors[r["uid"]]
            if idx == 0:
                audit.append(float((network.encoder(gg) - h).abs().max()))
            values = array(raw["z"], raw["x"], gg, h)
            for key, v in values.items():
                shape = (width, width) if key == "avg" else (width, *v.shape[1:])
                if key not in cache:
                    cache[key] = torch.zeros((len(records), *shape), dtype=v.dtype)
                n = len(h)
                if key == "avg":
                    cache[key][off + idx, :n, :n] = v
                else:
                    cache[key][off + idx, :n] = v
    cache["target"] = torch.tensor([tensors[r["uid"]]["A"] for r in records], dtype=torch.float64)
    if max(audit) > 1e-10 or any(not torch.isfinite(v).all() for v in cache.values()):
        raise ValueError("Bad frozen representation")
    atomic_save(
        dict(
            **cache,
            uid=[r["uid"] for r in records],
            part=[r["part"] for r in records],
            parent=PARENT,
        ),
        dest,
    )
    return dict(
        sha=digest(dest),
        rows=len(records),
        max_encoder_difference=max(audit),
        n_context_checks=len(audit),
        max_atoms=width,
    )


def prepare(root, scale):
    out = root / "analysis"
    meta = load(out / "tensor_audit.json")
    if meta["sources"] != REGISTER or meta["table"] != TABLE:
        raise ValueError("Incorrect tensor dataset")
    source = load(out / "tensors.json", TABLE)
    models, digests = frozen(scale)
    if digests["b5all"] != PARENT:
        raise ValueError("Wrong pretraining")
    trained = original(scale)
    print("pretrained", len(trained), flush=True)
    records = []
    errors = {}
    raw = {r["uid"]: r for r in source}
    for r in source:
        if r["duplicate"]:
            errors[r["uid"]] = "duplicate " + r["duplicate"]
            continue
        try:
            rec = make_record(r, trained)
        except (ValueError, RuntimeError) as e:
            errors[r["uid"]] = str(e)
            continue
        records.append(rec)
    summary = describe(records)
    print("splits", summary, "issues", len(errors), flush=True)
    if (
        not {"train", "validation", "test", "showcase"} <= set(summary)
        or len(records) + len(errors) != 7275
    ):
        raise ValueError("Unexpected split")
    if (
        summary["test"]["pretrained"]
        or summary["test"]["fit_overlap"]
        or summary["train"]["molecules"] < 4000
    ):
        raise ValueError("Bad partition")
    sites = Counter(z for rec in records if rec["part"] == "train" for z in raw[rec["uid"]]["z"])
    if set(sites) != set(SITES):
        raise ValueError("Missing training species")
    main = [r for r in records if r["part"] in ("train", "validation", "test")]
    extra = [r for r in records if r["part"] not in ("train", "validation", "test")]
    save(
        dict(
            records=records,
            excluded=errors,
            groups=summary,
            training_atoms=sites,
            source=TABLE,
            parent=PARENT,
            molpy=mp.__version__,
            code=digest(Path(__file__)),
        ),
        out / "graphs.json",
    )
    data = dict(
        sets=summary,
        parent=PARENT,
        training_atoms=sites,
        table=TABLE,
        graphs=digest(out / "graphs.json"),
        main=encode(main, raw, models["b5all"], root / "cache/main.pt"),
        extra=encode(extra, raw, models["b5all"], root / "cache/extra.pt"),
    )
    save(data, root / "cache/manifest.json")
    print(sites, digest(root / "cache/manifest.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("scale", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    prepare(args.root, args.scale)
