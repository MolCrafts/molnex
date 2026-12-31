"""Measure offline preparation, document cache state, and verify grouped execution."""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from profile_direct import combine, gather, parse, write

import scaffold_registry as registry
from chemistry import mapped_mol
from packed import sha
from parameterize import build
from predict import load_model
from reference import ELEMENTS
from routed.message import ARMS
from routed.shards import read
from train import read_json, save_json

HCNO = (1, 6, 7, 8)


def choose(root, limit=128):
    """First eligible distinct training scaffolds in source order, without reading labels."""
    out, groups = [], set()
    with (root / "split.tsv").open() as split, (root / "source/mbis-0/index.csv").open() as f:
        for record, line in zip(csv.DictReader(f), split, strict=False):
            uid, group, flag, *_ = line.split()
            if uid != record["uuid"]:
                raise ValueError("Unexpected order of source or split table")
            if flag != "0" or group in groups:
                continue
            smiles = record["mapped_isomeric_smiles"]
            mol = mapped_mol(smiles)
            if not {a["atomic_number"] for a in mol.atoms} <= set(HCNO):
                continue
            if not registry.matches(mol, group):
                raise ValueError("Wrong training scaffold")
            out.append(dict(uid=uid, smiles=smiles, group=group))
            groups.add(group)
            if len(out) == limit:
                return out
    raise ValueError("Insufficient training graphs")


def variants(root, arm):
    source = root / "runs" / arm / "model.pt"
    net, tag = load_model(source)
    if arm == "b5all":
        if tag != "b5":
            raise ValueError("Wrong baseline")
        return {"direct": net.direct}, {}
    if tag != arm:
        raise ValueError("Wrong model")
    return {"dense": net}, {"shards": root / "shards" / arm}


def implementations(root, arm, elements):
    calls, paths = variants(root, arm)
    if not paths:
        return calls, {}
    net = calls["dense"]
    sub, info = read(paths["shards"], elements)
    if info["source"] != sha(root / "runs" / arm / "model.pt"):
        raise ValueError("Wrong checkpoint for the shard set")
    if arm == "b7e":
        calls["grouped"] = lambda g: net(g, grouped=True)
    calls["subset_dense"] = sub
    if arm == "b7e":
        calls["subset_grouped"] = lambda g: sub(g, grouped=True)
    return calls, info


def compare(q, reference, owner=None, net=None):
    torch.testing.assert_close(q, reference, atol=1e-10, rtol=0)
    result = dict(parity=float((q - reference).abs().max()))
    if owner is not None:
        error = q.new_zeros(len(net)).index_add(0, owner, q) - net
        result["drift"] = float(error.abs().max())
        if result["drift"] > 1e-10:
            raise ValueError("Charge conservation failure")
    return result


def interleave(calls, repeats):
    """Randomized order per repeat with the same seed for each timing experiment."""
    rng = np.random.default_rng(137)
    samples = {name: [] for name in calls}
    names = list(calls)
    for i in range(repeats + 2):
        for j in rng.permutation(len(names)):
            name = names[j]
            started = time.perf_counter_ns()
            calls[name]()
            elapsed = (time.perf_counter_ns() - started) * 1e-6
            if i >= 2:
                samples[name].append(elapsed)
    return {
        name: dict(p50_ms=float(np.median(x)), p95_ms=float(np.quantile(x, 0.95)), samples_ms=x)
        for name, x in samples.items()
    }


@torch.inference_mode()
def distinct(root, records, elements, repeats):
    graphs = parse(records)
    batch = combine(graphs)
    if tuple(batch["z"].unique().tolist()) != tuple(elements):
        raise ValueError("Wrong element panel")
    ids = [
        (r["uid"], i + 1) for r, g in zip(records, graphs, strict=True) for i in range(len(g["z"]))
    ]
    results, checks, networks = {}, {}, {}
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp) / "charges.tsv"
        calls = {}
        for arm in ("b5all", *ARMS):
            modes, networks[arm] = implementations(root, arm, elements)
            reference = torch.cat([next(iter(modes.values()))(g) for g in graphs])
            for name, fn in modes.items():
                key = arm + "_" + name
                checks[key] = compare(fn(batch), reference, batch["owner"], batch["net"])
                calls[key] = lambda fn=fn: fn(batch)
        results["inference"] = interleave(calls, repeats)
        calls = {}
        for arm in ("b5all", *ARMS):
            modes, _ = implementations(root, arm, elements)
            fn = list(modes.values())[-1]
            write(ids, fn(batch), dest)
            restored = np.loadtxt(dest, skiprows=1, usecols=[2])
            np.testing.assert_array_equal(restored, fn(batch).numpy())
            calls[arm] = lambda fn=fn: write(ids, fn(combine(parse(records))), dest)
        results["from_smiles_to_tsv"] = interleave(calls, repeats)
    return dict(
        graphs=len(graphs),
        atoms=len(ids),
        elements=elements,
        checks=checks,
        networks=networks,
        **results,
    )


@torch.inference_mode()
def repeated(root, mixture, repeats):
    request = read_json(mixture / "direct.json")
    order = [r["smiles"] for r in request["components"]] * 20
    unique = list(dict.fromkeys(order))
    if len(order) != 100 or len(unique) != 4:
        raise ValueError("Expected four templates and one hundred instances")
    graphs = parse([dict(smiles=s) for s in unique])
    indices = [unique.index(s) for s in order]

    def by_template(fn):
        values = [fn(g) for g in graphs]
        return torch.cat([values[i] for i in indices])

    def by_instance(fn):
        return torch.cat([fn(graphs[i]) for i in indices])

    calls, checks = {}, {}
    for arm in ("b5all", *ARMS):
        modes, _ = implementations(root, arm, HCNO)
        first = next(iter(modes.values()))
        reference = by_instance(first)
        calls[arm + "_per_instance"] = lambda fn=first: by_instance(fn)
        for name, fn in modes.items():
            key = arm + "_" + name
            checks[key] = compare(by_template(fn), reference)
            calls[key] = lambda fn=fn: by_template(fn)
    return dict(
        graphs=len(order), unique=len(unique), checks=checks, times=interleave(calls, repeats)
    )


def loader(path):
    return read(path, HCNO)[0] if path.is_dir() else load_model(path)[0]


def cold(path):
    """One model load per fresh Python process. Import and process start-up are excluded."""
    r = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "load", str(path)],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(r.stdout.strip().splitlines()[-1])


def prepare(root, mixture, repeats, fresh):
    paths = {"b5all": root / "runs/b5all/model.pt"}
    for arm in ARMS:
        paths[arm + "_full"] = root / "runs" / arm / "model.pt"
        paths[arm + "_shards"] = root / "shards" / arm
        paths[arm + "_saved"] = root / "specialized" / arm / "model.pt"

    def export(path):
        with tempfile.TemporaryDirectory() as tmp:
            build(mixture / "original", mixture / "direct-catalogue.json", path, Path(tmp) / "out")

    loads = {k: lambda v=v: loader(v) for k, v in paths.items()}
    builds = {k: lambda v=v: export(v) for k, v in paths.items()}
    result = dict(load=interleave(loads, repeats), build=interleave(builds, repeats))
    initial = {key: [] for key in paths}
    for _ in range(fresh):
        for key, p in paths.items():
            initial[key].append(cold(p))
    result["first_load_ms"] = initial
    return result


def main():
    cli = argparse.ArgumentParser()
    sub = cli.add_subparsers(dest="action", required=True)
    p = sub.add_parser("load")
    p.add_argument("path", type=Path)
    p = sub.add_parser("choose")
    p.add_argument("root", type=Path)
    p = sub.add_parser("benchmark")
    p.add_argument("root", type=Path)
    p.add_argument("mixture", type=Path)
    p.add_argument("--repeats", type=int, default=15)
    p.add_argument("--fresh", type=int, default=3)
    args = cli.parse_args()
    torch.set_num_threads(1)
    if args.action == "load":
        t = time.perf_counter_ns()
        net = loader(args.path)
        elapsed = (time.perf_counter_ns() - t) * 1e-6
        if net.training:
            raise ValueError("Training model")
        print(json.dumps(elapsed))
        return
    root = args.root.resolve()
    analysis = root / "analysis"
    analysis.mkdir(parents=True, exist_ok=True)
    if args.action == "choose":
        groups = {"distinct": gather(root), "hcno": choose(root)}
        for tag, items in groups.items():
            path = analysis / (tag + "-training.json")
            if path.exists() and items != read_json(path):
                raise ValueError("Existing selection mismatch")
            if not path.exists():
                save_json(items, path)
            print(tag, len(items), sha(path))
        return
    if args.repeats < 1 or args.fresh < 0:
        raise ValueError("Invalid repeat count")
    report = dict(
        threads=torch.get_num_threads(),
        repeats=args.repeats,
        fresh=args.fresh,
        notes=[
            "One CPU thread. Randomized trial order after two warm-ups per variant.",
            "Fresh processes exclude imports and startup. OS page cache may be warm.",
            "Repeated templates report model-only times including reassembly.",
            "Build covers load, 39 atoms, matching, validation, writes and cleanup.",
            "Distinct graphs go from mapped SMILES to charge TSV with a loaded model.",
        ],
        checkpoints={arm: sha(root / "runs" / arm / "model.pt") for arm in ("b5all", *ARMS)},
    )
    for key, elements in (("hcno", HCNO), ("distinct", ELEMENTS)):
        table = analysis / (key + "-training.json")
        report[key] = distinct(root, read_json(table), elements, args.repeats)
        report[key]["source"] = sha(table)
        print(
            key,
            report[key]["atoms"],
            {k: round(v["p50_ms"], 2) for k, v in report[key]["inference"].items()},
            flush=True,
        )
    report["repeated"] = repeated(root, args.mixture, args.repeats)
    report["prepare"] = prepare(root, args.mixture, args.repeats, args.fresh)
    save_json(report, analysis / "route_timings.json")


if __name__ == "__main__":
    main()
