"""Verify R1 and locked static arms on the same 384 rigid triples using native LAMMPS."""

from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path
from time import monotonic

import molpy as mp
import numpy as np
import torch

import native_angle_release
import native_rank_coulomb as runner
import native_rerun
from cluster_transfer import data
from fixed_fit.contract import digest, read, require, save, signature
from medium_contacts import panel
from native_rank.validation import LIMITS
from native_scans import table
from native_sections import tables
from rank_cluster import validation
from rank_coulomb import export, predictions, selection

SUPPORT = (
    runner,
    export,
    selection,
    predictions,
    validation,
    tables,
    table,
    native_rerun,
    native_angle_release,
)
SAVED = (
    "observed.npz",
    "checked.json",
    "engine/log.lammps",
    "engine/frames.dump",
    "scan/scan.json",
    "first/inference.json",
    "first/deck.json",
    "first/sections.json",
    "first/parameters.json",
    "first/sites.json",
    "first/sites.tsv",
    "serial/inference.json",
    "serial/request.json",
    "serial/input.json",
    "serial/deck.json",
)


def setup(a):
    torch.set_num_threads(1)
    doc, entries, ids, base, _ = predictions.original(a.root, a.large, a.contacts)
    require(
        1 <= a.count <= 8
        and 0 <= a.shard < a.count
        and digest(a.binary) == data.ENGINE
        and digest(a.weights / "72A/manifest.json") == a.manifest,
        "Wrong device or model",
    )
    proof, arrays = predictions.reference(a.root, a.manifest, a.stamp)
    rows = [panel.pair_data(doc, i, j) for j, (i, _) in enumerate(entries)]
    elements = sorted({z for k in ids for z in doc["monomers"][k]["z"]})
    sig = dict(
        spec=selection.SPEC,
        manifest=a.manifest,
        stamp=a.stamp,
        controls=predictions.CONTROLS,
        program=digest(Path(__file__)),
        helpers={m.__name__: digest(m.__file__) for m in SUPPORT},
        engine=data.ENGINE,
        framework=mp.__version__,
        models=list(predictions.NATIVE),
        count=a.count,
    )
    order = sorted(range(len(rows)), key=lambda i: (-rows[i]["basis"], i))
    return rows, elements, proof, arrays["energy"], base, sig, order


def state(weights, name, elements, proof):
    rank = int(name[1])
    if name in ("r0", "r1", "r2"):
        return runner.baseline(weights, rank, elements)
    info = selection.plan(weights, elements, rank, name.split("_")[1])
    require(info == proof["plans"][name], "Different element slice")
    return info, selection.load(weights, info)


def check(case, path, name, row, expected, token):
    k = row["number"]
    require(
        case["identity"] == token
        and case["method"] == name
        and case["number"] == k
        and case["pair"] == row["pair"]
        and case["key"] == row["key"]
        and case["rank"] == int(name[1])
        and len(case["native"]) == 3
        and case["deviation"] < 1.0e-5
        and 0 < case["commands"]
        and set(case["maximum"]) == set(LIMITS)
        and all(0 <= case["maximum"][p] <= v for p, v in LIMITS.items()),
        "Failed validation",
    )
    for file, sha in (
        ("engine/log.lammps", case["out"]["log"]),
        ("engine/frames.dump", case["out"]["dump"]),
        ("scan/scan.json", case["scan"]),
        ("observed.npz", case["observation"]),
        ("checked.json", case["validation"]),
        ("serial/inference.json", case["source"]),
    ):
        require(digest(path / file) == sha, "Changed native results")
    scan = read(path / "scan/scan.json", case["scan"])
    first = read(path / "first/inference.json", scan["source"])
    deck = read(path / "first/deck.json", first["deck"])
    params = read(path / "first/parameters.json", deck["parameters"])
    site = read(path / "first/sites.json", first["sites"])
    require(
        params["settings"] == site["settings"] == selection.settings(case["rank"])
        and params["arm"] == case["arm"] == site["arm"]
        and first["original"] == case["source"]
        and site["release"] == (None if name in ("r0", "r1", "r2") else selection.SIGNED)
        and digest(path / "first/sites.tsv") == site["sites"]
        and scan["network_calls_per_frame"] == 0
        and first["graph_calls_per_step"] == deck["network_calls_per_step"] == deck["steps"] == 0
        and deck["sections"] == digest(path / "first/sections.json"),
        "Unexpected terms or execution",
    )
    observed = path / "observed.npz"
    with np.load(observed, allow_pickle=False) as result:
        np.testing.assert_allclose(result["x"], row["x"], atol=1.0e-10, rtol=0.0)
        np.testing.assert_array_equal(result["energy"], case["native"])
        require(
            result["force"].shape == row["x"].shape and np.isfinite(result["force"]).all(),
            "Invalid native atom forces",
        )
    np.testing.assert_allclose(case["independent"], expected, atol=1.0e-8, rtol=0.0)
    np.testing.assert_allclose(case["native"], expected, atol=1.0e-5, rtol=0.0)


def run(a):
    rows, elements, proof, energy, base, sign, order = setup(a)
    token = signature(sign)
    take = order[a.shard :: a.count]
    target = a.work / str(a.shard)
    target.mkdir(parents=True, exist_ok=True)
    header = target / "signature.json"
    if header.is_file():
        require(read(header) == sign, "Run changed")
    else:
        save(header, sign)
    records = {}
    then = monotonic()
    for name in predictions.NATIVE:
        info, model = state(a.weights, name, elements, proof)
        col = predictions.MODELS.index(name)
        for k in take:
            tag = f"{name}-{k:04d}"
            dst = target / tag
            stamp = dst / "result.json"
            if stamp.exists():
                item = read(stamp)
            else:
                with tempfile.TemporaryDirectory(dir=target) as temp:
                    live = Path(temp) / "run"
                    try:
                        item = runner.measure(live, a.binary, rows[k], info, model)
                    except Exception:
                        if live.exists():
                            live.rename(target / (tag + "-failed-" + Path(temp).name))
                        raise
                    item.update(identity=token, method=name)
                    dst.mkdir(exist_ok=True)
                    for p in SAVED:
                        (dst / p).parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(live / p, dst / p)
                    save(stamp, item)
            require(item["arm"] == info["arm"], "Changed selection")
            check(item, dst, name, rows[k], energy[k * 3 : k * 3 + 3, col], token)
            records[tag] = digest(stamp)
            if k == take[0] or k == take[-1] or not len(records) % 32:
                print(
                    tag, len(records), round(monotonic() - then, 1), item["deviation"], flush=True
                )
        del model
    print(
        save(
            target / "index.json",
            dict(signature=sign, records=records, indices=take, shard=a.shard),
        )
    )


def verify(a):
    rows, _, proof, energy, base, sign, order = setup(a)
    token = signature(sign)
    require(len(a.verify) == len(set(a.verify)) == a.count, "Incomplete native shards")
    native = np.full((len(rows), 3, len(predictions.NATIVE)), np.nan)
    maxima = {k: 0.0 for k in LIMITS}
    for shard, h in enumerate(a.verify):
        target = a.work / str(shard)
        idx = read(target / "index.json", h)
        numbers = order[shard :: a.count]
        require(
            len(h) == 64
            and idx["signature"] == sign
            and idx["shard"] == shard
            and idx["indices"] == numbers
            and len(idx["records"]) == len(numbers) * len(predictions.NATIVE),
            "Wrong validation shard",
        )
        for j, name in enumerate(predictions.NATIVE):
            col = predictions.MODELS.index(name)
            for k in numbers:
                tag = f"{name}-{k:04d}"
                path = target / tag
                item = read(path / "result.json", idx["records"][tag])
                required = (
                    proof["plans"][name]["arm"]
                    if name in predictions.BRANCHES
                    else "initial_" + name
                )
                require(item["arm"] == required, "Different branch weights")
                check(item, path, name, rows[k], energy[k * 3 : k * 3 + 3, col], token)
                native[k, :, j] = item["native"]
                for what in maxima:
                    maxima[what] = max(maxima[what], item["maximum"][what])
        print("checked", shard, len(idx["records"]), flush=True)
    out = a.root / "records/native.npz"
    require(not out.exists() and np.isfinite(native).all(), "Missing poses or existing lock")
    np.savez(out, energy=native.reshape(-1, native.shape[2]))
    desc = dict(
        manifest=a.manifest,
        predictions=a.stamp,
        controls=predictions.CONTROLS,
        models=predictions.NATIVE,
        keys=base["keys"],
        pairs=base["pairs"],
        cases=native.size // 3,
        frames=native.size,
        arrays=digest(out),
        maximum=maxima,
        shards=a.verify,
        signature=sign,
    )
    print(maxima, save(out.with_suffix(".json"), desc))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in "root large contacts weights work binary".split():
        p.add_argument(k, type=Path)
    p.add_argument("manifest")
    p.add_argument("stamp")
    p.add_argument("--count", type=int, default=1)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--verify", nargs="+")
    args = p.parse_args()
    (verify if args.verify else run)(args)
