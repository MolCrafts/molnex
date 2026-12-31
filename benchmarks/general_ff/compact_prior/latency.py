"""Strict reload, table parity and single-thread CPU throughput with fixed-size input panels."""

from __future__ import annotations

import argparse
import gc
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
import torch

from compact_prior import archive
from compression import activations as act
from compression import measure
from field_response.common import require
from medium import batch
from nonbonded.identity import digest, save

ROUNDS = 9


def timing(start):
    return [(perf_counter() - start[0]) * 1e3, (process_time() - start[1]) * 1e3]


def starttime():
    return perf_counter(), process_time()


def describe(samples):
    return {
        k: dict(
            median=float(np.median(a)),
            q25=float(np.quantile(a, 0.25)),
            q75=float(np.quantile(a, 0.75)),
        )
        for k, a in zip(("wall_ms", "cpu_ms"), np.asarray(samples).T, strict=True)
    }


def panels(graphs):
    common = [g for g in graphs if set(g["z"].tolist()) <= {1, 6, 7, 8} and 20 <= len(g["z"]) <= 32]
    require(len(common) >= 32, "Too few HCNO templates")
    mixed = next(batch.blocks(graphs, 1024))
    single = [min(common, key=lambda g: abs(len(g["z"]) - 26))]
    return dict(single=single, hcno=common[:32], mixed=mixed)


def evaluate(net, pack):
    out = net(pack, reference=True)
    v = out["physical"]
    return torch.column_stack(
        [
            out["effective"],
            v["charge"],
            v["coefficients"],
            v["shell_population"],
            v["shell_inverse_width"],
        ]
    ).numpy()


@torch.inference_mode()
def run(a):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    dst = a.root / "archives"
    dst.mkdir(exist_ok=True)
    graphs = list(act.graphs(a.source, False))
    sets = panels(graphs)
    inputs = {k: batch.pack(v) for k, v in sets.items()}
    data = {}
    for k, m in archive.candidates(a.source, a.base, a.root):
        p = dst / (k + ".pt")
        token = archive.write(p, k, m)
        expected = measure.forward(m, graphs[:92], 1024)
        loaded = archive.load(p, k, token)
        got = measure.forward(loaded, graphs[:92], 534)
        measure.check(got, graphs[:92])
        gap = float(np.max(abs(got - expected)))
        require(gap < 1e-9, "Reloaded predictions or batch changed")
        for key, sub in sets.items():
            y = evaluate(loaded, inputs[key])
            split = measure.forward(m, sub, 512)
            np.testing.assert_allclose(y, split, rtol=0, atol=1e-10)
        data[k] = dict(
            stamp=token,
            bytes=p.stat().st_size,
            reload_gap=gap,
            params=archive.params(loaded),
            buffers=sum(b.numel() for b in loaded.buffers()),
        )
        print("verified", k, data[k]["bytes"], gap, flush=True)
        del loaded
    del m
    rng = np.random.default_rng(127)
    keys = list(data)
    require(set(keys) == set(archive.SIZES), "Missing model")
    models = {k: archive.load(dst / (k + ".pt"), k, data[k]["stamp"]) for k in keys}
    timings = {k: {v: [] for v in ("load", *sets)} for k in keys}
    for key in keys:
        for v in inputs.values():
            evaluate(models[key], v)
    for step in range(ROUNDS):
        for key in rng.permutation(keys).tolist():
            if step < 3:
                gc.collect()
                start = starttime()
                fresh = archive.load(dst / (key + ".pt"), key, data[key]["stamp"])
                timings[key]["load"].append(timing(start))
                del fresh
            for k in rng.permutation(list(inputs)).tolist():
                x = inputs[k]
                start = starttime()
                evaluate(models[key], x)
                timings[key][k].append(timing(start))
        print("round", step + 1, flush=True)
    for key, val in data.items():
        val["measurements"] = {k: describe(v) for k, v in timings[key].items()}
        print(key, [round(t["cpu_ms"]["median"], 3) for t in val["measurements"].values()])
    cpu = next(
        (
            s.split(":", 1)[1].strip()
            for s in Path("/proc/cpuinfo").read_text().splitlines()
            if s.startswith("model name")
        ),
        "unavailable",
    )
    groups = {
        k: dict(
            graphs=len(group),
            atoms=sum(len(g["z"]) for g in group),
            elements=sorted({z for g in group for z in g["z"].tolist()}),
        )
        for k, group in sets.items()
    }
    print(
        save(
            a.root / "records/latency.json",
            dict(
                program=digest(__file__),
                loader=digest(archive.__file__),
                cpu=cpu,
                threads=torch.get_num_threads(),
                torch=torch.__version__,
                fp="float64",
                sets=groups,
                rounds=ROUNDS,
                models=data,
                raw=timings,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "source", "base"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
