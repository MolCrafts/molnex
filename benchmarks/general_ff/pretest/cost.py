"""Paired CPU timings for real historical graph inputs. No energy/force labels required."""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPEATS = 12
WARMUP = 2
NAMES = ("joint", "spice", "spice48", "spice32")


def _paired(tasks):
    """Rotate first position, alternating direction to limit order bias."""
    import numpy as np

    results = {k: [] for k in tasks}
    for _ in range(WARMUP):
        for task in tasks.values():
            task()
    gc.collect()
    keys = list(tasks)
    for i in range(REPEATS):
        shift = i % len(keys)
        order = keys[shift:] + keys[:shift]
        if (i // len(keys)) % 2:
            order.reverse()
        for name in order:
            start = time.perf_counter_ns()
            tasks[name]()
            results[name].append((time.perf_counter_ns() - start) / 1e6)
    return {
        k: dict(
            samples_ms=v,
            median_ms=float(np.median(v)),
            median_ratio_to_spice=float(np.median(np.divide(v, results["spice"]))),
        )
        for k, v in results.items()
    }


def _readouts(items, release, record):
    """Same templates, blocks and public build implementation for every width."""
    import torch

    from molzoo.general_ff import assets, compiler, readout, schedule
    from molzoo.general_ff.validation import ELEMENTS, require
    from pretest import compress, evaluation

    require(len(items) == 64 and all(r.split == "fit" for r in items), "Calibration panel")
    request = dict(templates={f"f{i:03d}": it.row["smiles"] for i, it in enumerate(items)})
    sources, elements = compiler._prepare(request["templates"])
    require(len(sources) == len(items), "Different graphs")
    blocks = list(schedule.blocks(sources, 1024))
    models = assets.Models(release)
    encoder = models.encoder(ELEMENTS)
    lj = models.pair_tables[0]
    groups = [compiler._graphs(block, encoder, lj, 1024, False) for block in blocks]
    with torch.no_grad():
        heads, _ = compress.candidates(
            models.head("joint")[0], [g for group in groups for g in group]
        )
    description = evaluation.describe(heads, encoder.size)
    require(
        all(v == record["models"][key] for key, v in description.items()), "Different candidates"
    )

    class TimedModels(assets.Models):
        def __init__(self, kit, choice):
            super().__init__(kit)
            self.selected = choice

        # Supply preloaded heads with an explicitly non-release source marker.
        # Timed, in-memory outputs never leave this function.
        def head(self, name):
            require(name == "spice", "Unexpected target")
            return self.selected, {}, "pretest-timing"

    result = {}
    for batched in (False, True):
        sessions = {}
        for key in NAMES:
            session = compiler.Parameterizer(release, batched=batched)
            store = TimedModels(release, heads[key])
            store.encoder(elements)
            session._models = store
            sessions[key] = session
        reads = {
            key: lambda key=key: [
                readout.predict(heads[key], group, batched=batched) for group in groups
            ]
            for key in NAMES
        }
        builds = {key: lambda key=key: sessions[key].build(request) for key in NAMES}
        mode = "batched" if batched else "default"
        result[mode] = dict(readout=_paired(reads), build=_paired(builds))
        print(
            "width",
            mode,
            {k: round(v["median_ms"], 2) for k, v in result[mode]["build"].items()},
            flush=True,
        )
    return dict(
        graphs=len(sources),
        atoms=sum(src.molecule.n_atoms for src in sources),
        blocks=len(groups),
        models=description,
        timings=result,
    )


def run(args):
    import molpy
    import torch

    from molzoo.general_ff import compiler, schedule
    from molzoo.general_ff.validation import digest, read, require
    from pretest import panel, study, symmetry_bench

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    files = [
        HERE / n for n in ("symmetry.py", "symmetry_bench.py", "cost.py", "compress.py", "panel.py")
    ]
    pins = {p.name: digest(p) for p in files}
    reference = read(args.study)
    items, proof = panel.select(args.runtime)
    require(
        proof == reference["panel"]
        and proof["selection_sha256"] == study.PANEL
        and proof["drawn_coordinates_sha256"] == study.COORDINATES,
        "Changed coverage",
    )
    request = {"templates": {f"m{i:04d}": item.row["smiles"] for i, item in enumerate(items)}}
    sources, elements = compiler._prepare(request["templates"])
    blocks = list(schedule.blocks(sources, 1024))
    poses = {}
    with panel._sources(args.runtime, items, proof) as db:
        for item in items:
            smiles, _, x = panel._coordinates(item, db[item.domain][item.uid])
            poses[smiles] = x
    count = sum(len(v) for v in poses.values())
    require(
        len(sources) == len(items) == len(poses) == 214 and count == 7821,
        "Missing coordinate series",
    )
    params = {}
    for batched in (False, True):
        key = "batched" if batched else "default"
        trial = symmetry_bench.trial(request, blocks, elements, poses, args, batched)
        params[key] = trial
        print("real", key, trial["timing"]["build"]["speedup"], trial["max_abs"], flush=True)
    widths = _readouts([i for i in items if i.split == "fit"], args.release, reference)
    require(pins == {p.name: digest(p) for p in files}, "Benchmark code changed")
    return dict(
        schema="general-ff.pretest.cost.v1",
        source_sha256=pins,
        release=symmetry_bench.MANIFEST,
        selection_sha256=study.PANEL,
        environment=dict(
            python=sys.version.split()[0],
            torch=str(torch.__version__),
            molpy=molpy.__version__,
            threads=torch.get_num_threads(),
            affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        ),
        readout="joint",
        profile="internal",
        limits=symmetry_bench.LIMITS,
        repeats=REPEATS,
        warmup=WARMUP,
        graphs=len(sources),
        frames=count,
        equivalent=params,
        width=widths,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("release", "runtime", "study", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    args.repeats, args.warmup = REPEATS, WARMUP
    args.release = args.release.resolve(strict=True)
    args.runtime = args.runtime.resolve(strict=True)
    if args.output.exists() or any(
        args.output.resolve().is_relative_to(p) for p in (args.runtime, args.release)
    ):
        parser.error("Supply an unoccupied output outside the release and data")
    for key in ("OMP", "OPENBLAS", "MKL", "BLIS", "RAYON"):
        os.environ[key + "_NUM_THREADS"] = "1"
    sys.path[:0] = [str(HERE.parent), str(HERE.parent / "scaling")]
    from pretest import symmetry_bench

    symmetry_bench.activate(args.release)
    result = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
