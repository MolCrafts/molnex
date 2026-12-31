"""Single-threaded representative encoder pretest on synthetic inputs.

Run python -IB symmetry_bench.py --release /path/to/general-ff-engineering
--output /path/to/symmetry.json. No training data, fitted labels or external
engines are consulted. Each pair preserves the readout batching schedule.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
MANIFEST = "a19fbdc434b92b18ada2e665f21184a12c9c5d4dbc3a04f7497ebdbdbfe62e69"
ORDINARY = "1924cd2cf7917cf3794a8859202f30ce07d26b305190c8579456f426e85f8377"
LOW_SYMMETRY = (
    "Fc1cc(Cl)c(F)c(C#N)c1Br",
    "c1nc(C(=O)O)c(Br)cc1Cl",
    "F[C@H](Cl)[C@H](I)[C@H](Br)O",
    "O=C(O)c1cnc(Br)cc1Cl",
    "Fc1c(Cl)c(Br)c(I)cc1",
    "O=C(O)c1cc(I)c(Cl)c(Br)c1F",
    "FC(F)C(Br)(Cl)C(O)I",
    "N#Cc1ncc(Br)c(F)c1Cl",
)
SEED = 137
LIMITS = dict(charge_e=1e-10, net_charge_e=1e-10, energy_kcal_mol=1e-8, force_kcal_mol_A=2e-7)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def activate(release):
    """Authenticate the directory before importing its launcher or any model code."""
    manifest = release / "SHA256SUMS"
    if digest(manifest) != MANIFEST:
        raise ValueError("Expected the frozen engineering release")
    for line in manifest.read_text().splitlines():
        token, name = line.split("  ", 1)
        path = release / name
        if path.is_symlink() or digest(path) != token:
            raise ValueError(f"Changed release file {name}")
    sys.path[:0] = [str(release), str(HERE)]
    import ff

    if Path(ff.__file__).resolve() != release / "ff.py" or ff.activate() != release:
        raise ValueError("Wrong directory launcher")


def measure(functions, args):
    """Alternate paired calls, excluding validation and model loading."""
    import numpy as np

    n = args.repeats
    samples = np.empty((2, n))
    for _ in range(args.warmup):
        for method in functions:
            method()
    gc.collect()
    for i in range(n):
        for j in (i % 2, 1 - i % 2):
            start = time.perf_counter_ns()
            functions[j]()
            samples[j, i] = (time.perf_counter_ns() - start) / 1e6
    base, trial = np.median(samples, axis=1)
    return dict(
        baseline_ms=float(base),
        reduced_ms=float(trial),
        speedup=float(base / trial),
        paired_speedup=float(np.median(samples[0] / samples[1])),
        baseline_samples_ms=samples[0].tolist(),
        reduced_samples_ms=samples[1].tolist(),
    )


def compilers(release, batched):
    from symmetry import parameterizer

    from molzoo.general_ff import Parameterizer

    return Parameterizer(release, batched=batched), parameterizer(release, batched=batched)


def check(blocks, graphs, predictions, poses):
    """Both frozen heads. Test physical predictions before rounding into tables."""
    import numpy as np

    from molzoo.general_ff import physics

    maxima = dict.fromkeys((*LIMITS, "coefficient", "hidden_state"), 0.0)

    def update(name, value):
        largest = float(np.max(np.abs(value), initial=0.0))
        if not np.isfinite(largest):
            raise ValueError("Nonfinite model response")
        maxima[name] = max(maxima[name], largest)

    for block, g_base, g_trial, p_base, p_trial in zip(blocks, *graphs, *predictions, strict=True):
        for j, (src, g, other) in enumerate(zip(block, g_base, g_trial, strict=True)):
            update("charge_e", g.charge - other.charge)
            update("net_charge_e", [g.charge.sum(), other.charge.sum()])
            update("hidden_state", g.vertex[:, 25:] - other.vertex[:, 25:])
            for key in p_base:
                a, b = p_base[key][j], p_trial[key][j]
                update("coefficient", a - b)
                x = poses[src.smiles]
                energy, force = physics.evaluate(g, x, a)
                e, f = physics.evaluate(other, x, b)
                update("energy_kcal_mol", energy.sum(1) - e.sum(1))
                update("force_kcal_mol_A", force - f)
    return maxima


def trial(request, blocks, elements, poses, args, batched):
    from molzoo.general_ff import Target, chemistry, compiler, packing, readout

    sessions = compilers(args.release, batched)
    models = [p._models for p in sessions]
    nets = [m.encoder(elements) for m in models]
    heads = [{key: m.head(key)[0] for key in ("spice", "joint")} for m in models]
    packed = []
    for group in blocks:
        mols = [s.molecule for s in group]
        packed.append(packing.atoms(mols, [chemistry.features(m) for m in mols], nets[0].elements))
    graphs = [
        [compiler._graphs(block, net, m.pair_tables[0], p.atom_limit, batched) for block in blocks]
        for p, net, m in zip(sessions, nets, models, strict=True)
    ]
    predictions = [
        [readout.predict_many(head, group, batched=batched) for group in groups]
        for head, groups in zip(heads, graphs, strict=True)
    ]
    errors = check(blocks, graphs, predictions, poses)
    counts = nets[1].stats()
    target = Target("joint")
    builds = [lambda p=p: p.build(request, target) for p in sessions]
    encodes = [lambda net=net: [net(g, batched=batched) for g in packed] for net in nets]
    reads = [
        lambda i=i: [
            readout.predict(heads[i]["joint"], group, batched=batched) for group in graphs[i]
        ]
        for i in range(2)
    ]
    encoder_time = measure(encodes, args)
    readout_time = measure(reads, args)
    full = measure(builds, args)
    valid = all(errors[name] < tol for name, tol in LIMITS.items())
    return dict(
        batched=batched,
        encoder_parameters=nets[0].size,
        counts=counts,
        max_abs=errors,
        passed=valid,
        candidate=valid and full["reduced_ms"] <= 0.95 * full["baseline_ms"],
        timing=dict(encoder=encoder_time, readout=readout_time, build=full),
    )


def run(args):
    for name in ("OMP", "MKL", "OPENBLAS", "BLIS"):
        os.environ[name + "_NUM_THREADS"] = "1"
    activate(args.release)
    import molpy
    import numpy as np
    import symmetry
    import torch

    from molzoo.general_ff import chemistry, compiler, schedule

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    source_files = dict(script=Path(__file__), symmetry=Path(symmetry.__file__))
    source_sha256 = {name: digest(path) for name, path in source_files.items()}
    if digest(args.ordinary) != ORDINARY:
        raise ValueError("Expected the standard panel of 96 molecules")
    panels = {"ordinary": json.loads(args.ordinary.read_bytes()), "low_symmetry": LOW_SYMMETRY}
    results = {}
    for name, texts in panels.items():
        request = {"templates": {f"m{i:04d}": text for i, text in enumerate(texts)}}
        sources, elements = compiler._prepare(request["templates"])
        blocks = list(schedule.blocks(sources, 1024))
        poses = {
            s.smiles: np.array([1.0, 1.002])[:, None, None]
            * chemistry.coordinates(s.molecule, SEED)
            for s in sources
        }
        panel: dict = dict(templates=len(texts), graphs=len(sources), frames=2 * len(sources))
        for batched in (False, True):
            mode = "batched" if batched else "default"
            panel[mode] = trial(request, blocks, elements, poses, args, batched)
            print(name, mode, panel[mode]["timing"]["build"]["speedup"], flush=True)
        results[name] = panel
    if any(digest(path) != source_sha256[name] for name, path in source_files.items()):
        raise ValueError("Benchmark code changed during measurement")
    return dict(
        sha256=dict(release=MANIFEST, ordinary=ORDINARY, **source_sha256),
        environment=dict(
            python=platform.python_version(),
            torch=torch.__version__,
            numpy=np.__version__,
            molpy=molpy.__version__,
            torch_threads=torch.get_num_threads(),
            affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        ),
        geometry=dict(source="MolPy synthetic", seed=SEED, scales=[1.0, 1.002]),
        limits=LIMITS,
        correctness="R140 and R144 internal coefficients, total energies and Cartesian forces",
        timing=dict(
            readout="joint",
            profile="internal",
            encoder="prepacked atoms, including representative planning",
            build="warm in-memory SMILES to table",
            repeats=args.repeats,
            warmup=args.warmup,
            order="alternating",
            candidate="passes limits and median full build time falls by at least 5%",
        ),
        panels=results,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ordinary", type=Path, default=HERE.parent / "engineering/ordinary.json")
    parser.add_argument("--repeats", type=int, default=12)
    parser.add_argument("--warmup", type=int, default=2)
    args = parser.parse_args()
    args.release = args.release.resolve(strict=True)
    if (
        args.output.resolve().is_relative_to(args.release)
        or args.output.resolve() == args.ordinary.resolve()
    ):
        parser.error("Write the report outside the release and input panel")
    if args.repeats < 1 or args.warmup < 1:
        parser.error("Expected positive repeats and warmup")
    report = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        stream.write(json.dumps(report, indent=2, allow_nan=False, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
