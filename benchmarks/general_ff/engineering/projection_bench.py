"""Compare projection kernels with a verified research release on one CPU thread.

Run from the checkout with `python benchmarks/general_ff/engineering/projection_bench.py
--kit /path/to/general-ff-delivery`. Optionally pin a core externally with taskset.
Both implementations receive the same MolPy graph, coefficients and perturbed
conformations. Timings exclude loading, encoding, prediction and error checks.
Synthetic poses test numerical equivalence. Set NUMPY_MADVISE_HUGEPAGE=1
to opt into transparent huge pages on Linux. With --long-series the report
also compares dense and blocked calibration of 128 cubane frames at 4 MiB.
"""

from __future__ import annotations

import gc
import os
import time
from functools import partial
from pathlib import Path

import harness as h

SMILES = (
    "CCO",
    "CC(C)c1ccc(NC(=O)Nc2ccc(C(=O)O)cc2OC)cc1C",
    "CC(=O)N",
    "NCCO",
    "Oc1ccccc1",
    "C1CC1",
    "CS(C)(=O)=O",
    "CC#N",
    "C=C",
    "n1ccccc1",
    "C1CCC1",
    "CC(=O)OC",
    "F/C=C/Br",
    "COC",
    "C1CCCC1",
    "O",
    "[H][H]",
    "CC(=O)Oc1ccccc1C(=O)O",
    "CCOC(=O)c1ccc(NC(C)C)cc1",
)
TIMED = (SMILES[0], SMILES[1], SMILES[-2], SMILES[-1])
CUBANE = "C12C3C4C1C5C2C3C45"
SEED = 140
NOISE = 0.009
TOLERANCE = 1e-9


def paired(before, after, warmup, iterations):
    """Alternate order to reduce timing bias. Keep both quartiles and the paired speedup."""
    import numpy as np

    methods = before, after
    for _ in range(warmup):
        for method in methods:
            method()
    timings = np.empty((2, iterations))
    gc.collect()
    gc.disable()
    try:
        for j in range(iterations):
            for i in (j % 2, 1 - j % 2):
                method = methods[i]
                start = time.perf_counter_ns()
                method()
                timings[i, j] = (time.perf_counter_ns() - start) * 1e-6
    finally:
        gc.enable()
    base, new = timings
    return dict(
        before_ms=np.percentile(base, [25, 50, 75]).tolist(),
        after_ms=np.percentile(new, [25, 50, 75]).tolist(),
        speedup=float(np.median(base) / np.median(new)),
        paired_speedup=np.percentile(base / new, [25, 50, 75]).tolist(),
    )


def max_delta(a, b):
    import numpy as np

    if isinstance(a, dict):
        if a.keys() != b.keys():
            raise ValueError("Mismatched diagnostic names")
        return max((max_delta(v, b[k]) for k, v in a.items()), default=0.0)
    if isinstance(a, str):
        if a != b:
            raise ValueError("Changed diagnostic label")
        return 0.0
    x, y = np.asarray(a), np.asarray(b)
    if x.shape != y.shape:
        raise ValueError("Mismatched shapes")
    diff = float(np.max(np.abs(x - y), initial=0.0))
    if not np.isfinite(diff) or diff > TOLERANCE:
        raise ValueError(f"Absolute error {diff} above tolerance")
    return diff


def compare(before, after, profile, x, calibrated):
    from bonded_profiles import physics as frozen
    from molzoo.general_ff import physics

    g, c, proof = before()
    target, values, diagnostics = after()
    e, f = frozen.evaluate(g, x, c, frozen.PROFILES[profile])
    energy, force = physics.evaluate(target, x, values, physics.PROFILES[profile])
    errors = dict(
        coefficient=max_delta(c, values),
        diagnostic=max_delta(proof, diagnostics),
        sigma=max_delta(g.sigma, target.sigma),
        energy_component=max_delta(e, energy),
        force=max_delta(f, force),
    )
    if not calibrated and (errors["coefficient"] or errors["diagnostic"]):
        raise ValueError("Uncalibrated projection changed")
    return errors


def methods(graph, coeff, profile, loaded, models):
    from bonded_profiles import moment_projection as old_moments
    from bonded_profiles import physics as old_physics
    from bonded_profiles import projection as old_projection
    from bonded_profiles import separated as old_separated
    from bonded_profiles import tabulate
    from molzoo.general_ff import moment_projection, physics, projection, separated

    (_, settings, tables, old_net, old_rules, _), old_rule = loaded
    net, rules = models.moments
    options = settings[profile]
    old = (
        graph,
        coeff,
        old_physics.PROFILES[profile],
        tables[1],
        old_projection.Settings(**options),
    )
    new = (
        graph,
        coeff,
        physics.PROFILES[profile],
        models.pair_tables[1],
        projection.Settings(**options),
    )
    for calibrated in (False, True):
        yield (
            "standard",
            calibrated,
            partial(tabulate.project, *old),
            partial(projection.calibrated, *new),
        )
        yield (
            "moments",
            calibrated,
            partial(old_moments.project, *old, old_net, old_rules),
            partial(moment_projection.project, *new, net, rules),
        )
    yield (
        "separated",
        True,
        partial(old_separated.project, *old, old_net, old_rule),
        partial(separated.project, *new, net, models.separated),
    )


def peak_bytes(method):
    """Track Python and NumPy allocations for one separate, untimed call."""
    import tracemalloc

    gc.collect()
    tracemalloc.start()
    try:
        method()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def shared(graph, x, jobs, args):
    """Benchmark the two head × two profile × three projection calibration panel."""
    from molzoo.general_ff import projection

    def panel(reuse, batched=False):
        data = projection.Ensemble(graph, x, batched=batched) if reuse else x
        return [func(data) for func in jobs]

    separate = partial(panel, False)
    reuse = partial(panel, True)
    local = partial(panel, True, True)
    for first, second in zip(separate(), reuse(), strict=True):
        if max_delta(first[1], second[1]) or max_delta(first[2], second[2]):
            raise ValueError("Sharing the design changed results")
    return dict(
        projections=len(jobs),
        separate_vs_shared=paired(separate, reuse, args.warmup, args.iterations),
        shared_vs_batched=paired(reuse, local, args.warmup, args.iterations),
        peak_traced_bytes={
            key: peak_bytes(fn)
            for key, fn in zip(
                ("separate", "shared", "batched"), (separate, reuse, local), strict=True
            )
        },
    )


def record(errors, key, delta):
    row = errors.setdefault(key, dict(count=0, max_abs={}))
    row["count"] += 1
    maxima = row["max_abs"]
    for name, value in delta.items():
        maxima[name] = max(maxima.get(name, 0), value)


def long_series(smiles, frames, budget, loaded, weights, args):
    """Compare dense and blocked reductions on identical inputs for one molecule."""
    import numpy as np

    import chemistry
    from bonded_profiles import models, tabulate
    from molzoo.general_ff import projection

    text = tabulate.mapped(smiles)
    folder = args.kit / h.COMPACT / "weights"
    mol, g = next(models.graphs([text], folder, loaded[0][2][0]))
    coeff = models.predict(loaded[0][0], g)
    initial = chemistry.coordinates(mol, SEED)
    xyz = initial + np.random.default_rng(SEED).normal(0, NOISE, (frames, *initial.shape))
    plan = projection.calibration_plan(g, frames, matrix_budget=budget)
    if plan["blocks"] < 2:
        raise ValueError("Pass enough frames to exceed the calibration budget")
    # The cubane design fits in 4 MiB, but its 108 physical torsions still
    # expand during force assembly. The dense baseline must allow both costs.
    if smiles == CUBANE and plan["dense_matrix_bytes"] > budget:
        raise ValueError("Expected cubane blocking to be driven by geometry alone")
    limit = max(plan["dense_matrix_bytes"], frames * plan["workspace_bytes_per_frame"])
    dense_plan = projection.calibration_plan(g, frames, matrix_budget=limit)
    if dense_plan["blocks"] != 1:
        raise ValueError("Expected an unblocked dense reference")

    def run(fn, budget):
        view = projection.Ensemble(g, xyz, matrix_budget=budget)
        return fn(view)

    rows = []
    iterations = args.iterations
    for profile in ("gaff2", "opls-aa"):
        for name, cal, _, fn in methods(g, coeff, profile, loaded, weights):
            if not cal:
                continue
            dense = partial(run, fn, limit)
            blocked = partial(run, fn, plan["matrix_budget"])
            error = compare(dense, blocked, profile, xyz, True)
            rows.append(
                dict(
                    projection=name,
                    profile=profile,
                    max_abs=error,
                    peak_traced_bytes=dict(dense=peak_bytes(dense), blocked=peak_bytes(blocked)),
                    **paired(dense, blocked, args.warmup, iterations),
                )
            )
    return dict(
        smiles=smiles,
        seed=SEED,
        noise_std_A=NOISE,
        atoms=len(g.z),
        parameters=g.width,
        proper_paths=len(g.proper.index),
        proper_groups=g.proper.count,
        readout="joint",
        batched=False,
        plan=plan,
        dense_plan=dense_plan,
        tolerance=TOLERANCE,
        iterations=iterations,
        warmup=args.warmup,
        before="dense",
        after="blocked",
        memory="tracemalloc peak, excluding preloaded weights and untracked native buffers",
        quantiles=[0.25, 0.50, 0.75],
        rows=rows,
    )


def run(args):
    # Reduce variance from OS compaction on matrices spanning many pages.
    # These process settings apply equally to the frozen and new code paths.
    os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")
    os.environ["BLIS_NUM_THREADS"] = "1"
    h.initialize(args)
    classical, compact = args.kit / h.CLASSICAL, args.kit / h.COMPACT
    import numpy as np

    import chemistry
    from bonded_profiles import models, separated_export, tabulate
    from molzoo.general_ff import (
        assets,
        bond_moments,
        calibration,
        moment_projection,
        physics,
        projection,
        separated,
    )
    from molzoo.general_ff.validation import digest

    metadata = dict(
        environment=dict(
            h.environment(args), NUMPY_MADVISE_HUGEPAGE=os.environ["NUMPY_MADVISE_HUGEPAGE"]
        ),
        source_sha256={
            Path(m.__file__).name: digest(m.__file__)
            for m in (bond_moments, calibration, physics, projection, moment_projection, separated)
        },
        benchmark_sha256=digest(__file__),
    )
    weights = assets.Models(args.kit)
    if args.long_series:
        loaded = separated_export.load(classical / "models", "joint")
        return dict(
            **metadata,
            long_series=long_series(
                SMILES[1], args.frames, calibration.MATRIX_BUDGET, loaded, weights, args
            ),
            high_symmetry=long_series(CUBANE, 128, 4 << 20, loaded, weights, args),
        )
    archive = {k: separated_export.load(classical / "models", k) for k in ("spice", "joint")}
    texts = [tabulate.mapped(smi) for smi in SMILES]
    graphs = models.graphs(texts, compact / "weights", archive["spice"][0][2][0])
    cases, errors, timings, block_errors, shared_rows = [], {}, [], {}, []
    rng = np.random.default_rng(SEED)
    frame_counts = sorted({2, args.frames})
    for smi, (mol, g) in zip(SMILES, graphs, strict=True):
        initial = chemistry.coordinates(mol, SEED)
        x = initial + rng.normal(0, NOISE, (args.frames, *initial.shape))
        cases.append(dict(smiles=smi, atoms=len(g.z), parameters=g.width, timed=smi in TIMED))
        coeffs = {name: models.predict(data[0][0], g) for name, data in archive.items()}
        jobs = []
        for n in frame_counts:
            batched = projection.Ensemble(g, x[:n], batched=True)
            for profile in ("gaff2", "opls-aa"):
                for readout, loaded in archive.items():
                    for method, cal, b, a in methods(g, coeffs[readout], profile, loaded, weights):
                        key = method + ("_calibrated" if cal else "")
                        xyz = x[:n] if cal else None
                        before, after = partial(b, xyz), partial(a, xyz)
                        record(errors, key, compare(before, after, profile, x[:n], cal))
                        if cal:
                            record(
                                block_errors,
                                key,
                                compare(before, partial(a, batched), profile, x[:n], cal),
                            )
                            if n == args.frames:
                                jobs.append(a)
                        if smi in TIMED and n == args.frames and readout == "joint":
                            timings.append(
                                dict(
                                    smiles=smi,
                                    profile=profile,
                                    projection=key,
                                    **paired(before, after, args.warmup, args.iterations),
                                )
                            )
            del batched
        if smi in TIMED:
            shared_rows.append(dict(smiles=smi, **shared(g, x, jobs, args)))
    return dict(
        **metadata,
        sample=dict(
            seed=SEED,
            noise_std_A=NOISE,
            frames=frame_counts,
            molecules=cases,
            readouts=list(archive),
            profiles=["gaff2", "opls-aa"],
        ),
        numerical=dict(
            tolerance=TOLERANCE, projections=errors, batched_projection_only=block_errors
        ),
        shared=dict(
            scope="same inputs, two readouts, both profiles and all three calibrations",
            frames=args.frames,
            iterations=args.iterations,
            warmup=args.warmup,
            quantiles=[0.25, 0.50, 0.75],
            memory="tracemalloc peak, excluding preloaded weights and untracked native buffers",
            rows=shared_rows,
        ),
        timing=dict(
            scope="projection only, precomputed graph and readout coefficients",
            before="frozen research kit",
            after="molzoo.general_ff",
            readout="joint",
            frames=args.frames,
            warmup=args.warmup,
            iterations=args.iterations,
            order="alternating",
            quantiles=[0.25, 0.50, 0.75],
            speedup="median(before_ms) / median(after_ms)",
            rows=timings,
        ),
    )


def main():
    parser = h.parser(__doc__)
    parser.add_argument("--frames", type=int)
    parser.add_argument("--iterations", "--repeats", type=int)
    parser.add_argument("--warmup", type=int)
    parser.add_argument(
        "--long-series",
        action="store_true",
        help="Compare dense and blocked fits (~325 MB at 193 frames) and 128 cubane frames.",
    )
    args = parser.parse_args()
    if args.frames is None:
        args.frames = 193 if args.long_series else 24
    if args.iterations is None:
        args.iterations = 3 if args.long_series else 21
    if args.warmup is None:
        args.warmup = 1 if args.long_series else 3
    if args.iterations < 1 or args.frames < 2 or args.warmup < 0:
        parser.error("Need at least two frames, positive iterations and nonnegative warmup")
    if args.out and args.out.resolve().is_relative_to(args.kit.resolve()):
        parser.error("Write the report outside the research kit")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
    h.finish(run(args), args)


if __name__ == "__main__":
    main()
