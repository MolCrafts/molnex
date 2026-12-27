"""CPU benchmarks for graph compilation, static table reuse and intermolecular sums.

Timings include parsing mapped or ordinary SMILES in all compiler calls. They
exclude correctness checks, simulator execution and persistence except in the
explicit process benchmark. Repeat order rotates among all implementations.
"""

from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import tempfile
import time

import harness as h

PARTS = ("build", "reuse", "electrostatics", "proximity", "process")


def measure(args, name, methods, *, calls=1, **case):
    """Use paired observations, with the first method as the reference."""
    import numpy as np

    values = {method: [] for method in methods}
    order = list(methods)
    for _ in range(args.warmup):
        for fn in methods.values():
            for _ in range(calls):
                fn()
    gc.collect()
    for i in range(args.repeats):
        shift = i % len(order)
        for method in order[shift:] + order[:shift]:
            fn = methods[method]
            start = time.perf_counter_ns()
            for _ in range(calls):
                fn()
            values[method].append((time.perf_counter_ns() - start) / calls / 1e6)
    timings = {}
    baseline = np.asarray(values[order[0]])
    for method, samples in values.items():
        low, mid, high = np.percentile(samples, [25, 50, 75])
        timings[method] = dict(
            median_ms=float(mid),
            p25_ms=float(low),
            p75_ms=float(high),
            speedup=float(np.median(baseline) / mid),
            paired_speedup=float(np.median(baseline / samples)),
            samples_ms=samples,
        )
        if "templates" in case:
            timings[method]["templates_per_s"] = case["templates"] * 1000 / mid
    ms = " ".join(f"{tag}={t['median_ms']:.3f}" for tag, t in timings.items())
    print(f"{name} (ms) {ms}", file=sys.stderr, flush=True)
    return dict(case=case, calls_per_sample=calls, timings=timings)


def builds(args):
    from molzoo.general_ff import Parameterizer, Target
    from molzoo.general_ff.compiler import _prepare
    from molzoo.general_ff.spec import PROFILES, READOUTS
    from molzoo.general_ff.validation import require

    texts = h.ordinary()
    samples = (
        ("one", [texts[9]]),
        ("sixteen", texts[:16]),
        ("panel", texts),
        ("repeats", texts[8:16] * 12),
        ("six_targets", texts),
    )
    results = {}
    for name, values in samples:
        request = h.named(values)
        many = name == "six_targets"
        targets = [Target(r, p) for r in READOUTS for p in PROFILES] if many else [Target("joint")]
        compiler = Parameterizer(args.kit)
        batch = Parameterizer(args.kit, batched=True)
        methods = {
            "research": lambda: {t: h.export(args, request, t) for t in targets},
            "new_session": lambda: Parameterizer(args.kit).build_many(request, targets),
            "warm": lambda: compiler.build_many(request, targets),
            "warm_batched": lambda: batch.build_many(request, targets),
        }
        if many:
            methods["warm_separate"] = lambda: {t: compiler.build(request, t) for t in targets}
        reference = methods["research"]()
        errors = {}
        for method in list(methods)[1:]:
            actual = methods[method]()
            errors[method] = h.max_delta(reference, actual)
            tol = 1e-3 if method == "warm_batched" else 1e-9
            require(errors[method] < tol, f"Table error in {method}")
        atoms = sum(len(r["z"]) for r in reference[targets[0]]["templates"].values())
        sources, _ = _prepare(request["templates"])
        results[name] = measure(
            args,
            name,
            methods,
            templates=len(values),
            atoms=atoms,
            distinct_strings=len(set(values)),
            graphs=len(sources),
            encoded_atoms=sum(s.molecule.n_atoms for s in sources),
            targets=[t.key for t in targets],
            max_table_delta=errors,
        )
    return results


def reuse(args):
    from bonded_profiles import contacts as research_contacts
    from bonded_profiles import render as research_render
    from molzoo.general_ff import Parameterizer, contacts, render
    from molzoo.general_ff.validation import require

    top, poses = h.example(args)
    table = Parameterizer(args.kit).build(top)
    prepared = render.PreparedTable(table)
    results = {}
    for copies in (1, 8, 16):
        data = h.repeated(poses, copies)
        count = len(data["instances"])
        cases = dict(instances=count, atoms=sum(len(v["atoms"]) for v in data["instances"]))
        methods = {
            "research": lambda: research_render.render(table, data),
            "engineering": lambda: render.render(table, data),
            "prepared": lambda: prepared.render(data),
        }
        expected = methods["research"]()
        require(all(fn() == expected for fn in methods.values()), "Changed native deck")
        name = f"render_{count}"
        results[name] = measure(args, name, methods, **cases, identical=True)
        for core in ("lj", "inner"):
            for force in (False, True):
                methods = {
                    "research": lambda: research_contacts.evaluate(table, data, core, force),
                    "engineering": lambda: contacts.evaluate(table, data, core, force),
                    "prepared": lambda: contacts.evaluate(prepared, data, core, force),
                }
                ref = methods["research"]()
                error = max(h.max_delta(ref, fn()) for fn in list(methods.values())[1:])
                require(error < 1e-9, "Changed contact energy or force")
                name = f"{core}_{'forces' if force else 'energy'}_{count}"
                results[name] = measure(
                    args,
                    name,
                    methods,
                    **cases,
                    atom_pairs=int(ref["atom_pairs"]),
                    max_delta=error,
                )
    return results


def electrostatics(args):
    from compact_delivery import parts
    from compact_response import export
    from effective_point import effective
    from molzoo.general_ff.assets import INDEX
    from molzoo.general_ff.electrostatics import MODES, Electrostatics
    from molzoo.general_ff.validation import require
    from permanent_export import topology

    root = args.kit / h.COMPACT
    top, _ = h.example(args)
    examples = root / "examples"
    weights = root / "weights"
    requests = {m: topology.load(examples / m.key / "topology.json") for m in MODES}
    books = {m: topology.load(examples / m.key / "table/parameters.json") for m in MODES}

    def old(m):
        graph = topology.decode(requests[m])
        if m.variant == "effective":
            net = effective.load(weights, INDEX, graph.elements)
            return effective.generate(graph, net)
        net, w = parts.load(weights, INDEX, graph.elements, m.rank, m.variant, m.motion)
        return export.generate(graph, net, w, books[m]["meta"])

    results = {}
    for name, modes in (("effective", MODES[:1]), ("all_modes", MODES)):
        compiler = Electrostatics(args.kit)
        methods = {
            "research": lambda: {m: old(m) for m in modes},
            "new_session": lambda: Electrostatics(args.kit).build_many(top, modes),
            "warm": lambda: compiler.build_many(top, modes),
        }
        expected = {m: books[m] for m in modes}
        errors = {k: h.max_delta(expected, fn()) for k, fn in methods.items()}
        require(max(errors.values()) < 1e-9, "Electrostatic regression")
        results[name] = measure(
            args,
            name,
            methods,
            templates=len(top["templates"]),
            modes=len(modes),
            max_delta=errors,
        )
    return results


def proximity(args):
    """Compare MolPy's native search and the compatibility path on the same build."""
    import math

    import molpy as mp
    import numpy as np

    from molzoo.general_ff import Parameterizer, render
    from molzoo.general_ff.validation import require

    box = mp.Box(mp.core.Cell.undefined())
    if not hasattr(box, "has_close_pair"):
        return dict(skipped="Requires engineering MolPy for the native comparison")
    top, poses = h.example(args)
    table = render.PreparedTable(Parameterizer(args.kit).build(top))
    cutoff = math.nextafter(0.25, math.inf)
    results = {}

    def compare(name, points, overlap, calls):
        def check(fn):
            try:
                fn()
            except ValueError as exc:
                if str(exc) != "Overlapping atoms":
                    raise
                return True
            return False

        def legacy():
            render._check_overlap_legacy(points, box, cutoff)

        def native():
            render._check_overlap(points, box)

        methods = {"compatibility": lambda: check(legacy), "native": lambda: check(native)}
        require(all(f() == overlap for f in methods.values()), f"Overlap mismatch in {name}")
        results[name] = measure(
            args, name, methods, calls=calls, atoms=len(points), overlap=overlap, cutoff_A=cutoff
        )

    for copies in (1, 16, 32):
        _, xyz, _ = table.bind(h.repeated(poses, copies), native_box=False)
        compare(f"mixture_{len(xyz)}", xyz, False, 256 // copies)
    line = np.zeros((1 << 17, 3))
    line[:, 0] = np.arange(len(line)) * 2
    compare("line", line, False, 1)
    rng = np.random.default_rng(140)
    compare("permuted_line", rng.permutation(line), False, 1)
    line[1] = line[0]
    compare("coincident_first_two", line, True, 2)
    # Force a dense projection and the BVH fallback, with an outlier on the long axis.
    grid = np.indices((48, 48)).reshape(2, -1).T
    plane = np.column_stack((np.zeros(len(grid)), grid))
    plane[-1, 0] = 1e6
    compare("plane_outlier", plane, False, 1)
    plane[-1] = [0.25, 0, 0]
    compare("plane_boundary", plane, True, 2)
    return results


def process(args):
    """A new interpreter, one SMILES, weight reads, parameter table and exit."""
    env = dict(os.environ, **h.THREADS)
    env["PYTHONPATH"] = os.pathsep.join((str(args.runtime), str(args.src)))
    frozen = args.kit / h.CLASSICAL / "classical_ff.py"
    launcher = args.src.parent / "ff.py"
    deployed = (
        launcher.is_file()
        and h.sha(launcher) == h.sha(h.HERE / "ff.py")
        and args.runtime == launcher.parent / h.RUNTIME
    )
    commands = {
        "research": [sys.executable, "-B", str(frozen)],
        "engineering": (
            [sys.executable, "-IB", str(launcher)]
            if deployed
            else [sys.executable, "-B", "-m", "molzoo.general_ff", "--kit", str(args.kit)]
        ),
    }

    def invoke(cmd):
        with tempfile.TemporaryDirectory(prefix="molnex-cold-") as tmp:
            proc = subprocess.run(
                [*cmd, "build", "--smiles", "CCO", "--out", "table"],
                env=env,
                cwd=tmp,
                capture_output=True,
                text=True,
                timeout=180,
            )
            if proc.returncode:
                raise RuntimeError(proc.stderr[-1000:])
            return json.loads(proc.stdout)["table"]

    methods = {name: (lambda cmd=cmd: invoke(cmd)) for name, cmd in commands.items()}
    if len({fn() for fn in methods.values()}) != 1:
        raise ValueError("Changed CLI table")
    return measure(
        args, "process", methods, templates=1, standalone=deployed, filesystem_cache="uncontrolled"
    )


def main():
    p = h.parser(__doc__)
    p.add_argument("--part", choices=PARTS, action="append")
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--repeats", type=int, default=9)
    args = p.parse_args()
    if args.repeats < 1 or args.warmup < 0:
        p.error("Choose positive repeats and nonnegative warmup")
    h.initialize(args)
    parts = dict(
        build=builds,
        reuse=reuse,
        electrostatics=electrostatics,
        proximity=proximity,
        process=process,
    )
    result = dict(
        environment=h.environment(args),
        warmup=args.warmup,
        repeats=args.repeats,
        results={k: parts[k](args) for k in args.part or PARTS},
    )
    h.finish(result, args)


if __name__ == "__main__":
    main()
