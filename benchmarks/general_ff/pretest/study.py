"""Bounded CPU pretest using the frozen distribution and historical fit/dev data only.

Run as an isolated Python process from the signed checkout. The command has
no options for longer training, changing panels or saving a candidate model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
PANEL = "65141f72f5cfdd37ff63139934d7449215d7f6c20af9001b6dab204c0187fab1"
COORDINATES = "27877aa5869412233eb07d93d3547da66b5bb030a1d1f18893484a341f4e66ba"
SCRIPTS = ("PROTOCOL.md", "study.py", "panel.py", "compress.py", "exercise.py", "evaluation.py")


@dataclass(frozen=True)
class Row:
    item: object
    source: object
    graph: object
    labels: object


def load_rows(runtime, items, models):
    from molzoo.general_ff import compiler, schedule
    from molzoo.general_ff.validation import ELEMENTS, require
    from pretest import panel

    entries = list(panel.load(runtime, items))
    sources = [schedule.Source(mapped, mol) for _, mapped, mol, _ in entries]
    graphs = [
        g
        for block in schedule.blocks(sources, 1024)
        for g in compiler._graphs(
            block, models.encoder(ELEMENTS), models.pair_tables[0], 1024, False
        )
    ]
    rows = []
    for item, src, graph, entry in zip(items, sources, graphs, entries, strict=True):
        require(entry[0] == item and graph.z.tolist() == item.row["z"], "Graph order")
        rows.append(Row(item, src, graph, entry[-1]))
    return rows


def _identity(release):
    from molzoo.general_ff import assets
    from molzoo.general_ff.validation import digest, require
    from pretest.symmetry_bench import MANIFEST

    require(digest(release / "SHA256SUMS") == MANIFEST, "Wrong frozen release")
    return dict(
        release=MANIFEST,
        assets=assets.verify(release),
        scripts={name: digest(HERE / name) for name in SCRIPTS},
        context={
            name: digest(HERE.parent / name)
            for name in (
                "chemistry.py",
                "scaffold_registry.py",
                "scaffold_spice.py",
                "reference.py",
                "native_tables/frames.py",
            )
        },
        molpy_binary=digest(release / "molpy-runtime/molpy/_core.abi3.so"),
    )


def _run(args):
    import molpy
    import numpy as np
    import scipy
    import torch

    from molzoo.general_ff import assets
    from molzoo.general_ff.validation import ELEMENTS, encode, require
    from pretest import compress, evaluation, exercise, panel

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    env = dict(
        python=platform.python_version(),
        torch=str(torch.__version__),
        numpy=np.__version__,
        scipy=scipy.__version__,
        molpy=molpy.__version__,
        device="cpu",
        threads=torch.get_num_threads(),
        interop=torch.get_num_interop_threads(),
        affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
    )
    require(
        Path(assets.__file__).resolve().is_relative_to(args.release / "src")
        and Path(molpy.__file__).resolve().is_relative_to(args.release / "molpy-runtime"),
        "Unexpected package origin",
    )
    identity = _identity(args.release)
    models = assets.Models(args.release)
    prior = models.encoder(ELEMENTS)
    teacher = models.head("joint")[0]
    require(
        teacher.primary_fraction == 0.25 and teacher.primary is models.head("spice")[0].primary,
        "Unexpected controls",
    )
    items, proof = panel.select(args.runtime)
    require(
        proof["selection_sha256"] == PANEL and proof["drawn_coordinates_sha256"] == COORDINATES,
        "Registered selection changed",
    )
    print("Geometry and role checks passed", len(items), flush=True)
    fit = load_rows(args.runtime, [i for i in items if i.split == "fit"], models)
    controls, clipped = compress.candidates(teacher, [r.graph for r in fit])
    before = evaluation.describe(controls, prior.size)
    fitted, training = exercise.train(fit, controls)
    candidates = {**controls, **fitted}
    description = evaluation.describe(candidates, prior.size)
    require(
        before == evaluation.describe(controls, prior.size), "Frozen or compressed source changed"
    )
    stamp = hashlib.sha256(encode(description)).hexdigest()
    print("Frozen candidates", len(description), stamp, flush=True)
    engine = exercise.native(args.release, args.stock, fit, candidates)
    # Dev target access starts here, after the weights and all variants are locked.
    dev = load_rows(args.runtime, [i for i in items if i.split != "fit"], models)
    require(len({r.item.key for r in (*fit, *dev)}) == len(items), "Overlapping panels")
    evidence, summary = {}, {}
    for tag in ("spice/fit", "scan/fit", *evaluation.DEV):
        domain, split = tag.split("/")
        rows = [
            r
            for r in (fit if split == "fit" else dev)
            if r.item.domain == domain and r.item.split == split
        ]
        scores = evaluation.score(rows, candidates, models.pair_tables[2])
        evidence[tag] = scores
        summary[tag] = evaluation.summarize(scores)
        require(
            all(
                summary[tag][k] == proof["counts"][tag][j]
                for k, j in (("graphs", "selected"), ("frames", "frames"))
            ),
            f"Coverage {tag}",
        )
        print(tag, summary[tag]["graphs"], summary[tag]["frames"], flush=True)
    decision = evaluation.screen(summary, description)
    require(
        description == evaluation.describe(candidates, prior.size)
        and identity == _identity(args.release),
        "Model, release or code changed",
    )
    return dict(
        schema="general-ff.pretest.v1",
        environment=env,
        identity=identity,
        panel=proof,
        models=description,
        encoder_parameters=prior.size,
        frozen_candidates_sha256=stamp,
        clipped_targets=clipped,
        ridge=compress.RIDGE,
        training=training,
        native=engine,
        fields=evaluation.FIELDS,
        bootstrap=dict(seed=evaluation.SEED, draws=evaluation.REPLICATES),
        summary=summary,
        limits=evaluation.THRESHOLDS,
        screen=decision,
        scores=evidence,
    )


def execute(args):
    """Authenticate the frozen runtime prior to loading any model or MolPy code."""
    for key in ("OMP", "OPENBLAS", "MKL", "BLIS", "RAYON"):
        os.environ[key + "_NUM_THREADS"] = "1"
    sys.path[:0] = [str(HERE.parent), str(HERE.parent / "scaling")]
    from pretest import symmetry_bench

    symmetry_bench.activate(args.release)
    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError(args.output)
    if args.output.resolve().is_relative_to(args.release) or args.output.resolve().is_relative_to(
        args.runtime
    ):
        raise ValueError("Write evidence outside the frozen release and corpora")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".pretest-", dir=args.output.parent) as temp:
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = str(Path(temp) / "torch")
        result = _run(args)
        path = Path(temp) / "result.json"
        path.write_text(json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n")
        os.link(path, args.output)
    print("Readout prescreen", {k: v["eligible"] for k, v in result["screen"].items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--stock", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.release = args.release.resolve(strict=True)
    args.runtime = args.runtime.resolve(strict=True)
    args.stock = args.stock.resolve(strict=True)
    execute(args)


if __name__ == "__main__":
    main()
