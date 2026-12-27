"""Rebuild the signed B5-all MolPy training set from the eight raw MBIS shards.

Supply a new training directory or use --verify-only for a disposable check.
Reuse immutable sources, the historical split,
panel definitions and the base dipole references for the recovery check.
Each stage runs in its own process to bound memory usage.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import scaffold_registry as registry
from large_data import verified
from packed import sha
from train import PANEL, read_json
from train_scale import TRAINING

SRC = Path(__file__).resolve().parents[1]
PREFIX = "general-ff-08-20261212T0949Z"
SCALE = "general-ff-18-20261212T1700Z"
QM_REPORT = "268318cdb9f709d83c1d6b7fcac85d01ec0337c5e943f145104932aae07500f5"


def calibration_inputs(folder):
    """Authenticate the base conformers used by train.audit_dataset at recovery."""
    panel = read_json(verified(folder, "qm/panel.json", PANEL))
    report = read_json(verified(folder, "qm_report.json", QM_REPORT))
    names = [row["uid"] + "_base" for row in panel["records"]]
    refs = report["references"]
    if (
        report["panel"] != PANEL
        or len(names) != len(set(names))
        or set(names) != {key for key in refs if key.endswith("_base")}
    ):
        raise ValueError("Inconsistent dipole references")
    return [verified(folder, f"qm/{name}.npz", refs[name]) for name in names]


def stage(root, runtime, source, indices):
    """Copy the pinned assignments and panel inputs. Never write to a previous run."""
    if root.exists() or root.is_symlink():
        raise FileExistsError(root)
    history = runtime / PREFIX
    references = calibration_inputs(history)
    inputs = {
        history: (
            "split.tsv",
            "split-check.json",
            "qm/panel.json",
            "ion_qm/panel.json",
            *(path.relative_to(history) for path in references),
        ),
        runtime / SCALE: ("external/selection.json", "external/panel.json", "external/points.npz"),
    }
    required = [source / "inventory.json", runtime / PREFIX / "cache/manifest.json"]
    for i in range(8):
        shard = source / f"mbis-{i}"
        required.extend(
            (
                shard / "index.csv",
                shard / "source.json",
                shard / f"mbis_{i}.h5",
                indices / f"mbis_{i}.h5.csv",
            )
        )
    required.extend(folder / name for folder, names in inputs.items() for name in names)
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)
    root.mkdir(parents=True)
    (root / "source").symlink_to(source.resolve(), target_is_directory=True)
    for folder, names in inputs.items():
        for name in names:
            dest = root / name
            dest.parent.mkdir(exist_ok=True)
            shutil.copyfile(folder / name, dest)


def commands(root, runtime, indices, workers):
    """Use the same authenticated adapters as the individual benchmark commands."""
    first = root / "source/mbis-0"
    index = first / "index.csv"
    pool = ("--workers", str(workers))
    yield ("prepare.py", runtime, root / "cache", "--source-dir", first, *pool)
    yield ("check_split.py", root, index, *pool)
    yield ("density_cache.py", root / "cache", root / "density", *pool)
    yield ("shard_census.py", root, index, *pool)
    yield ("extend_density.py", root, index, first / "mbis_0.h5", root / "extra", *pool)
    yield ("scaling/census_all.py", root, indices, *pool)
    yield ("scaling/seal_splits.py", root, indices)
    yield ("scaling/audit_charges.py", root, root / "source", *map(str, range(8)), *pool)
    for i in range(1, 8):
        yield ("scaling/prepare_eligible.py", root, str(i), root / f"source/mbis-{i}", *pool)
    yield ("scaling/seal_training.py", root)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    output = parser.add_mutually_exclusive_group(required=True)
    output.add_argument("root", type=Path, nargs="?", help="New directory to keep for training")
    output.add_argument(
        "--verify-only",
        action="store_true",
        help="Rebuild and verify in a temporary directory, then remove the generated data",
    )
    parser.add_argument("--runtime", type=Path, required=True, help="Path to corpora/runtime")
    parser.add_argument(
        "--source", type=Path, help="Local copy of source/ with mbis-0 through mbis-7"
    )
    parser.add_argument("--indices", type=Path, help="Directory containing mbis_i.h5.csv files")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.verify_only:
        with tempfile.TemporaryDirectory(prefix="molnex-verify-") as work:
            rebuild(Path(work) / "training", args)
    else:
        rebuild(args.root.absolute(), args)


def rebuild(root, args):
    runtime = args.runtime.resolve()
    source = args.source or runtime / SCALE / "source"
    indices = (args.indices or runtime / "census/official-indexes/MBIS").resolve()
    env = os.environ.copy()
    if args.verify_only:
        env["TMPDIR"] = str(root.parent)
    relative = registry.resource(registry.NAME).relative_to(registry.runtime())
    index = Path(env.setdefault("MOLNEX_SCAFFOLD_INDEX", str(runtime / relative)))
    if sha(index) != registry.INDEX:
        raise ValueError("Wrong scaffold registry")
    stage(root, runtime, source, indices)
    python = [sys.executable, "-Bu"]
    if sys.flags.no_site:
        python.append("-S")
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env.setdefault(name, "1")
    for program, *values in commands(root, runtime, indices, args.workers):
        print("Running", program, *values, flush=True)
        subprocess.run([*python, SRC / program, *values], env=env, check=True)
    if sha(root / "training.json") != TRAINING:
        raise ValueError("Training inputs differ from the registered MolPy run")
    print("Verified", "training.json" if args.verify_only else root / "training.json", TRAINING)


if __name__ == "__main__":
    main()
