"""Shared setup for isolated comparisons against the signed research kit."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CLASSICAL = "general-ff-classical"
COMPACT = "general-ff-compact-v2"
RUNTIME = "molpy-runtime"
PINS = {
    CLASSICAL: "7f5bb91affb4ae2a576ba894466bebb3bf4b6da37db4c9026897a45513f34116",
    COMPACT: "edabea3f57f22d072abff57e567b6f715d449c4178c2d22f910c4feb4d14b8b5",
    RUNTIME: "15a185fd88bc9aa925e80770599f986afed0b801c69c0b508fa9e224b6f0b89b",
}
THREADS = dict(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def parser(doc):
    p = argparse.ArgumentParser(description=doc)
    p.add_argument("--kit", required=True, type=Path, help="Frozen r2 research release")
    p.add_argument("--src", type=Path, help="Parent of the engineering molzoo directory")
    p.add_argument("--runtime", type=Path, help="Use this verified MolPy for both implementations")
    p.add_argument("--out", type=Path, help="Save the report as JSON (default stdout)")
    return p


def setup(args):
    """Authenticate both releases before importing any model or chemistry code."""
    from ff import PackageRoots

    os.environ.update(THREADS, PYTHONDONTWRITEBYTECODE="1")
    sys.dont_write_bytecode = True
    args.kit = args.kit.resolve(strict=True)
    args.src = (args.src or HERE.parents[2] / "src").resolve(strict=True)
    args.runtime = (args.runtime or args.kit / RUNTIME).resolve(strict=True)
    if args.out:
        dest = args.out.resolve()
        if any(dest.is_relative_to(p) for p in (args.src, args.kit, args.runtime)):
            raise ValueError("Write reports outside the runtime, kit and source tree")
        dest.parent.mkdir(parents=True, exist_ok=True)
    for root, pin in PINS.items():
        folder = args.kit / root
        sums = folder / "SHA256SUMS"
        if sha(sums) != pin:
            raise ValueError(f"Unexpected {sums}")
        expected = {sums}
        for line in sums.read_text().splitlines():
            stamp, name = line.split("  ", 1)
            file = folder / name
            if not file.resolve().is_relative_to(folder) or sha(file) != stamp:
                raise ValueError(f"Changed {file}")
            expected.add(file)
        for file in folder.rglob("*"):
            if file.is_symlink() or (not file.is_dir() and file not in expected):
                raise ValueError(f"Unexpected file in frozen directory {file}")
    sys.meta_path.insert(0, PackageRoots(args.src, args.runtime))
    sys.path[:0] = [str(args.src)]
    from molzoo.general_ff import assets

    if not Path(assets.__file__).resolve().is_relative_to(args.src):
        raise ValueError("Unexpected compiler module")
    assets.verify_runtime(args.runtime)
    sys.path.insert(0, str(args.runtime))
    args.fingerprint = fingerprint(args)


def initialize(args):
    """Keep path setup for the frozen implementation out of the library."""
    setup(args)
    classical = args.kit / CLASSICAL
    compact = args.kit / COMPACT
    sys.path.insert(0, str(classical))
    import classical_ff

    classical_ff.prepare(compact)
    import molpy
    import torch

    from bonded_profiles import tabulate
    from molzoo import general_ff

    for mod, root in (
        (molpy, args.runtime),
        (classical_ff, classical),
        (tabulate, classical),
        (general_ff, args.src),
    ):
        if not Path(mod.__file__).resolve().is_relative_to(root):
            raise ValueError(f"Wrong module origin {mod.__file__}")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def fingerprint(args):
    root = args.src / "molzoo" / "general_ff"
    files = {str(p.relative_to(root)): sha(p) for p in sorted(root.rglob("*.py"))}
    return dict(
        engineering_sha256=hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(),
        runtime_manifest_sha256=sha(args.runtime / "SHA256SUMS"),
        molpy_binary_sha256=sha(args.runtime / "molpy" / "_core.abi3.so"),
        harness_sha256=sha(__file__),
        launcher_sha256=sha(HERE / "ff.py"),
        script_sha256=sha(sys.argv[0]),
        ordinary_sha256=sha(HERE / "ordinary.json"),
    )


def environment(args):
    import molpy
    import numpy as np
    import scipy
    import torch

    cpu = platform.processor()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        cpu = next(
            (
                s.split(":", 1)[1].strip()
                for s in cpuinfo.read_text().splitlines()
                if s.startswith("model name")
            ),
            cpu,
        )
    return dict(
        cpu=cpu,
        affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else [],
        platform=platform.platform(),
        python=platform.python_version(),
        torch=torch.__version__,
        numpy=np.__version__,
        scipy=scipy.__version__,
        molpy=molpy.__version__,
        threads=THREADS,
        torch_threads=torch.get_num_threads(),
        torch_interop=torch.get_num_interop_threads(),
        research_manifests=PINS,
        close_pair=hasattr(molpy.Box, "has_close_pair"),
        **args.fingerprint,
    )


def finish(report, args):
    if fingerprint(args) != args.fingerprint:
        raise ValueError("Source, inputs or runtime changed during measurement")
    raw = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.out:
        args.out.write_text(raw)
    else:
        print(raw, end="")


def export(args, request, target, calibration=None):
    from bonded_profiles import moment_export, separated_export, tabulate

    fn = {"standard": tabulate, "moments": moment_export, "separated": separated_export}
    return fn[target.projection].export(
        request,
        args.kit / COMPACT / "weights",
        args.kit / CLASSICAL / "models",
        target.profile,
        calibration,
        readout=target.readout,
    )


def ordinary():
    if sha(HERE / "ordinary.json") != (
        "1924cd2cf7917cf3794a8859202f30ce07d26b305190c8579456f426e85f8377"
    ):
        raise ValueError("Unexpected panel checksum")
    texts = json.loads((HERE / "ordinary.json").read_bytes())
    if len(texts) != 96 or len(set(texts)) != len(texts):
        raise ValueError("Changed panel")
    return texts


def named(texts):
    return {"templates": {f"m{i:04}": s for i, s in enumerate(texts)}}


def example(args):
    folder = args.kit / CLASSICAL / "examples"
    return tuple(json.loads((folder / f"{k}.json").read_bytes()) for k in ("topology", "poses"))


def repeated(poses, copies):
    return {
        "instances": [
            {
                "template": row["template"],
                "atoms": [[i, z, x, y, v + 20 * k] for i, z, x, y, v in row["atoms"]],
            }
            for k in range(copies)
            for row in poses["instances"]
        ]
    }


def calibration(poses):
    """Deterministic small distortions for a solver regression, without reference labels."""
    import numpy as np

    result = {}
    for row in poses["instances"]:
        xyz = np.array([a[2:] for a in sorted(row["atoms"])])
        result[row["template"]] = [(s * xyz).tolist() for s in (0.995, 1, 1.002)]
    return result


def max_delta(left, right):
    """Require matching schemas including discrete labels. Compare every scalar."""
    import math

    if isinstance(left, dict):
        if not isinstance(right, dict) or left.keys() != right.keys():
            raise ValueError("Changed table fields")
        return max((max_delta(v, right[k]) for k, v in left.items()), default=0.0)
    if isinstance(left, (tuple, list)):
        return max((max_delta(a, b) for a, b in zip(left, right, strict=True)), default=0.0)
    if isinstance(left, float):
        d = abs(left - right)
        if not math.isfinite(d):
            raise ValueError("Nonfinite comparison")
        return float(d)
    if left != right or type(left) is not type(right):
        raise ValueError(f"Changed discrete values {left!r} and {right!r}")
    return 0.0
