"""Load the periodic reader extension and a verified general-ff-43-tables tree."""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
from pathlib import Path

PARENT = "61bf2ff3a6dea003e2ef53a06bbd63ca933b34f7e63093cf7d5e7a3e50cb142b"


def attach(path):
    tree = path.resolve()
    data = (tree / "SHA256SUMS").read_bytes()
    if hashlib.sha256(data).hexdigest() != PARENT:
        raise ValueError("Use the verified general-ff-43-tables tree")
    for line in data.decode().splitlines():
        sha, relative = line[:64], line[66:]
        if not relative.startswith("src/"):
            continue
        file = tree / relative
        if (
            file.is_symlink()
            or not file.resolve().is_relative_to(tree)
            or hashlib.sha256(file.read_bytes()).hexdigest() != sha
        ):
            raise ValueError(f"Modified compiler dependency {relative}")
    shared = tree / "src"
    sys.path[:0] = [
        str(Path(__file__).resolve().parent / "src"),
        str(shared),
        str(shared / "amoeba"),
        str(shared / "penetration"),
    ]
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    return tree / "weights"


if __name__ == "__main__":
    first = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    first.add_argument("--base", type=Path, required=True)
    args, tail = first.parse_known_args()
    default = attach(args.base)
    if not any(k == "--weights" or k.startswith("--weights=") for k in tail):
        tail.extend(["--weights", str(default)])
    sys.argv[1:] = tail
    from rank_box.export import main

    main()
