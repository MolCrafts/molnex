"""Extend the signed 61 CPU package. No code from this utility runs in LAMMPS."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = "b44d0cac7fd20f03564f05334dfe82a19edd5203cee8a5416d54ca58bbbf7fc7"
PATHS = ("", "amoeba", "response", "penetration", "periodic", "scaling", "routed")


def register(base):
    manifest = (base / "SHA256SUMS").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != BASE:
        raise ValueError("Need the original general-ff-61-tables package")
    for line in manifest.decode().splitlines():
        sha, key = line.split("  ", 1)
        if key.startswith("src/") and hashlib.sha256((base / key).read_bytes()).hexdigest() != sha:
            raise ValueError("Modified base module " + key)
    sys.path[:0] = [str(HERE / "src"), *(str(base / "src" / k) for k in PATHS)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("request", type=Path)
    p.add_argument("--base", type=Path, default=HERE.parent / "tables61")
    p.add_argument("--weights", type=Path)
    p.add_argument(
        "--quick",
        action="store_true",
        help="Use the 36^3 order-7 PME option tested on these examples",
    )
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--plan", action="store_true")
    group.add_argument("--slice", type=Path)
    group.add_argument("--out", type=Path)
    a = p.parse_args()
    register(a.base.resolve())
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(k, "1")
    import torch

    from native_flexible import export
    from native_tables.export import request

    torch.set_num_threads(1)
    info = export.execute(
        a.weights or a.base / "weights",
        request(a.request),
        a.slice or a.out,
        slice_only=a.slice is not None,
        quick=a.quick,
    )
    print(json.dumps(info, indent=2, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError, TypeError, RuntimeError) as exc:
        raise SystemExit(f"Cannot export this flexible cell. {exc}") from exc
