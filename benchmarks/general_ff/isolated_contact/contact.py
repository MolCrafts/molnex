"""Select an explicit dimer observable and prepare a native LAMMPS single point."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

BASE = "7a0c02337dcdb1bc04be9949245a683be03883abbb05f16f0eb7d707b207524b"
HERE = Path(__file__).resolve().parent


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def setup(kit):
    """The v3 core is shared. Disabled weight files are deliberately never inspected."""
    listing = kit / "SHA256SUMS"
    if digest(listing) != BASE:
        raise ValueError("Use the verified v3 offline kit")
    for record in listing.read_text().splitlines():
        token, name = record.split("  ", 1)
        if name.startswith("src/") and digest(kit / name) != token:
            raise ValueError("Changed v3 source " + name)
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(k, "1")
    modules = ("", "amoeba", "response", "penetration", "periodic", "scaling", "routed")
    # In the standalone archive isolated_contact/ is next to this entry point.
    sys.path[:0] = [str(HERE), *[str(kit / "src" / k) for k in modules]]
    import torch

    torch.set_num_threads(1)


def unique(items):
    if len(dict(items)) != len(items):
        raise ValueError("Repeated JSON field")
    return dict(items)


def request(path):
    req = json.loads(path.read_bytes(), object_pairs_hook=unique)
    if (
        not isinstance(req, dict)
        or set(req) != {"molecules", "steps", "profile"}
        or req["profile"] != "gas16"
        or type(req["steps"]) is not int
        or req["steps"] != 0
        or not isinstance(req["molecules"], list)
        or len(req["molecules"]) != 2
    ):
        raise ValueError("Provide a gas16 dimer with steps=0 and no other physical options")
    return req


def dispatch(mode, req, extra):
    if mode == "J":
        from isolated_contact.electrostatic import External

        return External(extra), dict(req, permanent_rank=2)
    if mode not in ("S", "P"):
        raise ValueError("Select J, S or P explicitly")
    from offline import matched

    return matched, dict(req, **matched.settings(mode == "P"))


def execute(a):
    from offline import graph_axes

    if (a.axes or a.compact) and a.out is None:
        raise ValueError("Axis selection or section compaction requires --out")
    root = a.weights or a.kit / "weights"
    extra = a.weights or HERE / "weights"
    module, req = dispatch(a.mode, request(a.request), extra)
    if a.out is not None:
        return graph_axes.generate(
            module, root, req, a.out, mode=a.axes or "auto", sections=a.compact
        )
    return module.execute(root, req, a.slice, slice_only=a.slice is not None)


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument(
        "--kit", required=True, type=Path, help="Unpacked v3 directory with src/ and SHA256SUMS"
    )
    p.add_argument(
        "mode",
        choices=("J", "S", "P"),
        help="Research Coulomb J, matched static S, or matched mutual P",
    )
    p.add_argument("request", type=Path)
    p.add_argument("--weights", type=Path, help="Use only a previously sliced directory")
    p.add_argument("--axes", choices=("auto", "graph", "projected"))
    p.add_argument("--compact", action="store_true")
    act = p.add_mutually_exclusive_group(required=True)
    act.add_argument("--plan", action="store_true")
    act.add_argument("--slice", type=Path)
    act.add_argument("--out", type=Path)
    a = p.parse_args()
    try:
        setup(a.kit.resolve())
        print(json.dumps(execute(a), allow_nan=False, indent=2))
    except (ValueError, OSError, TypeError, KeyError, RuntimeError) as exc:
        raise SystemExit(f"Cannot prepare this observable. {exc}") from exc


if __name__ == "__main__":
    main()
