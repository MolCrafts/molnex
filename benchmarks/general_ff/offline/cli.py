"""Slice B8-M once per system and generate engine files. The MD run uses no network."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

BASE = "8cafd3f977f7c2135bc3fcc7345cc0038124b968cbf0d30903fc7834be78b055"
HERE = Path(__file__).resolve().parent
BOX_FIELDS = {"box_A", "steps", "save_every", "templates"}
SETTINGS = {"short_range", "permanent_rank", "polarization", "penetration"}


def box_request(req):
    """Map a single user-facing schema onto one verified periodic writer."""
    if not isinstance(req, dict) or set(req) != BOX_FIELDS | SETTINGS:
        raise ValueError("Provide all periodic settings and no solver overrides")
    rank = req["permanent_rank"]
    if (
        type(rank) is not int
        or rank not in (0, 1, 2)
        or req["penetration"] is not True
        or type(req["polarization"]) is not bool
        or req["short_range"] not in ("27A", "30A", "60A")
        or (req["short_range"] == "60A" and rank != 2)
    ):
        raise ValueError("Unsupported periodic switches or readout")
    if rank or req["polarization"]:
        return "amoeba-pme", req
    return "ewald", dict(
        {k: req[k] for k in sorted(BOX_FIELDS)}, mode="static", method="molecular", solver="ewald"
    )


def charge(a, req):
    import export_system as api
    import slice_medium

    if api.B8M != BASE or not isinstance(req, dict) or req.get("profile") != api.TABLE:
        raise ValueError("This entry requires the R1 charge-table package and a mapped ID request")
    if a.model == "24A":
        import charges24

        return charges24.execute(a.request, a.weights, output=a.out, subset=a.slice)
    model = {"R1": "b8m", "physical": "b8m-physical"}[a.model]
    if a.out is not None:
        return api.build_system(a.request, a.weights, model, a.out)
    if a.slice is not None:
        return slice_medium.extract(a.request, a.weights, model, a.slice)
    return slice_medium.select(a.request, a.weights, model)


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument(
        "target",
        choices=("charge", "cloud", "electrostatics", "cluster", "box", "extended-box", "flexible"),
        help="Mapped charges, static tables, finite clusters and periodic systems",
    )
    p.add_argument("request", type=Path, help="JSON request. See the requests/ examples.")
    p.add_argument(
        "--model",
        choices=("R1", "physical", "24A"),
        help="Charge-only selection. Defaults to R1 effective point charges.",
    )
    p.add_argument(
        "--weights", type=Path, default=HERE / "weights", help="Full or pre-sliced weight directory"
    )
    option = p.add_mutually_exclusive_group()
    option.add_argument(
        "--quick",
        action="store_true",
        help="With --out, use the tested 36³ order-7 periodic AMOEBA solver.",
    )
    option.add_argument(
        "--compact",
        action="store_true",
        help="With --out, split curve sections and merge equivalent LAMMPS type ranges.",
    )
    output = p.add_mutually_exclusive_group(required=True)
    output.add_argument(
        "--plan", action="store_true", help="List only the files and elements needed"
    )
    output.add_argument(
        "--slice", type=Path, help="Copy only selected weight files into this new directory"
    )
    output.add_argument("--out", type=Path, help="Write parameter files to this new directory")
    p.add_argument(
        "--axes",
        choices=("auto", "graph", "projected"),
        help="Finite single points. Preserve graph axes where possible (auto), "
        "require them (graph), or reproduce the older rigid projection (projected).",
    )
    a = p.parse_args(argv)
    if a.axes is not None and (a.out is None or a.target not in ("cluster", "electrostatics")):
        p.error("--axes requires a finite cluster or electrostatics --out request")
    if a.quick and (a.out is None or a.target not in ("box", "extended-box", "flexible")):
        p.error("--quick requires a periodic --out request")
    if a.compact and (a.out is None or a.target not in ("cluster", "electrostatics")):
        p.error("--compact requires a finite table deck and --out")
    if a.target != "charge" and a.model is not None:
        p.error("--model applies to charge only")
    if a.target == "charge" and a.model is None:
        a.model = "R1"
    return a


def unique(items):
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("Duplicate JSON key")
    return obj


def execute(a):
    req = json.loads(a.request.read_bytes(), object_pairs_hook=unique)
    if not isinstance(req, dict):
        raise ValueError("A JSON object is required")
    output = a.out or a.slice
    if output is not None and (output.exists() or output.is_symlink()):
        raise FileExistsError(output)
    single = (
        a.target in ("cluster", "electrostatics")
        and a.out is not None
        and "molecules" in req
        and req.get("steps", 0) == 0
    )
    mode = getattr(a, "axes", None)
    if mode is not None and not single:
        raise ValueError("--axes requires a finite single point with coordinates")
    if a.target == "charge":
        return charge(a, req)
    if a.target == "cluster":
        if req.get("short_range") == "65A" and (
            req.get("steps") != 0 or req.get("profile") != "gas16"
        ):
            raise ValueError("The 65A evaluation in this distribution uses gas16 single points")
        if req.get("short_range") == "78A":
            from offline import matched as export
        else:
            from rank_cluster import export
    elif a.target == "electrostatics":
        if a.compact and "molecules" not in req:
            raise ValueError("Curve sections require a finite configuration")
        from rank_coulomb import export
    elif a.target == "flexible":
        if "scale14" in req:
            from native_torsion import export
        else:
            from native_flexible import export

        return export.execute(a.weights, req, output, slice_only=a.slice is not None, quick=a.quick)
    elif a.target == "extended-box":
        from extended_box import export
    elif a.target == "cloud":
        from static_cloud import export
    elif a.target == "box":
        backend, translated = box_request(req)
        if backend == "ewald":
            if a.quick:
                raise ValueError("The quick option applies to AMOEBA PME")
            from native_release.export import execute as static

            return static(
                a.weights, translated, req["short_range"], output, slice_only=a.slice is not None
            )
        from rank_box import export
    else:
        raise ValueError("Unknown target")
    if single:
        from offline import graph_axes

        return graph_axes.generate(
            export, a.weights, req, output, mode=mode or "auto", sections=a.compact
        )
    if a.compact or a.quick:
        from offline.outputs import generate

        return generate(export, a.weights, req, output, sections=a.compact)
    return export.execute(a.weights, req, output, slice_only=a.slice is not None)


def main():
    a = parse()
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(k, "1")
    src = HERE / "src"
    paths = ("", "amoeba", "response", "penetration", "periodic", "scaling", "routed")
    sys.path[:0] = [str(src / k) for k in paths]
    import torch

    torch.set_num_threads(1)
    try:
        result = execute(a)
    except (ValueError, OSError, KeyError, TypeError, RuntimeError) as exc:
        raise SystemExit(f"Cannot build the requested system. {exc}") from exc
    print(json.dumps(result, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
