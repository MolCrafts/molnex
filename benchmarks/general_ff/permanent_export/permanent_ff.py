"""Compile a physical permanent table or render a saved table for native LAMMPS."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def setup():
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(k, "1")
    src = HERE / "src" if (HERE / "src").is_dir() else HERE.parent
    parts = ("", "amoeba", "response", "penetration", "periodic", "scaling", "routed")
    sys.path[:0] = [str(src / k) for k in parts]
    import torch

    torch.set_num_threads(1)


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--request", type=Path, help="Template and switch JSON")
    source.add_argument(
        "--from-tables", type=Path, help="Read parameters.json from a previously exported directory"
    )
    source_weights = p.add_mutually_exclusive_group()
    source_weights.add_argument("--kit", type=Path, help="Unpacked v3 kit containing weights/b8m")
    source_weights.add_argument("--weights", type=Path, help="Previously created subset directory")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--plan", action="store_true", help="Print subnetwork files and parameter counts"
    )
    mode.add_argument("--slice", type=Path, help="Write only the required parameter files")
    mode.add_argument("--tables", type=Path, help="Write reusable topology tables")
    mode.add_argument(
        "--out", type=Path, help="Write an engine directory, also preserving the table"
    )
    p.add_argument("--geometry", type=Path, help="JSON listing individual molecular instances")
    p.add_argument(
        "--engine",
        choices=("stock", "graph"),
        help="stock for rigid bodies, graph for internal forces with the extension",
    )
    a = p.parse_args(argv)
    if a.from_tables is not None:
        if a.out is None or a.kit is not None or a.weights is not None:
            p.error("--from-tables needs --out and cannot read any model files")
    elif a.kit is None and a.weights is None:
        p.error("--request needs --kit or --weights")
    if a.out is not None:
        if a.geometry is None or a.engine is None:
            p.error("--out requires --geometry and --engine")
    elif a.geometry is not None or a.engine is not None:
        p.error("--geometry and --engine are only for --out")
    return a


def produce(a, folder):
    from permanent_export import tables, topology

    if a.from_tables is not None:
        top, data, token = tables.read(a.from_tables)
        calls = 0
    else:
        from permanent_export import infer

        top = topology.decode(topology.load(a.request))
        source = (
            infer.Source(a.kit / "weights", HERE / "weights")
            if a.kit is not None
            else infer.Source(a.weights, a.weights)
        )
        info = infer.plan(top, source)
        if a.plan:
            return info
        if a.slice is not None:
            infer.copy_subset(source, info, folder)
            return info
        if a.geometry is not None:
            from permanent_export import coordinates

            structure = topology.load(a.geometry)
            coordinates.bind(top, structure)
        model, extra = infer.restore(top, source, info)
        data = infer.predict(top, model, extra)
        del model, extra
        calls = data["graph_evaluations"]
        token = None
    stamp = tables.write(folder, top, data)
    if token is not None and token != stamp:
        raise ValueError("Table serialization changed")
    summary = dict(
        parameters=stamp,
        graphs=len(top.templates),
        graph_evaluations_this_call=calls,
        branch=top.profile,
        nh2=top.enabled,
        network_calls_per_step=0,
    )
    if a.out is not None:
        from permanent_export import render

        if a.from_tables is not None:
            structure = topology.load(a.geometry)
        details = render.render(folder, top, data, structure, a.engine, stamp)
        summary.update(
            instances=len(details["instances"]),
            engine=a.engine,
            requires_extension=details["requires_extension"],
            forces=details["forces"],
        )
    return summary


def execute(a):
    dest = a.out or a.slice or a.tables
    if dest is None:
        return produce(a, None)
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        folder = Path(tmp) / "output"
        folder.mkdir()
        result = produce(a, folder)
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        folder.rename(dest)
    return result


def main(argv=None):
    args = parse(argv)
    setup()
    try:
        print(
            json.dumps(execute(args), ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2)
        )
    except (OSError, ValueError, KeyError, TypeError, OverflowError) as exc:
        raise SystemExit(f"Cannot export. {exc}") from exc


if __name__ == "__main__":
    main()
