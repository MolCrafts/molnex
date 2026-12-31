"""Compile static research tables for native LAMMPS single points."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "src"
WEIGHTS = HERE / "weights"
INDEX = "5b068d596778fdb1d4bb74cf24a6b8dfc30eeb42e03f42b25522bec020b75ab4"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify():
    files = json.loads((HERE / "manifest.json").read_bytes())["files"]
    for rel, expected in files.items():
        path = HERE / rel
        if not path.resolve().is_relative_to(HERE) or sha(path) != expected:
            raise ValueError("Verification failed for " + rel)
    print("Verified", len(files), "files")


def init():
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(k, "1")
    parts = (
        "medium",
        "matched",
        "periodic",
        "penetration",
        "response",
        "transfer",
        "amoeba",
        "interactions",
        "routed",
        "scaling",
        "",
    )
    sys.path[:0] = [str(SRC / k) for k in parts]


def compile_net(a, top):
    from compact_delivery import parts
    from compact_response import subset
    from effective_point import effective

    args = WEIGHTS, INDEX, top.elements, top.rank
    point = a.variant == effective.KEY
    if a.command == "plan":
        if point:
            plan = effective.plan(*args, a.motion)
        else:
            plan = parts.plan(*args, a.variant, a.motion)
        print(json.dumps(plan, sort_keys=True))
        return
    if point:
        net = effective.load(*args, a.motion)
        w = {}
    else:
        net, w = parts.load(*args, a.variant, a.motion)
    a.out.mkdir(parents=True)
    target = a.out / "subset.pt"
    token = effective.write(target, net) if point else subset.write(target, net, w, a.motion)
    (a.out / "subset.sha256").write_text(f"{token}  subset.pt\n")
    print(json.dumps(subset.state_count(net, w), sort_keys=True))


def infer(top, folder):
    import torch

    from compact_response import export, subset
    from effective_point import effective

    path = folder / "subset.pt"
    stamp = sha(path)
    if (folder / "subset.sha256").read_text() != stamp + "  subset.pt\n":
        raise ValueError("Altered model")
    data = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if data["meta"]["schema"] == effective.SCHEMA:
        return effective.generate(top, effective.restore_archive(data))
    if data["meta"]["schema"] != subset.SCHEMA:
        raise ValueError("Unknown model version")
    del data
    return export.generate(top, *subset.load(path, stamp))


def run(a):
    if a.command == "verify":
        verify()
        return
    init()
    if a.command == "overlay":
        from deformation_native import overlay

        overlay.overlay(a.source.resolve(), a.out)
        print("Overlay", a.out)
        return
    import torch

    from compact_response import export
    from effective_point import effective
    from permanent_export import topology

    torch.set_num_threads(1)
    if a.command == "render":
        fmt = topology.load(a.table / "parameters.json")["format"]
        writer = {export.FORMAT: export, effective.FORMAT: effective}.get(fmt)
        if writer is None:
            raise ValueError("Unknown parameter schema")
        files = writer.output(a.table, topology.load(a.geometry), a.out, on=a.motion == "on")
        print(json.dumps(files, sort_keys=True))
    else:
        top = topology.decode(topology.load(a.topology))
        export.supported(top)
        if a.command in ("slice", "plan"):
            compile_net(a, top)
        elif a.command == "infer":
            print(export.write(a.out, infer(top, a.subset)))
    for key in (
        "axes",
        "network",
        "predict",
        "compact_response.export",
        "effective_point.effective",
        "deformation.basis",
    ):
        mod = sys.modules.get(key)
        if mod is not None and not Path(mod.__file__).resolve().is_relative_to(SRC):
            raise ValueError("Unexpected module source for " + key)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_subparsers(dest="command", required=True)
    group.add_parser("verify", help="Check the distributed files against the manifest")
    commands = {
        "overlay": ("source",),
        "plan": ("topology",),
        "slice": ("topology",),
        "infer": ("topology", "subset"),
        "render": ("table", "geometry"),
    }
    for k, args in commands.items():
        sub = group.add_parser(k)
        for arg in args:
            sub.add_argument(arg, type=Path)
        if k != "plan":
            sub.add_argument("--out", type=Path, required=True)
        if k in ("slice", "plan"):
            sub.add_argument(
                "--variant",
                choices=("effective", "physical", "shared"),
                required=True,
                help="effective requires rank 0 and motion off",
            )
            sub.add_argument("--motion", choices=("off", "local", "all"), required=True)
        if k == "render":
            sub.add_argument("--motion", choices=("on", "off"), required=True)
    run(p.parse_args())


if __name__ == "__main__":
    main()
