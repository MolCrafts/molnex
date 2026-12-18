"""Static molecular electrostatics prototype. Run a subcommand in the extracted kit."""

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
    book = json.loads((HERE / "manifest.json").read_bytes())
    for rel, expected in book["files"].items():
        path = HERE / rel
        if not path.resolve().is_relative_to(HERE) or sha(path) != expected:
            raise ValueError("Verification failed for " + rel)
    print("Verified", len(book["files"]), "files")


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

    from compact_response import export, subset
    from permanent_export import topology

    torch.set_num_threads(1)
    if a.command == "render":
        files = export.output(a.table, topology.load(a.geometry), a.out, on=a.motion == "on")
        print(json.dumps(files, sort_keys=True))
    else:
        top = topology.decode(topology.load(a.topology))
        export.supported(top)
        if a.command in ("slice", "plan"):
            import compact_parts

            args = (WEIGHTS, INDEX, top.elements, top.rank, a.variant, a.motion)
            if a.command == "plan":
                print(json.dumps(compact_parts.plan(*args), sort_keys=True))
                return
            model, w = compact_parts.load(*args)
            a.out.mkdir(parents=True)
            token = subset.write(a.out / "subset.pt", model, w, a.motion)
            (a.out / "subset.sha256").write_text(f"{token}  subset.pt\n")
            print(json.dumps(subset.state_count(model, w), sort_keys=True))
        elif a.command == "infer":
            path = a.subset / "subset.pt"
            stamp = sha(path)
            if (a.subset / "subset.sha256").read_text() != stamp + "  subset.pt\n":
                raise ValueError("Altered model")
            model, w, meta = subset.load(path, stamp)
            print(export.write(a.out, export.generate(top, model, w, meta)))
    # Do not silently fall back to a second copy of the graph code.
    for key in ("axes", "network", "predict", "compact_response.export", "deformation.basis"):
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
            sub.add_argument("--variant", choices=("shared", "physical"), required=True)
            sub.add_argument("--motion", choices=("off", "local", "all"), required=True)
        if k == "render":
            sub.add_argument("--motion", choices=("on", "off"), required=True)
    run(p.parse_args())


if __name__ == "__main__":
    main()
