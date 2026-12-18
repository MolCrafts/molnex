"""Export fixed effective charges for one explicit conformer per molecular template.

No MD process starts here. To work without coordinates, choose export_system.py.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

import export_system as api


def inspect(raw, weights, stamp):
    from conditioned.table import ADAPTER, ADDED, PARENT, parse_reference
    from medium.shards import counts, names

    request = parse_reference(json.loads(raw, object_pairs_hook=api.unique))
    elements = request[1]
    folder = api.checkpoint(weights, "b8m")
    meta = json.loads((folder / "manifest.json").read_bytes(), object_pairs_hook=api.unique)
    keys = names(elements, "effective")
    files = {name: meta["files"][name] for name in keys}
    extra = weights / ADAPTER
    if (
        meta["arm"] != "b8m"
        or meta["source"] != PARENT
        or (folder / "manifest.sha256").read_text().split() != [api.B8M, "manifest.json"]
        or counts(elements, "effective") != sum(r["parameters"] for r in files.values())
        or extra.is_symlink()
        or api.digest(extra) != stamp
    ):
        raise ValueError("Unrecognized parent or adapter")
    plan = dict(
        arm="b8mg",
        request=hashlib.sha256(raw).hexdigest(),
        elements=elements,
        parent=PARENT,
        manifest=api.B8M,
        adapter=stamp,
        adapter_parameters=ADDED,
        selected={"b8m/" + name: r["sha256"] for name, r in files.items()} | {ADAPTER: stamp},
        retained=counts(elements, "effective") + ADDED,
        bytes=sum(r["bytes"] for r in files.values()) + extra.stat().st_size,
    )
    return plan, request


def extract(plan, weights, dest):
    (dest / "b8m").mkdir(parents=True)
    for key, expected in {**plan["selected"], "b8m/manifest.json": api.B8M}.items():
        origin = weights / key
        if origin.is_symlink() or not origin.is_file():
            raise ValueError("Missing weight " + key)
        shutil.copyfile(origin, dest / key)
        if api.digest(dest / key) != expected:
            raise ValueError("Changed weight " + key)
    (dest / "b8m/manifest.sha256").write_text(api.B8M + "  manifest.json\n")
    (dest / "selection.json").write_text(json.dumps(plan, indent=2, allow_nan=False) + "\n")


def dispatch(raw, weights, out, action, release):
    import torch

    from conditioned.table import load_model, write_table

    stamp, key, step = release
    plan, request = inspect(raw, weights, stamp)
    if action == "plan":
        if out is not None:
            raise ValueError("Omit output with --plan")
        return plan
    if out is None or out.exists() or out.is_symlink():
        raise ValueError("Choose a new output directory")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        dest = Path(temp) / "result"
        if action == "extract":
            extract(plan, weights, dest)
            result = plan
        elif action == "export":
            model, report = load_model(weights, plan["elements"], api.B8M, stamp, key, step)
            if {"b8m/" + k: v for k, v in report["used"].items()} != {
                k: v for k, v in plan["selected"].items() if k.startswith("b8m/")
            } or sum(a.numel() for a in model.parameters()) != plan["retained"]:
                raise ValueError("Unexpected weight read set")
            with torch.inference_mode():
                result = write_table(dest, raw, model, plan, request)
        else:
            raise ValueError("Unknown action")
        if out.exists() or out.is_symlink():
            raise FileExistsError(out)
        os.rename(dest, out)
    return result


def run(request, weights, out=None, action="export"):
    with api.scripts():
        import torch

        from conditioned.registry import RELEASE

        torch.set_num_threads(1)
        return dispatch(request.read_bytes(), weights, out, action, RELEASE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument(
        "--weights", type=Path, default=Path(__file__).resolve().parent.parent / "weights"
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--extract", action="store_true", help="Keep only the required weights")
    group.add_argument("--plan", action="store_true", help="Show selected layers and sizes")
    args = parser.parse_args()
    action = "plan" if args.plan else "extract" if args.extract else "export"
    try:
        report = run(args.request, args.weights, args.output, action)
    except (OSError, ValueError, OverflowError, TypeError, KeyError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
