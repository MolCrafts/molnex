"""Rebuild the packaged Medium examples and compare every file and model shard."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import torch


def check(base, target, case, trim):
    sys.path.insert(0, str(base / "src"))
    try:
        import export_system as export
        from slice_medium import extract
    finally:
        sys.path.pop(0)
    if not (base / "proof").is_dir():
        raise ValueError("Supply the unpacked Medium archive using --kit")
    torch.set_num_threads(1)
    catalog = json.loads((base / "proof/catalogue.json").read_bytes())
    if len(catalog) != 15 or (case and case not in catalog):
        raise ValueError(("Unknown case or incomplete catalogue", sorted(catalog)))
    for name, info in catalog.items():
        if case and name != case:
            continue
        request = base / "examples" / (info["example"] + ".json")
        out = target / name
        source = base / "examples/box" if info["kind"] == "system" else None
        model = info["model"]
        with tempfile.TemporaryDirectory() as tmp:
            weights = base / "weights"
            if trim:
                thin = Path(tmp) / "weights"
                plan = extract(request, weights, model, thin)
                weights = thin
            actual = export.build_system(
                request, weights, model, out, source=source, compact=info["compact"]
            )
        sub = actual["subnetwork"]
        if trim and (plan["selected"] != sub["used"] or plan["retained"] != sub["retained"]):
            raise ValueError(("Unexpected shard selection", name))
        if (base / "proof" / (name + ".json")).read_bytes() != (out / "export.json").read_bytes():
            raise ValueError(("Export differs from frozen reference", name))
        for group in ("native", "records"):
            folder = out / group
            observed = {
                p.relative_to(folder).as_posix(): export.digest(p)
                for p in folder.rglob("*")
                if p.is_file()
            }
            if observed != actual[group] or any(
                k.endswith((".pt", ".py", ".so")) for k in observed
            ):
                raise ValueError(("Unexpected file or checksum", name, group))
        print(
            name,
            actual["molecules"],
            actual["inferences"],
            actual["inference_batches"],
            sub["profile"],
            sub["retained"],
            len(actual["native"]),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("target", type=Path)
    p.add_argument("--kit", type=Path, default=Path(__file__).resolve().parent)
    p.add_argument("--case")
    p.add_argument(
        "--slice", action="store_true", help="Physically omit unselected model weight files"
    )
    a = p.parse_args()
    check(a.kit.resolve(), a.target, a.case, a.slice)
