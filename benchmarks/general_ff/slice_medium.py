"""Copy only the parameter files needed by an offline Medium export request."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

import export_system as api


def select(request, weights, model):
    raw = request.read_bytes()
    spec = json.loads(raw, object_pairs_hook=api.unique)
    if model not in api.MEDIUM:
        raise ValueError("Only Medium has this file layout")
    api.choose(
        spec, model, has_input=spec.get("profile") == api.FULL if isinstance(spec, dict) else False
    )
    folder = api.checkpoint(weights, model)
    with api.scripts():
        from medium.shards import counts, names

        if spec["profile"] == api.TABLE:
            from medium.charge_table import selection
        else:
            from medium.deploy import selection

        elements, profile = selection(spec, model)
        keys = names(elements, profile)
        number = counts(elements, profile)
    manifest = json.loads((folder / "manifest.json").read_bytes(), object_pairs_hook=api.unique)
    if (
        api.digest(folder / "manifest.json") != api.B8M
        or manifest["arm"] != "b8m"
        or (folder / "manifest.sha256").read_text().split() != [api.B8M, "manifest.json"]
    ):
        raise ValueError("Unrecognized Medium package")
    data = {k: manifest["files"][k] for k in keys}
    if number != sum(v["parameters"] for v in data.values()):
        raise ValueError("Inconsistent retained parameter count")
    result = dict(
        model=model,
        request=hashlib.sha256(raw).hexdigest(),
        profile=profile,
        elements=elements,
        source=manifest["source"],
        manifest=api.B8M,
        parameters=manifest["parameters"],
        retained=number,
        all_bytes=manifest["all_bytes"],
        bytes=sum(v["bytes"] for v in data.values()),
        selected={k: v["sha256"] for k, v in data.items()},
    )
    if profile == "response":
        result.update(response=api.ALPHA, response_bytes=(weights / "response.pt").stat().st_size)
    return result


def extract(request, weights, model, out):
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    plan = select(request, weights, model)
    out.parent.mkdir(parents=True, exist_ok=True)
    src = weights / "b8m"
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage = Path(tmp) / "weights"
        dest = stage / "b8m"
        dest.mkdir(parents=True)
        for k, expected in {**plan["selected"], "manifest.json": api.B8M}.items():
            if (src / k).is_symlink() or not (src / k).is_file():
                raise ValueError("Missing local weight file " + k)
            shutil.copyfile(src / k, dest / k)
            if api.digest(dest / k) != expected:
                raise ValueError("Changed source file " + k)
        (dest / "manifest.sha256").write_text(api.B8M + "  manifest.json\n")
        if "response" in plan:
            extra = weights / "response.pt"
            if extra.is_symlink():
                raise ValueError("Missing local response weights")
            shutil.copyfile(extra, stage / "response.pt")
            if api.digest(stage / "response.pt") != api.ALPHA:
                raise ValueError("Changed response weights")
        with api.scripts():
            from medium.shards import load

            _, check = load(dest, plan["elements"], plan["profile"], expected_hash=api.B8M)
        if (
            check["used"] != plan["selected"]
            or check["retained"] != plan["retained"]
            or check["bytes"] != plan["bytes"]
        ):
            raise ValueError("Incomplete slice")
        (stage / "selection.json").write_text(json.dumps(plan, indent=2, allow_nan=False) + "\n")
        if out.exists() or out.is_symlink():
            raise FileExistsError(out)
        os.rename(stage, out)
    return plan


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("request", type=Path)
    p.add_argument("output", type=Path, nargs="?", help="New weights directory, omitted for --plan")
    p.add_argument("--model", choices=api.MEDIUM, default="b8m")
    p.add_argument(
        "--weights", type=Path, default=Path(__file__).resolve().parent.parent / "weights"
    )
    p.add_argument(
        "--plan", action="store_true", help="Print the read set without copying model parameters"
    )
    a = p.parse_args()
    if (a.output is None) != a.plan:
        p.error("Provide an output directory or --plan")
    import torch

    torch.set_num_threads(1)
    try:
        result = (
            select(a.request, a.weights, a.model)
            if a.plan
            else extract(a.request, a.weights, a.model, a.output)
        )
    except (ValueError, KeyError, OSError, RuntimeError) as err:
        p.error(str(err))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
