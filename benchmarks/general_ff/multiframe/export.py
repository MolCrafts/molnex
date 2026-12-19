"""Export graph-only 24A effective charges, with physical subsetting before inference."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

BASE = "8cafd3f977f7c2135bc3fcc7345cc0038124b968cbf0d30903fc7834be78b055"
REVISION = "96cd3a302167a97a3179ced8ef41e2afe82036d6323783596fac5cd3ea39a03e"
WINNER = "r1_alternate75"
HERE = Path(__file__).resolve().parent


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(path, stamp):
    if path.is_symlink() or not path.is_file() or digest(path) != stamp:
        raise ValueError(f"Missing or modified file {path.name}")
    return path


def jsonfile(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False, sort_keys=True) + "\n")


def unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return result


def plan(request, weights):
    from medium import charge_table, shards

    spec = json.loads(request, object_pairs_hook=unique)
    elements, groups = charge_table.parse(spec)
    if spec["profile"] != charge_table.PROFILE:
        raise ValueError("Requires a charge-only request")
    folder = weights / "b8m"
    book = json.loads(verify(folder / "manifest.json", BASE).read_bytes())
    if (folder / "manifest.sha256").read_text().split() != [BASE, "manifest.json"]:
        raise ValueError("Different base weights")
    header = json.loads(verify(weights / "24A/manifest.json", REVISION).read_bytes())
    col = header["tables"][WINNER]
    if (
        header["choice"] != WINNER
        or header["task"] != "24A"
        or header["origin"] != {"base": "r1", "manifest": BASE}
        or col["shape"] != [768]
    ):
        raise ValueError("Different effective head")
    delta = verify(weights / "24A" / (WINNER + ".npy"), col["sha256"])
    keep = shards.names(elements, "effective")
    subset = {k: book["files"][k] for k in keep}
    count = shards.counts(elements, "effective")
    if count != sum(u["parameters"] for u in subset.values()):
        raise ValueError("Incorrect selection")
    info = dict(
        model="B8-M R1 + 24A",
        base=BASE,
        revision=REVISION,
        request=hashlib.sha256(request).hexdigest(),
        elements=list(elements),
        profile="effective",
        selected={k: v["sha256"] for k, v in subset.items()},
        bytes=sum(t["bytes"] for t in subset.values()) + delta.stat().st_size,
        parameters=count,
        full=book["parameters"],
        replaced=768,
        heads=["effective"],
        tables=len(groups),
        neural_calls_per_step=0,
        readout=col["sha256"],
    )
    return spec, groups, info


def copy_slice(root, source, chosen):
    (root / "b8m").mkdir()
    (root / "24A").mkdir()
    for name, h in chosen["selected"].items():
        path = source / "b8m" / name
        shutil.copyfile(verify(path, h), root / "b8m" / name)
        verify(root / "b8m" / name, h)
    for name, h in (
        ("b8m/manifest.json", BASE),
        ("24A/manifest.json", REVISION),
        ("24A/" + WINNER + ".npy", chosen["readout"]),
    ):
        shutil.copyfile(verify(source / name, h), root / name)
        verify(root / name, h)
    (root / "b8m/manifest.sha256").write_text(BASE + "  manifest.json\n")
    jsonfile(root / "selection.json", chosen)


def install(net, path, token):
    import numpy as np
    import torch

    a = np.load(verify(path, token), allow_pickle=False)
    if (
        a.shape != (768,)
        or a.dtype != np.float64
        or not np.isfinite(a).all()
        or net.profile != "effective"
    ):
        raise ValueError("Invalid replacement head")
    block = net.effective.delta
    with torch.no_grad():
        for key, values in ((block.atom, a[:512]), (block.bond[-1], a[512:])):
            if key.bias is not None or key.weight.shape != (1, len(values)):
                raise ValueError("Unexpected model architecture")
            key.weight.copy_(torch.from_numpy(values[None]))
            np.testing.assert_array_equal(key.weight.numpy()[0], values)


def render(root, weights, request, spec, groups, chosen):
    from medium import charge_table, shards

    net, used = shards.load(weights / "b8m", chosen["elements"], "effective", expected_hash=BASE)
    if used["used"] != chosen["selected"] or used["retained"] != chosen["parameters"]:
        raise ValueError("Different active subnetwork")
    install(net, weights / "24A" / (WINNER + ".npy"), chosen["readout"])
    used.update(readout=REVISION, changed_weights=768)
    source = root / "request.json"
    source.write_bytes(request)
    records = root / "records"
    meta = charge_table.write_table(source, spec, records, net, groups, used)
    source.unlink()
    native = root / "native"
    native.mkdir()
    verify(records / "charges.in", meta["engine_files"]["charges.in"]).rename(native / "charges.in")
    result = dict(
        profile=spec["profile"],
        flags=spec["electrostatics"],
        model="b8m",
        variant="charge_table",
        checkpoint="R1",
        readout="24A",
        revision=REVISION,
        weight_manifest=BASE,
        request=chosen["request"],
        units="real",
        subnetwork=used,
        atoms=meta["atoms"],
        charge_sum=meta["charge_sum"],
        molecules=meta["molecules"],
        inferences=meta["inferences"],
        inference_batches=meta["inference_batches"],
        neural_calls_per_step=0,
        native=meta["engine_files"],
        records={k.name: digest(k) for k in sorted(records.iterdir())},
    )
    if result["inferences"] != chosen["tables"] or set(result["native"]) != {"charges.in"}:
        raise ValueError("Wrong number of graph calls or files")
    jsonfile(root / "export.json", result)
    return result


def execute(request, weights, *, output=None, subset=None):
    import torch

    torch.set_num_threads(1)
    raw = request.read_bytes()
    spec, groups, info = plan(raw, weights)
    target = output or subset
    if target is None:
        return info
    if output and subset:
        raise ValueError("Separate export and slicing")
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        dest = Path(tmp) / "out"
        dest.mkdir()
        if subset:
            copy_slice(dest, weights, info)
            result = info
        else:
            result = render(dest, weights, raw, spec, groups, info)
        if target.exists() or target.is_symlink():
            raise FileExistsError(target)
        os.rename(dest, target)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("request", type=Path)
    p.add_argument("--weights", type=Path, default=HERE / "weights")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--plan", action="store_true")
    g.add_argument("--slice", type=Path)
    g.add_argument("--out", type=Path)
    a = p.parse_args()
    src = HERE / "src" if (HERE / "src").is_dir() else HERE.parent
    sys.path[:0] = [
        str(src / k)
        for k in ("", "amoeba", "response", "penetration", "periodic", "scaling", "routed")
    ]
    print(
        json.dumps(
            execute(a.request, a.weights, output=a.out, subset=a.slice), indent=2, allow_nan=False
        )
    )
