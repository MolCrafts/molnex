"""Split a B7 checkpoint once. Assemble a network using only required element files."""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

import torch

from packed import sha
from reference import ELEMENTS, VERSION
from routed.message import ARMS, CORE, DEPTH, PER_BLOCK, WIDTH, Effective, element_set
from train import atomic_save, fingerprint, load_weights, read_json, save_json

FORMAT = "general-ff-effective-1"
NODE = "encoder.node.weight"


def count(arm, elements):
    return (
        CORE
        - WIDTH * (len(ELEMENTS) - len(elements))
        + PER_BLOCK * (len(elements) if arm == "b7e" else 1)
    )


def check_hash(value):
    return (
        isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)
    )


def validate_header(info):
    if (
        info["arm"] not in ARMS
        or info["labels"] != VERSION
        or info["target"] != "effective"
        or not check_hash(info["parent"])
        or not check_hash(info["key"])
        or type(info["step"]) is not int
        or info["step"] <= 0
    ):
        raise ValueError("Incompatible effective-charge checkpoint")


def from_state(state, info):
    validate_header(state)
    for name in ("key", "step", "arm", "parent", "target", "labels"):
        if info[name] != state[name]:
            raise ValueError(f"Metadata mismatch {name}")
    elements = element_set(state["elements"])
    if elements != tuple(state["elements"]):
        raise ValueError("Inconsistent element order")
    if "subset" in state:
        if (
            state["subset"] != info["subset"]
            or fingerprint(state["subset"]) != state["key"]
            or list(elements) != state["subset"]["elements"]
        ):
            raise ValueError("Wrong subnetwork request")
    elif elements != ELEMENTS or "subset" in info:
        raise ValueError("Incomplete element coverage")
    return load(state["arm"], elements, state["weights"])


def load(arm, elements, weights):
    from predict import subset_columns

    if any(p.dtype != torch.double or not torch.isfinite(p).all() for p in weights.values()):
        raise ValueError("Non-finite or non-double weights")
    # Assemble directly into the inference object. The nonpersistent index
    # buffer is the only tensor that is not contained in the selected files.
    with torch.device("meta"):
        model = Effective(arm, elements).double()
    model.columns = torch.tensor(subset_columns(elements))
    model.load_state_dict(weights, strict=True, assign=True)
    if sum(p.numel() for p in model.parameters()) != count(model.arm, model.elements):
        raise ValueError("Unexpected parameter count")
    return model.eval()


def put(path, data):
    # Each file must own exactly its slices. A view can serialize its full parent storage.
    tensors = {
        k: t.detach().cpu().clone(memory_format=torch.contiguous_format) for k, t in data.items()
    }
    atomic_save(tensors, path)
    return dict(
        sha256=sha(path),
        bytes=path.stat().st_size,
        parameters=sum(t.numel() for t in tensors.values()),
    )


def split(source, destination):
    info = read_json(source.with_name("complete.json"))
    if info["weights_sha256"] != sha(source):
        raise ValueError("Checkpoint integrity failure")
    state = load_weights(source, "cpu")
    if "subset" in state:
        raise ValueError("Start with a complete checkpoint")
    model = from_state(state, info)
    weights = model.state_dict()
    shared = {
        k: v
        for k, v in weights.items()
        if k != NODE and (model.arm == "b7s" or not k.startswith("layers."))
    }
    shared[NODE] = weights[NODE][:, len(ELEMENTS) :]
    fields = {k: state[k] for k in ("arm", "key", "labels", "step", "target", "parent")}
    destination.parent.mkdir(exist_ok=True, parents=True)
    if destination.exists():
        raise FileExistsError(destination)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        folder = Path(temp) / "shards"
        folder.mkdir()
        files = {"shared.pt": put(folder / "shared.pt", shared)}
        for i, z in enumerate(ELEMENTS):
            part = {"column": weights[NODE][:, i : i + 1]}
            if model.arm == "b7e":
                for j, op in enumerate(model.layers):
                    w, b, v = op.block(i)
                    part.update({f"{j}.send": w, f"{j}.bias": b, f"{j}.receive": v})
            name = f"z{z}.pt"
            files[name] = put(folder / name, part)
        total = sum(v["parameters"] for v in files.values())
        if total != count(model.arm, ELEMENTS):
            raise ValueError("Lost or duplicated model parameters")
        book = dict(**fields, format=FORMAT, source=sha(source), files=files, parameters=total)
        save_json(book, folder / "manifest.json")
        (folder / "manifest.sha256").write_text(sha(folder / "manifest.json") + "  manifest.json\n")
        os.replace(folder, destination)
    return book


def read(folder, elements):
    """Touch only shared.pt, the requested z*.pt and the small manifest."""
    selected = element_set(elements)
    marker = folder / "manifest.json"
    digest = sha(marker)
    if digest != (folder / "manifest.sha256").read_text().split()[0]:
        raise ValueError("Changed shard manifest")
    book = read_json(marker)
    validate_header(book)
    expected = {"shared.pt", *(f"z{z}.pt" for z in ELEMENTS)}
    if (
        book["format"] != FORMAT
        or not check_hash(book["source"])
        or set(book["files"]) != expected
        or book["parameters"] != count(book["arm"], ELEMENTS)
    ):
        raise ValueError("Incompatible shard index")
    used = {}

    def take(name):
        path = folder / name
        spec = book["files"][name]
        if (
            not path.is_file()
            or path.stat().st_size != spec["bytes"]
            or sha(path) != spec["sha256"]
        ):
            raise ValueError(f"Missing or invalid weight shard {name}")
        obj = load_weights(path, "cpu")
        if sum(t.numel() for t in obj.values()) != spec["parameters"]:
            raise ValueError("Inconsistent partition size")
        used[name] = spec
        return obj

    tensors = take("shared.pt")
    parts = [take(f"z{z}.pt") for z in selected]
    tensors[NODE] = torch.cat([*(p.pop("column") for p in parts), tensors[NODE]], 1)
    if book["arm"] == "b7e":
        for j in range(DEPTH):
            for k, v, dim in (
                ("send.weight", "send", 0),
                ("send.bias", "bias", 0),
                ("receive.weight", "receive", 1),
            ):
                tensors[f"layers.{j}.{k}"] = torch.cat([p.pop(f"{j}.{v}") for p in parts], dim)
    retained = sum(s["parameters"] for s in used.values())
    if any(parts) or retained != count(book["arm"], selected):
        raise ValueError("Unused weights")
    model = load(book["arm"], selected, tensors)
    meta = dict(
        elements=list(selected),
        arm=book["arm"],
        parent=book["parent"],
        source=book["source"],
        step=book["step"],
        manifest=digest,
        used=used,
        retained=retained,
        original=book["parameters"],
        active_bytes=sum(v["bytes"] for v in used.values()),
        total_bytes=sum(v["bytes"] for v in book["files"].values()),
    )
    return model, meta


def materialize(folder, elements, destination):
    model, subset = read(folder, elements)
    header = dict(
        key=fingerprint(subset),
        target="effective",
        labels=VERSION,
        parent=subset["parent"],
        step=subset["step"],
        arm=model.arm,
        subset=subset,
    )
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        staged = Path(tmp) / "selection"
        staged.mkdir()
        path = staged / "model.pt"
        atomic_save(dict(**header, weights=model.state_dict(), elements=model.elements), path)
        save_json(dict(**header, weights_sha256=sha(path)), staged / "complete.json")
        os.replace(staged, destination)
    return subset


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="action", required=True)
    export = sub.add_parser("split")
    export.add_argument("model", type=Path)
    export.add_argument("out", type=Path)
    choose = sub.add_parser("select")
    choose.add_argument("shards", type=Path)
    choose.add_argument("out", type=Path)
    opts = choose.add_mutually_exclusive_group(required=True)
    opts.add_argument("--request", type=Path)
    opts.add_argument("--elements", nargs="+", type=int)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.action == "split":
        print(split(args.model, args.out))
    else:
        elements = args.elements
        if args.request:
            from specialize import requested_elements

            elements = requested_elements(read_json(args.request))
        print(materialize(args.shards, elements, args.out))


if __name__ == "__main__":
    main()
