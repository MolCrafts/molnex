"""Split element and task weights without loading unused tensors during inference."""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

import torch
from torch import nn

from medium.model import Medium
from network import group_mean
from packed import sha
from reference import ELEMENTS, VERSION
from routed.message import element_set
from routed.shards import check_hash, put
from train import load_weights, read_json, save_json

NODE = "core.encoder.node.weight"
CHANNELS = {
    "physical.scales",
    "physical.residual.2.weight",
    "physical.residual.2.bias",
    "physical.sites.2.weight",
    "physical.sites.2.bias",
}
OPTIONS = {
    "effective": ("effective",),
    "point": ("charge",),
    "response": ("charge",),
    "cloud": ("charge", "local", "cloud"),
    "dipole": ("charge", "local", "dipole"),
    "quadrupole": ("charge", "local", "dipole", "quadrupole"),
    "physical": ("charge", "local", "cloud", "dipole", "quadrupole"),
    "joint": ("effective", "charge", "local", "cloud", "dipole", "quadrupole"),
}
HEADER = ("arm", "labels", "step", "key", "parents")


class _SkipMetaNormal(torch.overrides.TorchFunctionMode):
    """A shape-only skeleton has no random values. Strict assignment fills every tensor.

    Meta normal_ can import the compile stack in an otherwise eager CLI.
    Skip this initializer only for meta tensors during module construction.
    """

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is nn.init.normal_:
            tensor = args[0] if args else (kwargs or {}).get("tensor")
            if isinstance(tensor, torch.Tensor) and tensor.is_meta:
                return tensor
        return func(*args, **(kwargs or {}))


class OnlyMonopole(nn.Module):
    """The physical monopole depends on neither shell widths nor permanent moments."""

    def __init__(self, delta, context=False):
        super().__init__()
        self.delta = delta
        self.context = context

    def forward(self, x, g, h, base):
        value = dict(charge=self.delta(x, g, base))
        if self.context:
            value["hidden"] = h
        return value


class PermanentRank(nn.Module):
    """Only the selected local coefficients. No shell populations or width channels."""

    def __init__(self, head, count):
        super().__init__()
        self.delta = head.delta
        self.register_buffer("scales", torch.empty(count, dtype=torch.double))
        self.sites = head.sites
        self.residual = head.residual
        self.sites[-1] = nn.Linear(self.sites[-1].in_features, count, dtype=torch.double)
        self.residual[-1] = nn.Linear(self.residual[-1].in_features, count, dtype=torch.double)

    def forward(self, x, g, h, base):
        values = self.sites(h) + 0.25 * torch.tanh(self.residual(x))
        coefficients = group_mean(values, g["equivalent"], g["count"]) * self.scales
        return dict(charge=self.delta(x, g, base), coefficients=coefficients)


def skeleton(elements, profile):
    if profile not in OPTIONS:
        raise ValueError("Unsupported Medium profile")
    with torch.device("meta"), _SkipMetaNormal():
        reduced = profile in ("point", "response", "dipole", "quadrupole")
        model = Medium(elements, profile="cloud" if reduced else profile).double()
        if profile in ("point", "response"):
            model.physical = OnlyMonopole(model.physical.delta, profile == "response")
        elif profile in ("dipole", "quadrupole"):
            model.physical = PermanentRank(model.physical, 2 if profile == "dipole" else 5)
        model.profile = profile
    columns = [ELEMENTS.index(k) for k in model.elements] + list(range(len(ELEMENTS), 24))
    model.columns = torch.tensor(columns)
    return model


def names(elements, profile):
    selected = element_set(elements)
    if profile not in OPTIONS:
        raise ValueError(profile)
    return [
        "shared.pt",
        *(f"z{z}.pt" for z in selected),
        *(f"{role}.pt" for role in OPTIONS[profile]),
    ]


def counts(elements, profile):
    model = skeleton(elements, profile)
    return sum(v.numel() for v in model.parameters())


def pack(weights):
    result = {k: {} for k in names(ELEMENTS, "joint")}
    for key, value in weights.items():
        if key == NODE:
            result["shared.pt"][key] = value[:, len(ELEMENTS) :]
            for i, z in enumerate(ELEMENTS):
                result[f"z{z}.pt"][key] = value[:, i : i + 1]
        elif ".element." in key:
            for i, z in enumerate(ELEMENTS):
                result[f"z{z}.pt"][key] = value[i : i + 1]
        elif key.startswith("effective."):
            result["effective.pt"][key] = value
        elif key.startswith("physical.delta."):
            result["charge.pt"][key] = value
        elif key in CHANNELS:
            result["cloud.pt"][key] = value[:1]
            result["dipole.pt"][key] = value[1:3]
            result["quadrupole.pt"][key] = value[3:]
        elif key.startswith(("physical.sites.0.", "physical.residual.0.")):
            result["local.pt"][key] = value
        elif key.startswith("physical."):
            result["cloud.pt"][key] = value
        elif key.startswith(("core.", "backbone.")):
            result["shared.pt"][key] = value
        else:
            raise ValueError("Unexpected weight " + key)
    return result


def assemble(model, parts):
    remaining = set((file, k) for file, chunk in parts.items() for k in chunk)

    def grab(file, k):
        remaining.remove((file, k))
        return parts[file][k]

    weights = {}
    for k, t in model.state_dict().items():
        if k == NODE or ".element." in k:
            slices = [grab(f"z{z}.pt", k) for z in model.elements]
            if k == NODE:
                slices.append(grab("shared.pt", k))
            value = torch.cat(slices, dim=int(k == NODE))
        elif k in CHANNELS:
            channels = ("cloud.pt", "dipole.pt", "quadrupole.pt")
            value = torch.cat([grab(file, k) for file in channels if file in parts])
        else:
            files = [f for f, chunk in parts.items() if k in chunk]
            if len(files) != 1:
                raise ValueError("Missing or repeated tensor " + k)
            value = grab(files[0], k)
        if value.shape != t.shape or value.dtype != t.dtype or not torch.isfinite(value).all():
            raise ValueError("Invalid weight " + k)
        weights[k] = value
    if remaining:
        raise ValueError("Unused weights")
    model.load_state_dict(weights, strict=True, assign=True)
    return model.eval().requires_grad_(False)


def split(source, dest):
    source, dest = Path(source), Path(dest)
    if dest.is_symlink() or dest.exists():
        raise FileExistsError(dest)
    info = read_json(source.with_name("complete.json"))
    if sha(source) != info["weights_sha256"]:
        raise ValueError("Different checkpoint")
    full = load_weights(source, "cpu")
    if any(full[k] != info[k] for k in HEADER):
        raise ValueError("Mismatched run metadata")
    expected = skeleton(ELEMENTS, "joint")
    if set(full["weights"]) != set(expected.state_dict()):
        raise ValueError("Unexpected Medium keys")
    parameters = {k for k, _ in expected.named_parameters()}
    parts = pack(full["weights"])
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        stage = Path(temp) / "weights"
        stage.mkdir()
        files = {}
        for name, block in parts.items():
            file = put(stage / name, block)
            file["values"] = file.pop("parameters")
            file["parameters"] = sum(a.numel() for k, a in block.items() if k in parameters)
            files[name] = file
        count = counts(ELEMENTS, "joint")
        if sum(r["parameters"] for r in files.values()) != count:
            raise ValueError("Unexpected weight count")
        book = {k: info[k] for k in HEADER}
        book.update(
            source=info["weights_sha256"],
            elements=list(ELEMENTS),
            files=files,
            parameters=count,
            all_bytes=sum(r["bytes"] for r in files.values()),
        )
        save_json(book, stage / "manifest.json")
        stamp = sha(stage / "manifest.json")
        (stage / "manifest.sha256").write_text(stamp + "  manifest.json\n")
        restored, _ = load(stage, ELEMENTS, "joint", expected_hash=stamp)
        for k, value in restored.state_dict().items():
            if not torch.equal(value, full["weights"][k]):
                raise ValueError(k)
        os.rename(stage, dest)
    return stamp


def load(folder, elements, profile, *, expected_hash=None):
    folder = Path(folder)
    selected = element_set(elements)
    marker = folder / "manifest.json"
    stamp = sha(marker)
    if stamp != (folder / "manifest.sha256").read_text().split()[0] or (
        expected_hash and stamp != expected_hash
    ):
        raise ValueError("Unrecognized Medium weight manifest")
    book = read_json(marker)
    if (
        book["arm"] != "b8m"
        or book["labels"] != VERSION
        or book["elements"] != list(ELEMENTS)
        or not check_hash(book["source"])
        or not check_hash(book["key"])
        or book["step"] < 1
        or set(book["files"]) != set(names(ELEMENTS, "joint"))
        or set(book["parents"]) != {"b5all", "b7s"}
        or not all(check_hash(h) for h in book["parents"].values())
        or book["parameters"] != counts(ELEMENTS, "joint")
    ):
        raise ValueError("Incompatible Medium manifest")
    model = skeleton(selected, profile)
    parts = {}
    used = {}
    nbytes = 0
    nparams = 0
    for name in names(selected, profile):
        data = book["files"][name]
        file = folder / name
        if file.is_symlink() or file.stat().st_size != data["bytes"] or sha(file) != data["sha256"]:
            raise ValueError("Wrong element or head file " + name)
        tensors = load_weights(file, "cpu")
        if sum(a.numel() for a in tensors.values()) != data["values"]:
            raise ValueError(name)
        parts[name] = tensors
        used[name] = data["sha256"]
        nbytes += data["bytes"]
        nparams += data["parameters"]
    net = assemble(model, parts)
    if nparams != sum(p.numel() for p in net.parameters()):
        raise ValueError("Wrong parameter count")
    return net, dict(
        arm="b8m",
        profile=profile,
        elements=list(selected),
        manifest=stamp,
        source=book["source"],
        used=used,
        retained=nparams,
        parameters=book["parameters"],
        bytes=nbytes,
        all_bytes=book["all_bytes"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("destination", type=Path)
    a = p.parse_args()
    print(split(a.source, a.destination))
