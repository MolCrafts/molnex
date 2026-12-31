"""Extract and save the exact point-charge subnetwork for a declared element set."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from packed import sha
from predict import load_model, specialize
from reference import ELEMENTS
from train import atomic_save, fingerprint, load_weights, read_json, save_json


def requested_elements(request):
    """Use only declared atom types. Full topology checks run at export."""
    from parameterize import fixed_charge_request

    selected = fixed_charge_request(request)
    fields = {"profile", "mode", "net_charge", "atom_types"}
    if set(selected) not in (fields | {"components"}, fields | {"templates"}):
        raise ValueError("Expected a full-style catalogue or an explicit component list")
    if selected["mode"] != "direct":
        raise ValueError("A charge subnetwork can only satisfy direct requests")
    types = selected["atom_types"]
    if (
        not isinstance(types, dict)
        or not types
        or any(type(z) is not int or z not in ELEMENTS for z in types.values())
    ):
        raise ValueError("Provide a supported atomic number for every type")
    return sorted(set(types.values()))


def extract(source, destination, elements):
    model, arm = load_model(source)
    if arm not in ("b5", "b6"):
        raise ValueError("Specialization requires a permanent model")
    sub = specialize(model, elements)
    parent = load_weights(source, "cpu")
    config = dict(
        elements=sub.elements,
        source=sha(source),
        arm=arm + "-subset",
        step=parent["step"],
        labels=parent["labels"],
    )
    destination.mkdir(parents=True, exist_ok=False)
    path = destination / "model.pt"
    key = fingerprint(config)
    atomic_save(dict(weights=sub.state_dict(), key=key, **config), path)

    def count(net):
        return sum(p.numel() for p in net.parameters())

    meta = dict(
        **config,
        key=key,
        weights_sha256=sha(path),
        original=count(model),
        retained=count(sub),
        bytes_before=source.stat().st_size,
        bytes_after=path.stat().st_size,
    )
    save_json(meta, destination / "complete.json")
    return meta


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("elements", nargs="*", type=int)
    p.add_argument("--request", type=Path, help="Infer the element set from a direct catalogue")
    args = p.parse_args()
    if bool(args.elements) == bool(args.request):
        p.error("Provide either atomic numbers or --request")
    elements = requested_elements(read_json(args.request)) if args.request else args.elements
    torch.set_num_threads(1)
    print(extract(args.checkpoint, args.destination, elements))
