"""Create the two reusable catalogues and check their charges against explicit mappings."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from parameterize import build
from specialize import extract, requested_elements
from train import read_json, save_json


def catalogue(mixture):
    request = read_json(mixture / "project_body.json")
    grouped = {}
    for component in request.pop("components"):
        grouped.setdefault(component["smiles"], component)
    if len(grouped) != 4 or request["mode"] != "project_body":
        raise ValueError("Incorrect template fixture")
    request["templates"] = [
        dict(name=m["name"].split("-")[0], smiles=s, reference_ids=m["ids"])
        for s, m in grouped.items()
    ]
    return request


def generate(mixture, model, subset):
    def charges(path):
        return np.loadtxt(path / "charges.tsv", usecols=(0, 2), skiprows=1)

    request = catalogue(mixture)
    settings = dict(
        mode="direct",
        interactions=["electrostatics"],
        electrostatics=dict(permanent_rank=0, polarization=False, penetration=False),
    )
    request.update({k: v for k, v in settings.items() if k != "mode"})
    direct = dict(request, **settings)
    save_json(request, mixture / "templates.json")
    save_json(direct, mixture / "direct-catalogue.json")
    metadata = extract(model, subset, requested_elements(direct))
    errors = {}
    for mode, source, dest, control in (
        ("templates", model, "package", "project_body"),
        ("direct-catalogue", subset / "model.pt", "sliced", "direct"),
    ):
        info = build(mixture / "original", mixture / (mode + ".json"), source, mixture / dest)
        if (
            info["molecules"] != 5
            or info["inferences"] != 4
            or info["offline_multipoles"] != (dest == "package")
        ):
            raise ValueError("Wrong number of inferences or interactions")
        ref = charges(mixture / control)
        given = charges(mixture / dest)
        np.testing.assert_array_equal(ref[:, 0], given[:, 0])
        np.testing.assert_allclose(ref[:, 1], given[:, 1], atol=1e-11, rtol=0)
        errors[dest] = float(abs(ref[:, 1] - given[:, 1]).max())
    result = dict(extraction=metadata, charge_errors=errors)
    save_json(result, mixture / "package-check.json")
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for option in ("mixture", "model", "subset"):
        parser.add_argument(option, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    generate(args.mixture, args.model, args.subset)
