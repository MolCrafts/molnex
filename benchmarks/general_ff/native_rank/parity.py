"""Check every emitted field against a joint, all-element R1 model and dense reader."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from cross_domain import context
from generalization import channels
from medium import shards
from native_rank import fixtures, selection
from native_tables import inference
from nonbonded.identity import digest, read, save
from nonbonded.induction import alpha
from predict import axes_for
from reference import ELEMENTS


def inputs(root, tag, sha):
    path = root / "examples" / tag
    idx = read(path / "index.json", sha)
    if (
        idx["spec"] != selection.SPEC
        or digest(root / "evidence/protocol.md") != selection.SPEC
        or idx["release"] != selection.READOUT
        or idx["base"] != selection.R1
        or idx["program"] != digest(Path(fixtures.__file__))
        or any(
            idx["modules"][m.__name__] != digest(Path(m.__file__))
            for m in (selection, fixtures.frames, fixtures.export, inference, selection.weights)
        )
    ):
        raise ValueError("Invalid release or code")
    requests = dict(fixtures.requests())
    if len(requests) != 64 or set(requests) != set(idx["files"]):
        raise ValueError("Incomplete examples")
    return path, idx, requests


@torch.inference_mode()
def check(root, weights, tag, sha):
    torch.set_num_threads(1)
    path, idx, requests = inputs(root, tag, sha)
    model, ref = shards.load(weights / "b8m", ELEMENTS, "joint", expected_hash=selection.R1)
    targets, readouts, maxima, counts = {}, {}, {}, {}
    used = set()
    combinations = set()

    def same(k, x, y):
        x, y = np.asarray(x), np.asarray(y)
        np.testing.assert_allclose(x, y, atol=1e-9, rtol=0.0, equal_nan=False)
        maxima[k] = max(maxima.get(k, 0.0), float(np.max(np.abs(x - y))))

    for name, req in requests.items():
        folder = path / name
        meta = read(folder / "inference.json", idx["files"][name])
        deck = read(folder / "deck.json", meta["deck"])
        params = read(folder / "parameters.json", deck["parameters"])
        cfg, items, elements = selection.decode(req)
        used.update(elements)
        combinations.add(fixtures.name(cfg))
        info = selection.plan(weights, cfg, elements)
        amount = meta["retained_r1_parameters"]
        counts[name] = amount
        if (
            meta["graphs"] != len(set(s for s, _ in items.values()))
            or meta["copies"] != len(items)
            or meta["graph_calls_per_step"]
            or deck["network_calls_per_step"]
            or read(folder / "request.json", meta["request"]) != req
            or any(meta[k] != v for k, v in info.items())
            or len(params["molecules"]) != len(items)
            or amount >= ref["parameters"]
        ):
            raise ValueError((name, "Wrong graph or selection"))
        rank = cfg["permanent_rank"]
        for k, on in {
            "effective": cfg["short_range"] != "off",
            "dipole": rank >= 1,
            "quadrupole": rank == 2,
            "local": bool(rank or cfg["penetration"]),
            "cloud": cfg["penetration"],
        }.items():
            if (("b8m/" + k + ".pt") in info["files"]) != on:
                raise ValueError((name, k, "Unused or missing chunk"))
        if {int(k.split("/z")[1][:-3]) for k in info["files"] if k.startswith("b8m/z")} != set(
            elements
        ):
            raise ValueError("Wrong elements in plan")
        for label, (s, _) in items.items():
            row = params["molecules"][label]
            if s not in targets:
                _, g, _, full, _ = inference.evaluate_graph(s, model)
                site, hidden = context.hidden(dict(smiles=s), model)
                targets[s] = (
                    site,
                    hidden,
                    axes_for(g).numpy(),
                    full["physical"]["coefficients"].numpy(),
                )
            site, hidden, recipe, coeff = targets[s]
            for field, on in {
                "coeff": bool(rank),
                "recipe": bool(rank),
                "alpha": cfg["polarization"],
                "core": cfg["penetration"],
                "grid": cfg["penetration"],
                "abcd": bool(info["short_range"]),
                "frames": bool(rank or cfg["polarization"]),
            }.items():
                if (field in row) != on:
                    raise ValueError((name, field, "Unrequested parameter"))
            same("q", row["q"], site["q"])
            if rank:
                same("recipe", row["recipe"], recipe)
                same("coefficients", row["coeff"], coeff[:, : (2 if rank == 1 else 5)])
            if cfg["polarization"]:
                same("alpha", row["alpha"], alpha(site, "element"))
            if cfg["penetration"]:
                for k in ("core", "grid"):
                    same(k, row[k], site[k])
            if info["short_range"]:
                if info["arm"] not in readouts:
                    list(inference.checked_files(weights, info))
                    readouts[info["arm"]] = selection.weights.readout(
                        weights, dict(info, version="27A")
                    )
                w, projection = readouts[info["arm"]]
                cat, dense = channels.parameters(site, hidden, projection, w)
                same("category", row["category"], cat)
                same("nonbonded", row["abcd"], dense[:, row["blocks"]])
    if set(selection.MASS) != used or len(combinations) != 18:
        raise ValueError("Incomplete physical coverage")
    print("verified", len(targets), len(used), len(combinations), ref["parameters"], maxima)
    print(
        save(
            root / "evidence" / (tag + "-parity.json"),
            dict(
                release=selection.READOUT,
                program=digest(Path(__file__)),
                index=sha,
                graphs=len(targets),
                elements=sorted(used),
                modes=sorted(combinations),
                maximum=maxima,
                counts=counts,
                full=ref["parameters"],
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("tag")
    p.add_argument("sha")
    check(**vars(p.parse_args()))
