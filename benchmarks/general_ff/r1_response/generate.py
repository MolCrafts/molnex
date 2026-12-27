"""One-pass R1 + response parameter generation for finite, isolated electrostatics.

The learned branch is a single-point diagnostic. Other nonbonded parameter sets
have their own fitted response convention. They are deliberately kept separate.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import torch

from native_rank import selection
from native_tables import inference
from nonbonded.identity import parse
from r1_response import readout
from r1_response.readout import require
from rank_cluster import export as cluster

RELEASE = "f9ddbd3faa43202384ebaca77d1753c5b6033489ea66fa1886916432350b69cb"
EVIDENCE = "4662c5882bbcca11b17044bd7689cf26cd26395431a3b9b0ee155e84a563a8ac"
META = "83A/manifest.json"
WEIGHTS = "83A/response.npz"


def plan(root, cfg, elements):
    require(
        cfg["short_range"] == "off", "The environment response has no matching short-range head"
    )
    info = selection.plan(root, cfg, elements)
    require(info["base"] == readout.R1 and info["short_range"] is None, "Unexpected model")
    if not cfg["polarization"]:
        return info
    require(set(elements) <= set(readout.SITES), "No R1 response weights for one or more elements")
    manifest = readout.manifest(root / META, RELEASE)
    return dict(
        info,
        site_response=RELEASE,
        site_response_test=EVIDENCE,
        response_parameters=manifest["parameters"],
        files={**info["files"], META: RELEASE, WEIGHTS: manifest["weights"]},
    )


def load(root, info):
    cfg = info["settings"]
    elements = info["elements"]
    require(plan(root, cfg, elements) == info, "Unmatched response or element plan")
    if not cfg["polarization"]:
        return selection.load(root, info)
    for _ in inference.checked_files(root, info):
        pass
    weights = readout.load(root / WEIGHTS, info["files"][WEIGHTS])
    base = selection.plan(root, cfg, elements)
    return selection.load(root, base), weights


@torch.inference_mode()
def evaluate(items, model, meta):
    """Consume R1's actual per-graph backbone activation, before the engine files are written."""
    cfg = meta["settings"]
    require(
        meta["site_response"] == RELEASE
        and meta["base"] == readout.R1
        and cfg["short_range"] == "off"
        and cfg["polarization"] is True
        and meta["mode"] == "mutual"
        and meta["short_range"] is None
        and meta["site_response_test"] == EVIDENCE,
        "Incompatible polarizability, permanent or short-range table",
    )
    original, weights = model
    net, w, t = original
    require(w is None and t is None, "A short-range table cannot be substituted")
    keys = list(dict.fromkeys(s for s, _ in items.values()))
    specs = [parse(s) for s in keys]
    require(
        all(r["net"] == 0 and set(r["z"]) <= set(readout.SITES) for r in specs),
        "Only neutral molecules within the response domain",
    )
    predictions = {}

    def observe(module, args, hidden):
        # Track the same graph invocation already used by the permanent moments.
        i = len(predictions)
        require(i < len(keys), "Repeated graph evaluation")
        g = args[2]
        z = g["z"].tolist()
        require(
            z == specs[i]["z"] and g["pairs"].tolist() == specs[i]["bonds"], "Incorrect graph order"
        )
        alpha = readout.predict(
            z, g["equivalent"].cpu().numpy(), hidden.detach().cpu().numpy(), weights
        )
        predictions[keys[i]] = alpha.tolist()

    handle = net.backbone.register_forward_hook(observe)
    try:
        tables, calls = selection.evaluate(items, original, meta)
    finally:
        handle.remove()
    require(calls == len(predictions) == len(keys), "Missing R1 invocation")
    for name, (s, _) in items.items():
        entry = tables[name]
        require(
            entry["smiles"] == s and entry["thole"] == readout.THOLE, "Wrong response convention"
        )
        entry["alpha"] = predictions[s]
    return tables, calls


def prepare(root, req):
    cfg, items, elements = cluster.decode(req)
    require(req["steps"] == 0, "Only isolated single points are supported")
    if cfg["polarization"]:
        require(
            all(parse(s)["net"] == 0 for s, _ in items.values()), "Neutral response models only"
        )
    return plan(root, cfg, elements), items


def execute(root, req, destination=None, *, slice_only=False):
    root = Path(root)
    info, items = prepare(root, req)
    if destination is None:
        return info
    dest = Path(destination)
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    dest.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "compiled"
        if slice_only:
            inference.copy_selection(root, stage, info)
        else:
            info = cluster.render(stage, req, items, load(root, info), info)
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        stage.rename(dest)
    return info


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("request", type=Path)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--plan", action="store_true")
    g.add_argument("--out", type=Path)
    g.add_argument("--slice", type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    doc = execute(
        a.weights,
        json.loads(a.request.read_bytes()),
        a.slice or a.out,
        slice_only=a.slice is not None,
    )
    print(json.dumps(doc, sort_keys=True, indent=2))
