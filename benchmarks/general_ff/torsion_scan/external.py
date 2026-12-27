"""Compare released five-member mean parameters and the polarizable model on fixed atoms."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from compare import official
from torsion_scan import common as c

PREVIOUS = "ea869cf1b74800868169c1fc97b93eed736a114cd3305e63c68396a33ca0239f"
GEOMETRY = "828720bce473720653e3afeafb3bc453870d1f84695800380d8a2b60408c9006"
LAYERS = {"ff": ("MMBonded", "LJEs"), "pol": ("MMBondedConj", "ChargeVolume", "Exp6Pol")}


def models(ref, source):
    previous = c.read(ref / "records/active-official.meta.json", PREVIOUS)
    meta = official.provenance(source)
    c.require(
        all(
            previous[k] == meta[k]
            for k in ("code", "assets", "commit", "release", "torch", "numpy", "rdkit")
        ),
        "External baseline differs from 65",
    )
    info = json.loads(json.dumps(official.load()))
    expected = {
        m: {k: v for k, v in r.items() if k not in ("coverage", "max_drift")}
        for m, r in previous["models"].items()
    }
    c.require(info == expected, "Changed selection")
    return meta


def graph(name, row, x):
    g = official.GraphData(
        name, row["smiles"], record_nonbonded_all=True, confdata={"coords": x}, max_n_confs=len(x)
    )
    official.check_mapping(row, g)
    g.coords = torch.from_numpy(x).transpose(0, 1).contiguous()
    c.require(
        g.confmask.shape == (1, len(x)) and bool((g.confmask == 1).all()), "Missing conformer"
    )
    return g


def tables(g, name):
    model = official.MODELS[name][0]
    members = model.models if name == "ff" else [model]
    with torch.no_grad():
        raw = model(g, skip_ff=True, do_patch=False)["ff_parameters"]
        params = {k: v for k, v in raw.items() if k.startswith("Pre")}
        c.require(
            params and all(torch.isfinite(v).all() for v in params.values()),
            "Invalid external field",
        )
        # Verify the official ensemble's parameter average separately. Its top-level
        # prediction dictionary can also carry individual member outputs.
        if name == "ff":
            individual = [m(g, skip_ff=True, do_patch=False)["ff_parameters"] for m in members]
            for k, v in params.items():
                avg = torch.stack([r[k] for r in individual], dim=0).mean(0)
                c.require(torch.equal(avg, v), "Non-mean parameter " + k)
        block = members[0].ff_block
        c.require(
            all(tuple(m.ff_block.ff_layers) == LAYERS[name] for m in members),
            "Unexpected FF layers",
        )
        return block, {k: v.double() if v.is_floating_point() else v for k, v in params.items()}


def predict(g, name, x):
    block, params = tables(g, name)
    with torch.no_grad():
        e, f = block(g, None, None, params, cluster=False)
    b, nb = LAYERS[name][0], LAYERS[name][-1]
    results = {}

    def values(e, f):
        c.require(
            e.shape == (1, len(x))
            and f.shape == (x.shape[1], len(x), 3)
            and e.dtype == f.dtype == torch.float64
            and torch.isfinite(e).all()
            and torch.isfinite(f).all(),
            "Invalid official energy/force",
        )
        return e[0].detach().numpy(), f.detach().numpy().transpose(1, 0, 2)

    results["full"] = values(e, f)
    for k, layer in (("bonded", b), ("nonbonded", nb)):
        results[k] = values(params[layer + ".energy"], params[layer + ".forces"])
    for i in (0, 1):
        np.testing.assert_allclose(
            results["full"][i], results["bonded"][i] + results["nonbonded"][i], rtol=0, atol=1.0e-10
        )
    np.testing.assert_array_equal(g.coords.detach().transpose(0, 1).numpy(), x)
    return results


def run(root, ref, source):
    h = c.design(root, GEOMETRY)
    meta = models(ref, source)
    scans = h["systems"]
    results = {}
    for template in sorted({k.split("-")[0] for k in scans}):
        keys = [k for k in scans if k.split("-")[0] == template]
        row = scans[keys[0]]["molecule"]
        c.require(all(scans[k]["molecule"] == row for k in keys), "Unexpected conformational map")
        x = np.concatenate([np.array(scans[k]["xyz"]) for k in keys])
        for name in LAYERS:
            g = graph(template, row, x)
            fields = predict(g, name, x)
            for j, k in enumerate(keys):
                segment = slice(j * 26, (j + 1) * 26)
                data = {}
                for method, (e, f) in fields.items():
                    u, forces = e[segment], f[segment]
                    torque = c.project(scans[k], x[segment], forces)
                    fd = c.diff(u, torque)
                    net = np.linalg.norm(forces.sum(axis=1), axis=1).max()
                    print(k, name, method, fd, net, flush=True)
                    c.require(
                        fd < 0.01 and net < 0.002, "Failed official torque or translation check"
                    )
                    data[method] = dict(
                        energy=u.tolist(),
                        force=forces.tolist(),
                        torque=torque.tolist(),
                        projection=fd,
                        net=float(net),
                    )
                results.setdefault(k, {})[name] = data
    print(
        c.save(
            root / "records/external.json",
            dict(
                geometry=GEOMETRY,
                prior=PREVIOUS,
                source=c.digest(__file__),
                versions=meta,
                layers=LAYERS,
                results=results,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "ref", "source"):
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
