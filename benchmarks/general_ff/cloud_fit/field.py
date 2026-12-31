"""Isolated ESP and dipole controls for 31, distinct from the paired PBE0 benchmark."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from chemistry import features, mapped_mol
from cloud_fit.diagnostics import SPEC
from cross_domain.freeze import B8M
from generalization.contacts import sources
from medium.assess import cloud, verified_scores
from medium.qm_metrics import COLUMNS
from medium.shards import load
from nonbonded.identity import digest, read, save
from predict import density_field, graph, laboratory
from reference import DEBYE, ELEMENTS

REFERENCE = "f521b3c8820eddb7c4ec33df09fc25e476b854e3513569c871d7c821658259f6"


def examples(root, work):
    data, catalog = sources(root)
    meta = read(work / "records/isolated.json", REFERENCE)
    src = work / "records/isolated.npz"
    if meta["spec"] != SPEC or digest(src) != meta["arrays"]:
        raise ValueError("Different set of densities")
    with np.load(src, allow_pickle=False) as f:
        a = dict(f)
    labels = tuple(str(s) for s in meta["scales"])
    atom = surface = 0
    for i, rec in enumerate(meta["records"]):
        k = rec["id"]
        view = data["orientations"][rec["orientation"]]
        if view["id"] != k or data["role"][k] == "confirm" or rec["phase"] not in ("fit", "dev"):
            raise ValueError("Different isolated density")
        site = catalog[k]
        sl = slice(atom, atom + rec["atoms"])
        x = a["x"][sl]
        np.testing.assert_array_equal(x, view["x"])
        np.testing.assert_array_equal(a["z"][sl], site["z"])
        atom = sl.stop
        grid = {}
        ref = {"dipole": a["mu"][i] / DEBYE}
        for key, count in zip(labels, rec["points"], strict=True):
            grid[key] = a["surface"][surface : surface + count]
            ref[key] = a["esp"][surface : surface + count]
            surface += count
        yield rec, site, x, grid, ref
    if atom != len(a["x"]) or surface != len(a["surface"]):
        raise ValueError("Misaligned records")


def profile(model, site, x):
    g = graph(site["z"], features(mapped_mol(site["smiles"])))
    output = model(g, reference=True)
    raw = output["physical"]
    q = raw["charge"]
    point = output["effective"]
    compact = cloud(site["z"], raw)
    for k, v in (
        ("q", q),
        ("effective", point),
        ("grid", compact["shell_inverse_width"].flatten()),
        ("core", compact["core"]),
    ):
        np.testing.assert_allclose(v.numpy(), site[k], atol=1e-11, rtol=0)
    full = laboratory(raw, g, torch.from_numpy(x))
    dip = dict(full, quadrupole=torch.zeros_like(full["quadrupole"]))
    all_shells = dict(dip, dipole=torch.zeros_like(full["dipole"]))
    extended = dict(compact, shell_population=(compact["core"] - point)[:, None])
    return dict(
        monopole=(q, None),
        point=(point, None),
        current=(q, compact),
        effective_cloud=(point, extended),
        all_shells=(q, all_shells),
        dipole=(q, dip),
        quadrupole=(q, full),
    )


@torch.inference_mode()
def run(root, work, production):
    torch.set_num_threads(1)
    model, _ = load(production / "shards/b8m", ELEMENTS, "joint", expected_hash=B8M)
    field = density_field()
    values = []
    worst = 0.0
    for rec, site, x, grid, ref in examples(root, work):
        params = profile(model, site, x)
        metrics, err = verified_scores(x, params, grid, ref, field)
        worst = max(worst, err)
        values.append(
            dict(id=rec["id"], phase=rec["phase"], z=sorted(set(site["z"])), metrics=metrics)
        )
    result = {}
    for part in ("fit", "dev"):
        result[part] = {}
        examples_ = [r for r in values if r["phase"] == part]
        for key in ("all", 15, 16):
            subset = [r for r in examples_ if key == "all" or key in r["z"]]
            if not subset:
                continue
            agg = {
                k: np.mean([r["metrics"][k] for r in subset], 0).tolist()
                for k in subset[0]["metrics"]
            }
            result[part][str(key)] = dict(count=len(subset), means=agg)
            print(
                part,
                key,
                len(subset),
                {k: np.round(x, 4).tolist() for k, x in agg.items()},
                flush=True,
            )
    report = dict(
        summary=result,
        columns=COLUMNS,
        rows=values,
        parity=worst,
        model=B8M,
        reference=REFERENCE,
        code=digest(Path(__file__)),
    )
    print(worst, save(work / "evidence/isolated.json", report))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "work", "production"):
        p.add_argument(k, type=Path)
    run(**vars(p.parse_args()))
