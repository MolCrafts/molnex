"""Replay the sealed discrete static readout on its original development partition."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from spherical import cross_distances

from cloud_fit import freeze, kernel, replay, sites
from generalization import development
from nonbonded.identity import digest, read, save
from static_cloud import lookup


def predict(a, b, x):
    d = cross_distances(x, len(a["z"]))
    return replay.energies(replay.cloud(a)[:, None], replay.cloud(b)[:, None], d)[:, 0]


@torch.inference_mode()
def check(a):
    torch.set_num_threads(1)
    statement = read(a.work / "results/replay.json", lookup.REPLAY)
    arrays = a.work / "results/development.npz"
    if (
        digest(arrays) != statement["arrays"]
        or statement["choice"] != lookup.ARM
        or digest(Path(development.__file__)) != statement["development"]
        or digest(a.root / "evidence/spec.md") != lookup.SPEC
        or digest(Path(replay.__file__)) != statement["program"]
    ):
        raise ValueError("Inputs changed")
    w, transform, effective = freeze.require(a.work)
    if not effective or digest(a.work / "release/manifest.json") != lookup.SIGNED:
        raise ValueError("Different model")
    comp = development.Cache(
        a.production, lambda t, h: sites.parameters(t, h, transform, w, effective)
    )
    pairs = []
    raw = {}
    for g, left, right, x, y in development.rows(a.dev, a.base):
        good = y["valid"]
        if not good.any():
            continue
        if g["split"] != "dev":
            raise ValueError("Outside the allowed development set")
        for site in (left, right):
            raw[site["smiles"]] = site
        pairs.append(
            (g["pair"], left["smiles"], right["smiles"], x[good], y["coulomb"][good], y["organic"])
        )
    if [r[0] for r in pairs] != statement["records"] or len(raw) != 336:
        raise ValueError("Development roster changed")
    elements = sorted({z for t in raw.values() for z in t["z"]})
    info = lookup.plan(a.root / "weights", elements)
    loaded = lookup.load(a.root / "weights", info)
    tables = {}
    differences = {
        k: 0.0 for k in ("physical", "effective", "core", "exponent", "corrected", "net")
    }
    samples = {}
    for i, (s, source) in enumerate(raw.items(), 1):
        base, ref = comp.get(source)
        lookup.graph(s)
        table, now = lookup.predict(s, loaded)
        tables[s] = table
        for k, m, n in (
            ("physical", base["q"], now["q"]),
            ("effective", base["effective"], now["effective"]),
            ("core", ref["core"], table["core"]),
            ("exponent", ref["grid"], table["grid"]),
            ("corrected", ref["q"], table["q"]),
            ("net", ref["net"], np.sum(table["q"])),
        ):
            differences[k] = max(differences[k], float(abs(np.subtract(m, n)).max()))
        if max(differences.values()) >= 1e-9 or differences["exponent"] != 0:
            raise ValueError((i, differences))
        samples[s] = dict(q=table["q"], grid=table["grid"], core=table["core"])
        if i % 64 == 0:
            print("graphs", i, differences, flush=True)
    measured = []
    for _, left, right, x, reference, organic in pairs:
        values = predict(tables[left], tables[right], x)
        measured.append(np.column_stack([values, reference, np.full(len(x), organic)]))
    value, truth, indicator = np.concatenate(measured).T
    organic = indicator.astype(bool)
    j = [*replay.CONTROLS, *kernel.ARMS].index(lookup.ARM)
    with np.load(arrays, allow_pickle=False) as data:
        np.testing.assert_array_equal(truth, data["y"])
        np.testing.assert_array_equal(organic, data["domain"])
        gap = abs(value - data["pred"][:, j])
        index = data["group"]
    if len(value) != 22286 or organic.sum() != 1536 or not gap.max() <= 1e-5:
        raise ValueError("Different replay")
    e = value - truth
    cnt = np.bincount(index)
    mae = np.bincount(index, abs(e)) / cnt
    rmse = np.sqrt(np.bincount(index, e * e) / cnt)
    # The original training objective balances DES and organic at 50:50.
    use = np.bincount(index, organic.astype(float))
    if not np.all((use == cnt) | (use == 0)) or np.sum(use > 0) != 512:
        raise ValueError("Invalid domain membership")
    by_domain = np.stack([[mae[m].mean(), rmse[m].mean()] for m in (use == 0, use > 0)])
    mean_mae, mean_rmse = by_domain.mean(0)
    baseline = statement["scores"][lookup.ARM]
    np.testing.assert_allclose(by_domain, [baseline["des"], baseline["organic"]], atol=1e-9, rtol=0)
    np.testing.assert_allclose(
        [mean_mae, mean_rmse, abs(e[organic]).mean()],
        [baseline["mae"], baseline["rmse"], baseline["organic"][0]],
        atol=1.0e-9,
        rtol=0,
    )
    print(len(value), len(tables), gap.max(), mean_mae, mean_rmse, differences)
    print(
        save(
            a.root / "evidence/reproduce.json",
            dict(
                spec=lookup.SPEC,
                release=lookup.SIGNED,
                replay=lookup.REPLAY,
                program=digest(Path(__file__)),
                lookup=digest(Path(lookup.__file__)),
                selection=info,
                tables=save(a.root / "records/reproduced.json", samples),
                maximum=differences,
                frames=len(value),
                pairs=len(pairs),
                graphs=len(tables),
                organic=int(organic.sum()),
                energy=float(gap.max()),
                mae=float(mean_mae),
                rmse=float(mean_rmse),
                organic_mae=float(abs(e[organic]).mean()),
                des_mae=float(by_domain[0, 0]),
                mu=baseline["mu_dev"],
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "work", "dev", "base", "production"):
        p.add_argument(k, type=Path)
    check(p.parse_args())
