"""Intermolecular forces from the two upstream byteff2 kernels. Offline comparison only."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from byteff2.data.data import ClusterData, collate_data
from official import MODELS, load, provenance
from official_pairs import COLS, DATA, params

from nonbonded.identity import adj, digest, read, save
from nonbonded.sources import groups
from rigid_force.radial import displacement, lj_point

PILOT = "2114ed626722eb79788200a6ec627ce1a4404cba1d69284cd2af94a17aaadd51"
DES = "9580120c546666f756e3952426b073348f717bba4c0e18a51a09d8d7be8fc91c"
PANEL = "db514ab94b1d7cb513b26caa72dbafb55a090d045312cb71d6546488cd99be95"
FIELDS = (*COLS, "ff_x", "ff_y", "ff_z", "pol_x", "pol_y", "pol_z")


def prepare(root, name, expected):
    src = root / "records"
    flags = read(src / (name + "-official.meta.json"), expected)
    origin = provenance(root)
    if any(
        flags[k] != origin[k] for k in ("commit", "release", "assets", "torch", "rdkit", "numpy")
    ):
        raise ValueError("Changed external version")
    DATA.update(
        catalog=read(src / (name + ".json"), flags["catalog"]),
        tables=read(src / (name + "-official.json"), flags["records"]),
    )
    if set(DATA["catalog"]) != set(DATA["tables"]):
        raise ValueError("Templates changed")
    print(load(), flush=True)
    return flags


def compute(g, op, w, x, n, dtype):
    g.coords = torch.from_numpy(x).transpose(0, 1).contiguous().to(dtype)
    g.confmask = g.coords.new_ones(2, len(x))
    g.confmask_cluster = g.coords.new_ones(1, len(x))
    mono, f = op(g, None, None, w, cluster=False)
    full, gf = op(g, None, None, w, cluster=True)
    e = (full[0] - mono.sum(0)).detach().double().numpy()
    delta = gf.detach().double() - f.detach().double()
    force = 0.5 * (delta[n:].sum(0) - delta[:n].sum(0))
    drift = delta.sum(0).abs()
    scale = gf.detach().double().abs().sum(0) + f.detach().double().abs().sum(0)
    ratio = float((drift / (1.0 + scale)).max())
    if (
        not (ratio < (1e-5 if dtype == torch.float32 else 1e-10))
        or not np.isfinite(e).all()
        or not torch.isfinite(force).all()
    ):
        raise ValueError(("Unbalanced force or non-finite energy", ratio))
    return e, force.numpy(), [float(drift.max()), ratio]


def evaluate(names, x):
    a, b = [DATA["catalog"][k] for k in names]
    n, m = len(a["z"]), len(b["z"])
    if x.shape != (len(x), n + m, 3) or x.dtype != np.float64 or not np.isfinite(x).all():
        raise ValueError("Wrong geometry")
    g = collate_data(
        [
            ClusterData(
                "body",
                [a["smiles"], b["smiles"]],
                confdata={"coords": x[:1]},
                max_n_confs=1,
                float_dtype=torch.float64,
            )
        ]
    )
    if (
        (g.node_features[:, 0] + 1).tolist() != a["z"] + b["z"]
        or g.get_count("node", idx=None).tolist() != [n, m]
        or adj(g.inc_node_bond.tolist())
        != adj(a["bonds"] + [[i + n, j + n] for i, j in b["bonds"]])
    ):
        raise ValueError("Different graph")
    ff = MODELS["ff"][0].models[0].ff_block.ff_layers["LJEs"]
    pol = MODELS["pol"][0].ff_block.ff_layers["Exp6Pol"]
    supported = all("params" in DATA["tables"][k]["pol"] for k in names)
    ans = np.full((len(x), len(FIELDS)), np.nan)
    residual = np.zeros(7)
    block = min(192, max(8, 200000 // (n + m) ** 2))
    for pos in range(0, len(x), block):
        part = x[pos : pos + block]
        out = ans[pos : pos + len(part)]
        e, f, drift = compute(g, ff, params("ff", names), part, n, torch.float64)
        e0, f0 = lj_point(*(DATA["tables"][k]["ff"] for k in names), *displacement(part, n))
        out[:, 0] = e
        out[:, 7:10] = f
        diagnostic = [*drift, float(abs(e - e0).max()), float(abs(f - f0).max()), 0.0, 0.0, 0.0]
        if supported:
            w = {k: v.float() for k, v in params("pol", names).items()}
            u, force, drift = compute(g, pol, w, part, n, torch.float32)
            out[:, 1] = u
            out[:, 2:7] = np.column_stack([w[k][0].detach().double().numpy() for k in COLS[2:]])
            out[:, 10:] = force
            diagnostic[4:] = [*drift, float(abs(u - out[:, 2:7].sum(1)).max())]
        residual = np.maximum(residual, diagnostic)
    if (
        max(residual[2:4]) > 2e-7
        or residual[-1] > 1e-3
        or not np.isfinite(residual).all()
        or (supported and not np.isfinite(ans).all())
    ):
        raise ValueError(("Different readout", residual))
    return ans, residual


def pilot(root, base, out):
    prepare(base, "catalog", DES)
    records = read(root / "records/pilot.json", PILOT)["records"]
    keys = {v["source"] for v in records}
    roster = {
        m["record"]: (m, x)
        for m, x, _ in groups(base, "des", choose={"fit"})
        if m["record"] in keys
    }
    diagnostics = []
    checks = []
    for i in sorted(roster):
        m, whole = roster[i]
        samples = [v for v in records if v["source"] == i]
        x = whole[[v["row"] for v in samples]]
        np.testing.assert_array_equal(x, [v["x"] for v in samples])
        names = m["left"], m["right"]
        n = len(DATA["catalog"][names[0]]["z"])
        if any(v["n"] != n or m["pair"] != v["pair"] for v in samples):
            raise ValueError("Changed pilot")
        for h in (0.01, 0.004):
            coords = [x]
            for axis in np.eye(3):
                for factor in (-2.0, -1.0, 1.0, 2.0):
                    y = x.copy()
                    y[:, :n] -= h * factor * axis * 0.5
                    y[:, n:] += h * factor * axis * 0.5
                    coords.append(y)
            raw, err = evaluate(names, np.concatenate(coords))
            diagnostics.append(err)
            data = raw.reshape(13, len(x), -1)
            energies = data[1:, :, :2].reshape(3, 4, len(x), 2)
            diff = np.einsum("abcd,b->cda", energies, np.array([-1.0, 8.0, -8.0, 1.0]) / (12.0 * h))
            actual = data[0, :, 7:].reshape(len(x), 2, 3)
            for j, rec in enumerate(samples):
                checks.append(
                    dict(
                        source=i,
                        row=rec["row"],
                        step=h,
                        fd=diff[j].tolist(),
                        actual=actual[j].tolist(),
                    )
                )
    arr = np.array([v["actual"] for v in checks])
    delta = arr - np.array([v["fd"] for v in checks])
    if len(checks) != 42 or not np.isfinite(delta).all():
        raise ValueError("Missing pilot examples")
    report = dict(
        code=digest(Path(__file__)),
        inputs=PILOT,
        external=DES,
        rows=checks,
        diagnostic=np.max(diagnostics, axis=0).tolist(),
        max_delta=np.max(abs(delta), axis=(0, 2)).tolist(),
        max_normalized=np.max(abs(delta) / (1 + abs(arr)), axis=(0, 2)).tolist(),
    )
    print({k: v for k, v in report.items() if k != "rows"}, save(out, report))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "base", "out"):
        ap.add_argument(k, type=Path)
    pilot(**vars(ap.parse_args()))
