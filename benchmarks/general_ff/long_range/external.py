"""Direct upstream checks on natural-size molecules and the full supported Pol subset."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from byteff2.data.data import ClusterData, collate_data
from official import MODELS
from official_pairs import COLS, DATA, params

from long_range import curves
from long_range.quality import portions
from nonbonded.identity import adj, digest, save
from rigid_force import radial, upstream


def one(names, x, polar):
    a, b = [DATA["catalog"][u] for u in names]
    n = len(a["z"])
    g = collate_data(
        [
            ClusterData(
                "rigid",
                [a["smiles"], b["smiles"]],
                confdata={"coords": x[:1]},
                max_n_confs=1,
                float_dtype=torch.float64,
            )
        ]
    )
    if (
        (g.node_features[:, 0] + 1).tolist() != a["z"] + b["z"]
        or g.get_count("node", idx=None).tolist() != [n, len(b["z"])]
        or adj(g.inc_node_bond.tolist())
        != adj(a["bonds"] + [[i + n, j + n] for i, j in b["bonds"]])
    ):
        raise ValueError("Graph mismatch")
    ff = MODELS["ff"][0].models[0].ff_block.ff_layers["LJEs"]
    pol = MODELS["pol"][0].ff_block.ff_layers["Exp6Pol"]
    results = []
    checks = np.zeros(9)
    for i in range(0, len(x), 8):
        z = x[i : i + 8]
        u, v, drift = upstream.compute(g, ff, params("ff", names), z, n, torch.float64)
        e, f = radial.lj_point(
            *(DATA["tables"][k]["ff"] for k in names), *radial.displacement(z, n)
        )
        # The archive includes cross distances down to 0.21 Angstrom. Use
        # absolute and scale-normalized residuals, without discarding overlaps.
        du = np.max(abs(u - e))
        df = np.max(abs(v - f))
        eu = np.max(abs(u - e) / (1 + abs(e)))
        ef = np.max(np.linalg.norm(f - v, axis=-1) / (1 + np.linalg.norm(f, axis=-1)))
        info = [*drift, du, df, eu, ef, 0.0, 0.0, 0.0]
        if polar:
            w = {k: t.float() for k, t in params("pol", names).items()}
            total, force, err = upstream.compute(g, pol, w, z, n, torch.float32)
            parts = np.column_stack([w[k][0].detach().double().numpy() for k in COLS[2:]])
            residual = np.max(abs(total - parts.sum(1)) / (1 + abs(total)))
            info[6:] = [*err, residual]
            results.append(np.column_stack([total, force]))
        checks = np.maximum(checks, info)
    if not np.isfinite(checks).all() or checks[4:6].max() > 2e-7 or checks[-1] > 1e-3:
        raise ValueError(("Official readout differs", checks))
    return (np.concatenate(results) if polar else None), checks


def run(root, section, runs):
    stamps = curves.required(section, runs)
    desc, rows, fields, _, _ = curves.inputs(root, section, stamps)
    upstream.prepare(root, "catalog", curves.EXTERNAL)
    groups = []
    worst = np.zeros(9)
    official = None
    probes = 0
    for j, g in enumerate(desc):
        pol = g["polar_elements"]
        if j % 16 and not pol:
            continue
        row = rows[g["index"]]
        _, x, s = portions(row, fields)
        if not pol:
            d = fields["distance"][s]
            take = np.unique(np.r_[0, np.argmin(abs(d - 2)), np.argmin(abs(d - 4)), len(d) - 1])
            x = x[take]
        result, check = one([g["left"], g["right"]], x, pol)
        probes += len(x)
        if pol:
            official = dict(pair=g["pair"], index=g["index"], values=result.tolist())
        worst = np.maximum(worst, check)
        groups.append(g["index"])
        if len(groups) % 16 == 0:
            print(section, len(groups), worst, flush=True)
    if official is None:
        raise ValueError("Missing Pol subset")
    out = dict(
        releases=stamps,
        section=section,
        roster=curves.RESERVE,
        tables=curves.EXTERNAL,
        source=digest(Path(__file__)),
        upstream=digest(Path(upstream.__file__)),
        checks=worst.tolist(),
        groups=groups,
        frames=probes,
        pol=official,
    )
    dst = root / "evaluation" / (section + "-official.json")
    dst.parent.mkdir(exist_ok=True)
    print(worst, probes, save(dst, out), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("section", choices=curves.PARTITIONS)
    for k in ("organic", "forces", "physical"):
        p.add_argument("--" + k, nargs=2, required=k == "organic")
    a = p.parse_args()
    jobs = {
        k: (Path(v[0]), v[1])
        for k, v in zip(("27A", "30A", "31B"), (a.organic, a.forces, a.physical), strict=True)
        if v
    }
    run(a.root, a.section, jobs)
