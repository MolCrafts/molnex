"""Make one static spherical charge-density table per mapped template."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from splinter_prepare import TEMPLATES

import chemistry
from chemistry import features, mapped_mol
from frozen_coulomb import PANEL
from mbis import valence_shell
from pair_panel import digest, read, write
from predict import graph
from routed.review_routes import frozen

BASE = "0591b51cc8e5131693fa7f7bdf46fea6ca3f034101dca6ca198bb0851387c8e3"
STEP = 0.025


def compact(z, q, pop, inv):
    q = np.asarray(q, dtype=float)
    shells, c, outer = valence_shell(z, q, pop, inv, step=STEP)
    p, w = shells.valence_first()
    kw = outer.inverse_widths[:, 0]
    return dict(q=q.tolist(), core=c.tolist(), pop=p.tolist(), k=w.tolist(), grid=kw.tolist())


def encode(m, model, control=None):
    mol = mapped_mol(m["smiles"])
    z = m["z"]
    if [a["atomic_number"] for a in mol.atoms] != z:
        raise ValueError("Incorrect atomic order")
    g = graph(z, features(mol))
    d = model(g)
    out = compact(
        z, d["charge"].numpy(), d["shell_population"].numpy(), d["shell_inverse_width"].numpy()
    )
    net = chemistry.net_charge(mol)
    if abs(sum(out["q"]) - net) > 1e-10:
        raise ValueError("Net charge")
    if control is not None:
        s = control(g).tolist()
        if abs(sum(s) - net) > 1e-10:
            raise ValueError("Control charge")
        out["b7s"] = s
    out.update(
        z=z,
        bonds=g["pairs"].tolist(),
        smiles=m["smiles"],
        net=net,
        diameter=int(chemistry.distance_matrix(mol).max()),
    )
    return out


@torch.inference_mode()
def freeze(root, train):
    panel = read(root / "probes/panel.json", PANEL)
    ref = train / "interaction"
    series = read(ref / "analysis/manifest.json", BASE)
    table = read(ref / "analysis/charges.json", series["charges"])
    source = read(ref / "templates.json", TEMPLATES)
    nets, weights = frozen(train)
    if weights != table["weights"] or table["source"] != TEMPLATES:
        raise ValueError("Inconsistent foundation and control weights")
    result = {}
    for family, collection in (("scan", panel["monomers"]), *source["monomers"].items()):
        rows = {}
        for name, m in collection.items():
            if m.get("single"):
                continue
            t = encode(m, nets["b5all"], nets["b7s"])
            if family != "scan":
                old = table["tables"][family][name]
                for k, label in (("b7s", "b7s"), ("q", "b5all_direct")):
                    np.testing.assert_allclose(t[k], old[label], rtol=0, atol=1e-12)
            rows[name] = t
        print(family, len(rows), sum(len(t["z"]) for t in rows.values()), flush=True)
        result[family] = rows
    if [len(result[k]) for k in ("scan", "prot", "lig")] != [13, 29, 304]:
        raise ValueError("Missing templates")
    dest = root / "analysis/sites.json"
    write(
        dest,
        dict(
            panel=PANEL,
            splinter=BASE,
            templates=TEMPLATES,
            step=STEP,
            models=weights,
            tables=result,
            code=digest(Path(__file__)),
        ),
    )
    print("tables", digest(dest), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("train", type=Path)
    opts = p.parse_args()
    torch.set_num_threads(1)
    freeze(opts.root, opts.train)
