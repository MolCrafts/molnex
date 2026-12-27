"""Engineering check of body-frame refitting, separate from the registered test."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

import chemistry
from chemistry import features, mapped_mol
from packed import sha
from predict import graph, load_model, predict
from qm_report import COLUMNS, aggregate, score, tensor
from report import paired, summarize
from train import PANEL, read_json, save_json


def check(model, r, rng):
    """Recompute chemical ranks after relabeling and check both parities."""
    x = tensor(r["x"])
    g = graph(r["z"], r["graph"])
    mol = mapped_mol(r["smiles"])
    original = predict(model, g, x, "project")[0]
    q, err = predict(model, g, x, "project_body")
    zxy = x[:, [2, 0, 1]] + x.new_tensor([-0.33, 0.75, 1.3])
    drift = float((predict(model, g, zxy, "project")[0] - original).abs().max())
    delta = []
    residual_change = []
    for sign in (1, -1):
        rot, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        rot[:, 0] *= sign * np.sign(np.linalg.det(rot))
        idx = rng.permutation(len(x))
        move = x[idx] @ tensor(rot) + tensor(rng.normal(size=3) * 7)
        new = chemistry.reorder(mol, idx.tolist())
        shuffled = graph(np.array(r["z"])[idx], features(new))
        out, res = predict(model, shuffled, move, "project_body")
        delta.append(float((q[idx] - out).abs().max()))
        residual_change.append(max(abs(err[k] - res[k]) for k in err))
    if max(delta) > 1e-9 or max(residual_change) > 1e-8:
        raise ValueError((r["uid"], delta, residual_change))
    return q, [drift, *delta, *residual_change, float((q - original).abs().max())]


@torch.no_grad()
def main(root):
    folder = root / "qm"
    panel = read_json(folder / "panel.json")
    reference = read_json(root / "qm_report.json")
    records = read_json(root / "qm_records.json")["records"]
    path = root / "runs/b5x/model.pt"
    if (
        sha(path) != reference["models"]["b5x"]
        or sha(folder / "panel.json") != PANEL
        or sha(folder / "points.npz") != panel["points_sha256"]
    ):
        raise ValueError("Changed experiment")
    model, _ = load_model(path)
    rng = np.random.default_rng(137)
    rows = {"base": [], "alt": []}
    drift = {}
    with np.load(folder / "points.npz") as grids:
        for r in panel["records"]:
            uid = r["uid"]
            q, drift[uid] = check(model, r, rng)
            for kind in rows:
                if kind == "alt" and r["alt"] is None:
                    continue
                x = tensor(r["x"] if kind == "base" else r["alt"]["x"])
                key = uid + "_" + kind
                pts = {str(s): tensor(grids[key + "_" + str(s)]) for s in panel["scales"]}
                file = folder / (key + ".npz")
                if sha(file) != reference["references"][key]:
                    raise ValueError("Changed QM reference")
                old = next(t for t in records[kind] if t["uid"] == uid)
                values = {
                    k: old["scores"][k] for k in ("mbis", "b5x_direct", "b5x_full", "b5x_project")
                }
                with np.load(file) as ref:
                    values["b5x_body"] = score(q, None, x, pts, ref, None)
                rows[kind].append(dict(uid=uid, group=r["group"], net=r["net"], scores=values))
    if [len(t) for t in rows.values()] != [54, 9]:
        raise ValueError("Missing cases")
    out = dict(
        scope="Supplemental numerical check after final evaluation. No model selection.",
        panel=PANEL,
        weights=sha(path),
        columns=COLUMNS,
        drift_columns=[
            "project_zxy_e",
            "body_rotation_e",
            "body_reflection_e",
            "residual_rotation",
            "residual_reflection",
            "body_minus_project_e",
        ],
        drift=summarize(np.array(list(drift.values()))),
        cases=drift,
        records=rows,
    )
    for name, tests in rows.items():
        out[name] = aggregate(tests)
        delta = np.array(
            [np.subtract(t["scores"]["b5x_body"], t["scores"]["b5x_project"]) for t in tests]
        )
        out[name]["paired"]["b5x_body-minus-b5x_project"] = paired(
            delta, [t["group"] for t in tests]
        )
        print(name, out[name]["all"]["metrics"]["b5x_body"]["mean"])
    save_json(out, root / "orientation.json")
    print("Maximum", out["drift"]["maximum"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    torch.set_num_threads(1)
    main(p.parse_args().root)
