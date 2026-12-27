"""Evaluate the final ionic correction on the frozen, unseen QM conformers."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

import chemistry
from chemistry import features, mapped_mol
from ion_model import ION_PANEL, PARENT
from packed import sha
from predict import density_field, graph, laboratory, load_model, predict, specialize
from qm_report import COLUMNS, score, tensor
from report import compare, paired
from train import read_json, save_json


@torch.no_grad()
def run(root):
    folder = root / "ion_qm"
    panel = read_json(folder / "panel.json")
    if (
        sha(folder / "panel.json") != ION_PANEL
        or sha(folder / "points.npz") != panel["points_sha256"]
    ):
        raise ValueError("Changed independent panel")
    paths = {k: root / "runs" / k / "model.pt" for k in ("b5x", "b6")}
    hashes = {k: sha(p) for k, p in paths.items()}
    if hashes["b5x"] != PARENT:
        raise ValueError("Wrong frozen parent")
    models = {k: load_model(p)[0] for k, p in paths.items()}
    models["b6"].assert_parent(models["b5x"].state_dict())
    reference = {}
    field = density_field()
    rows = []
    rng = np.random.default_rng(137)
    with np.load(folder / "points.npz") as points:
        for r in panel["records"]:
            uid = r["uid"]
            file = folder / (uid + "_mmff.npz")
            reference[uid] = sha(file)
            x = tensor(r["mmff"]["x"])
            g = graph(r["z"], r["graph"])
            p = {str(s): tensor(points[f"{uid}_mmff_{s}"]) for s in panel["scales"]}
            scores = {}
            with np.load(file) as qm:
                if str(qm["panel_hash"]) != ION_PANEL or not np.isfinite(qm["energy"]):
                    raise ValueError("Stale density")
                for arm, model in models.items():
                    pred = model(g)
                    if pred["valence"].min() <= 0:
                        raise ValueError("Invalid population")
                    lab = laboratory(pred, g, x)
                    scores[arm + "_full"] = score(pred["charge"], lab, x, p, qm, field)
                    direct = predict(model, g, x, "direct")[0]
                    torch.testing.assert_close(direct, pred["charge"], atol=1e-12, rtol=0)
                    scores[arm + "_direct"] = score(direct, None, x, p, qm, field)
                    body = predict(model, g, x, "project_body")[0]
                    scores[arm + "_body"] = score(body, None, x, p, qm, field)
            sub = specialize(models["b6"], r["z"])
            subset_error = float((sub(g) - direct).abs().max())
            order = rng.permutation(len(x))
            mol = chemistry.reorder(mapped_mol(r["smiles"]), order.tolist())
            moved = graph(np.array(r["z"])[order], features(mol))
            matrix = np.linalg.qr(rng.normal(size=(3, 3)))[0]
            if len(rows) % 2:
                matrix[:, 0] *= -1
            y = x[order] @ tensor(matrix) + tensor(rng.normal(size=3) * 7)
            difference = float(
                (body[order] - predict(models["b6"], moved, y, "project_body")[0]).abs().max()
            )
            if subset_error > 1e-10 or difference > 1e-9:
                raise ValueError((uid, subset_error, difference))
            rows.append(
                dict(
                    uid=uid,
                    group=r["group"],
                    net=r["net"],
                    scores=scores,
                    subset=subset_error,
                    rigid=difference,
                )
            )
    if (
        len(rows) != 64
        or len(set(r["group"] for r in rows)) != 64
        or sum(r["net"] for r in rows) != 0
    ):
        raise ValueError("Incomplete panel")
    data = {k: np.array([r["scores"][k] for r in rows]) for k in rows[0]["scores"]}
    nets = np.array([r["net"] for r in rows])
    groups = np.array([r["group"] for r in rows])
    out = compare(data, groups, nets, reference="b5x_body")
    for category, mask in [("all", nets != 0), ("positive", nets > 0), ("negative", nets < 0)]:
        out[category]["b6_minus_b5x"] = {
            k: paired((data["b6_" + k] - data["b5x_" + k])[mask], groups[mask])
            for k in ("body", "full", "direct")
        }
    out.update(
        columns=COLUMNS,
        models=hashes,
        references=reference,
        panel=ION_PANEL,
        records=rows,
        max_rigid=max(r["rigid"] for r in rows),
        max_subset=max(r["subset"] for r in rows),
        reference="b5x_body",
        scope="No MBIS labels. B6 minus B5x on the same 64 independent ions.",
    )
    out["primary_pass"] = all(x < 0 for x in out["all"]["b6_minus_b5x"]["body"]["upper"][:2])
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    summary = run(args.root)
    save_json(summary, args.root / "ion_report.json")
    for label in ("all", "positive", "negative"):
        print(label, {k: v["mean"][:2] for k, v in summary[label]["metrics"].items()})
        print(summary[label]["b6_minus_b5x"]["body"])
    print("pass", summary["primary_pass"])
