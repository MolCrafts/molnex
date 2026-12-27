"""Score the same frozen ionic models on two geometries per molecule.

A given evaluation geometry is held fixed when the two static charge tables
are compared. MBIS data exist only at the original THEMol geometry. They are
only used as comparators, never to set the network's charge tables.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch

from ion_model import ION_PANEL, PARENT
from packed import sha
from predict import density_field, graph, laboratory, load_model, point_esp, predict, project
from qm_report import COLUMNS, raw_parameters, score, tensor
from reference import DEBYE
from report import compare, paired, summarize
from train import read_json, save_json
from transfer_panel import SHARD

B6 = "6373679434863e9be205368bb00cd0303de8823becda566f8eec34fbb3d2199a"
KINDS = ("base", "mmff")


def paired_scores(rows, field, other):
    groups = np.array([r["group"] for r in rows])
    nets = np.array([r["net"] for r in rows])

    def table(kind):
        return {k: np.array([r[kind]["scores"][k] for r in rows]) for k in rows[0][kind]["scores"]}

    raw, alt = table(field), table(other)
    out = compare(raw, groups, nets, reference="mbis" if field == "base" else "b5x_body")
    for cat, idx in (("all", nets != 0), ("positive", nets > 0), ("negative", nets < 0)):

        def delta(data, kind):
            return data["b6_" + kind] - data["b5x_" + kind]

        def interval(values, mask=idx):
            return paired(values[mask], groups[mask])

        forms = ("body", "reuse", "direct", "full")
        data = out[cat]
        data["b6_minus_b5x"] = {k: interval(delta(raw, k)) for k in forms}
        data["reuse_minus_refit"] = {
            k: interval(raw[k + "_reuse"] - raw[k + "_body"]) for k in ("b5x", "b6")
        }
        data["change_of_b6_effect"] = {k: interval(delta(raw, k) - delta(alt, k)) for k in forms}
        data["correction"] = {}
        for key in ("esp", "dipole"):
            terms = np.array([r[field]["correction"][key] for r in rows])[idx]
            data["correction"][key] = dict(
                mean=terms.mean(0).tolist(),
                away=int((terms[:, 0] >= 0).sum()),
                overshoot=int(((terms[:, 0] < 0) & (terms[:, 2] > 0)).sum()),
                improved=int((terms[:, 2] < 0).sum()),
            )
    return out


def correction(q5, q6, x, p, qm):
    """Check the squared residual identity for ESP and the vector dipole."""

    def terms(residual, change):
        cross = 2 * float(residual @ change)
        step = float(change @ change)
        change_sq = float((residual + change).square().sum() - residual.square().sum())
        if not np.isclose(change_sq, cross + step, rtol=1e-9, atol=1e-10):
            raise ValueError("Inconsistent correction")
        return [cross, step, change_sq]

    delta = q6 - q5
    return dict(
        dipole=terms((q5 @ x - tensor(qm["dipole"])) * DEBYE, (delta @ x) * DEBYE),
        esp=terms(
            (point_esp(p, x, q5) - tensor(qm["1.6"])) / len(p) ** 0.5,
            point_esp(p, x, delta) / len(p) ** 0.5,
        ),
    )


def evaluate_pair(roots, panels, grids, i, frozen, models, field):
    source, target = (panels[k]["records"][i] for k in KINDS)
    for k in ("uid", "z", "net", "group", "smiles", "graph"):
        if source[k] != target[k]:
            raise ValueError(f"Identity mismatch at {i} for {k}")
    uid = source["uid"]
    g = graph(source["z"], source["graph"])
    coords = dict(base=tensor(source["x"]), mmff=tensor(target["mmff"]["x"]))
    if any(x.mean(0).abs().max() > 1e-10 for x in coords.values()):
        raise ValueError("Wrong dipole origin")
    row = {k: source[k] for k in ("uid", "group", "net")}
    row["distances_rmse_A"] = float(
        (torch.pdist(coords["base"]) - torch.pdist(coords["mmff"])).square().mean().sqrt()
    )
    q, src = raw_parameters(source)
    prior = q + (source["net"] - q.sum()) / len(q)
    source_body = project(g, coords["base"], prior, src, body=True)[0]
    tables = {}
    for name, model in models.items():
        pred = model(g)
        direct = {k: predict(model, g, x, "direct")[0] for k, x in coords.items()}
        if not torch.equal(direct["base"], direct["mmff"]):
            raise ValueError("A graph-only charge changed")
        body = {k: predict(model, g, x, "project_body")[0] for k, x in coords.items()}
        tables[name] = dict(pred=pred, body=body, direct=direct["base"])
        row[name + "_q_rmse_e"] = float((body["base"] - body["mmff"]).square().mean().sqrt())
    for kind, other in (KINDS, KINDS[::-1]):
        key = uid + "_" + kind
        record = roots[kind] / (key + ".npz")
        digest = sha(record)
        if kind == "mmff" and digest != frozen["references"][uid]:
            raise ValueError("Changed primary reference")
        x = coords[kind]
        probes = {str(s): tensor(grids[kind][f"{key}_{s}"]) for s in panels[kind]["scales"]}
        scores = {}
        with np.load(record) as qm:
            if str(qm["panel_hash"]) != panels[kind]["digest"] or not np.isfinite(qm["energy"]):
                raise ValueError("Wrong QM reference")

            def measure(charge, params=None, coords=x, points=probes, data=qm):
                return score(charge, params, coords, points, data, field)

            if kind == "base":
                scores["mbis"] = measure(q)
                scores["source_full"] = measure(q, src)
                scores["source_body"] = measure(source_body)
            else:
                scores["mbis_reuse"] = measure(q)
                scores["source_reuse"] = measure(source_body)
            for name, t in tables.items():
                scores[name + "_full"] = measure(t["direct"], laboratory(t["pred"], g, x))
                scores[name + "_direct"] = measure(t["direct"])
                scores[name + "_body"] = measure(t["body"][kind])
                scores[name + "_reuse"] = measure(t["body"][other])
            proof = correction(
                tables["b5x"]["body"][kind], tables["b6"]["body"][kind], x, probes["1.6"], qm
            )
            for j, k in enumerate(("esp", "dipole")):
                np.testing.assert_allclose(
                    proof[k][2], scores["b6_body"][j] ** 2 - scores["b5x_body"][j] ** 2, atol=1e-10
                )
            if kind == "mmff":
                base = frozen["records"][i]
                if base["uid"] != uid:
                    raise ValueError("Changed order")
                for k, values in base["scores"].items():
                    np.testing.assert_allclose(scores[k], values, rtol=0, atol=1e-9)
        row[kind] = dict(scores=scores, reference=digest, correction=proof)
    return row


@torch.no_grad()
def run(root):
    frozen = read_json(root / "ion_report.json")
    if frozen["models"] != {"b5x": PARENT, "b6": B6} or frozen["panel"] != ION_PANEL:
        raise ValueError("Wrong frozen models or ion panel")
    models = {}
    for arm, digest in frozen["models"].items():
        path = root / "runs" / arm / "model.pt"
        if sha(path) != digest:
            raise ValueError("Changed weights")
        models[arm] = load_model(path)[0]
    models["b6"].assert_parent(models["b5x"].state_dict())
    roots = dict(base=root / "transfer_qm", mmff=root / "ion_qm")
    panels = {}
    for kind, folder in roots.items():
        p = read_json(folder / "panel.json")
        p["digest"] = sha(folder / "panel.json")
        if (
            p["digest"] != (folder / "panel.sha256").read_text().split()[0]
            or sha(folder / "points.npz") != p["points_sha256"]
            or len(p["records"]) != 64
        ):
            raise ValueError("Changed panel")
        panels[kind] = p
    if (
        panels["base"]["parent"] != ION_PANEL
        or panels["mmff"]["digest"] != ION_PANEL
        or panels["base"]["source"] != SHARD
        or any(
            panels["base"][k] != panels["mmff"][k]
            for k in ("scales", "grid_level", "spin", "method", "origin")
        )
    ):
        raise ValueError("Changed reference conditions")
    field = density_field()
    with ExitStack() as ctx:
        grids = {k: ctx.enter_context(np.load(d / "points.npz")) for k, d in roots.items()}
        rows = [evaluate_pair(roots, panels, grids, i, frozen, models, field) for i in range(64)]
    columns = ("distances_rmse_A", "b5x_q_rmse_e", "b6_q_rmse_e")
    return dict(
        models=frozen["models"],
        panels={k: v["digest"] for k, v in panels.items()},
        scope="Post-hoc paired conformers, no new fit of network weights. MBIS only at base.",
        columns=COLUMNS,
        records=rows,
        motion_columns=columns,
        motion=summarize(np.array([[r[k] for k in columns] for r in rows])),
        correction_columns=["2 * residual dot step", "squared step", "change of squared error"],
        base=paired_scores(rows, "base", "mmff"),
        mmff=paired_scores(rows, "mmff", "base"),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    args = cli.parse_args()
    torch.set_num_threads(1)
    data = run(args.root)
    save_json(data, args.root / "transfer_report.json")
    for kind in KINDS:
        main = data[kind]["all"]
        print(kind, {k: v["mean"][:2] for k, v in main["metrics"].items()})
        print("B6 minus B5x", main["b6_minus_b5x"]["body"])
        print("Reuse minus refit", main["reuse_minus_refit"])
        print("B6 effect here minus other geometry", main["change_of_b6_effect"]["body"])
