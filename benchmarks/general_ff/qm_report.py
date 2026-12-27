"""Final-only test against the untouched PBE0 densities, with fixed conformer transfer."""

from __future__ import annotations

import argparse
from pathlib import Path

import molpy as mp
import numpy as np
import torch

from packed import sha
from predict import density_field, graph, laboratory, load_model, point_esp, predict, project
from reference import DEBYE
from report import compare, paired, summarize
from train import PANEL, read_json, save_json
from verify_permanent import single_esp

COLUMNS = ("esp_1.6", "dipole_D", "esp_1.0", "esp_1.2", "esp_2.0")


def tensor(x):
    return torch.as_tensor(x, dtype=torch.float64)


def raw_parameters(r):
    raw = r["reference"]
    z = tensor(r["z"])
    shells = mp.ff.charge.SlaterShells.from_rows(
        len(z), np.asarray(raw["shells"], dtype=float), slots=5
    )
    pop, width = map(torch.from_numpy, (shells.populations, shells.inverse_widths))
    q = tensor(raw["q"])
    torch.testing.assert_close(
        torch.from_numpy(shells.charges(z.numpy())), q, rtol=0, atol=1e-6
    )
    return q, dict(
        core=z,
        shell_population=pop,
        shell_inverse_width=width,
        dipole=tensor(raw["mu"]).reshape(-1, 3),
        quadrupole=tensor(raw["theta"]).reshape(-1, 3, 3),
    )


def score(q, params, x, points, qm, field):
    dip = q @ x
    if params is not None:
        dip = dip + params["dipole"].sum(0)
    dp = float((dip - tensor(qm["dipole"])).norm() * DEBYE)
    errors = {}
    for s, p in points.items():
        if params is None:
            y = point_esp(p, x, q)
        else:
            y = field.potential_at(p, x, **params)
            ref = single_esp(
                x,
                p,
                params["core"],
                params["shell_population"],
                params["shell_inverse_width"],
                params["dipole"],
                params["quadrupole"],
            )
            torch.testing.assert_close(y, ref, rtol=1e-10, atol=1e-9)
        errors[s] = float((tensor(qm[s]) - y).square().mean().sqrt())
    return [errors["1.6"], dp, errors["1.0"], errors["1.2"], errors["2.0"]]


def aggregate(rows):
    groups = np.array([r["group"] for r in rows])
    nets = np.array([r["net"] for r in rows])
    scores = {k: np.array([r["scores"][k] for r in rows]) for k in rows[0]["scores"]}
    out = compare(scores, groups, nets)
    pairs = [
        ("b5_project", "b5_direct"),
        ("b5_project", "b5_full"),
        ("b5_full", "source_full"),
        ("e2", "e1"),
        ("b5_project", "e1"),
        ("b5_project", "e2"),
        ("b5x_full", "b5_full"),
        ("b5x_project", "b5_project"),
        ("b5x_direct", "b5_direct"),
        ("b5x_full", "source_full"),
        ("b5x_project", "b5x_full"),
        ("b5x_project", "b5x_direct"),
        ("b5x_project", "e2"),
        ("source_full", "opposite_quadrupole"),
    ]
    out["paired"] = {
        f"{a}-minus-{b}": paired(scores[a] - scores[b], groups)
        for a, b in pairs
        if a in scores and b in scores
    }
    return out


@torch.no_grad()
def run(root, models):
    qm = root / "qm"
    panel = read_json(qm / "panel.json")
    if sha(qm / "panel.json") != PANEL or sha(qm / "points.npz") != panel["points_sha256"]:
        raise ValueError("Changed panel")
    field = density_field()
    rows = {"base": [], "alt": []}
    refs = {}
    residuals = {}
    with np.load(qm / "points.npz") as grids:
        for r in panel["records"]:
            g = graph(r["z"], r["graph"])
            x0 = tensor(r["x"])
            q, source = raw_parameters(r)
            point = {"mbis": q}
            corrected = q + (r["net"] - q.sum()) / len(q)
            point["source_project"], _ = project(g, x0, corrected, source)
            density = {}
            for arm, model in models.items():
                label = arm + "_direct" if arm.startswith("b5") else arm
                point[label] = predict(model, g, x0, "direct")[0]
                if arm.startswith("b5"):
                    pred = model(g)
                    if pred["valence"].min() <= 0:
                        raise ValueError("Nonphysical density")
                    density[arm] = pred
                    torch.testing.assert_close(pred["charge"], point[label], atol=1e-12, rtol=0)
                    point[arm + "_project"], err = project(
                        g, x0, pred["charge"], laboratory(pred, g, x0)
                    )
                    residuals.setdefault(arm, {})[r["uid"]] = err
            for kind in ("base", "alt"):
                if kind == "alt" and r["alt"] is None:
                    continue
                x = x0 if kind == "base" else tensor(r["alt"]["x"])
                tables = {k: (v, None) for k, v in point.items()}
                if kind == "base":
                    tables["source_full"] = (q, source)
                    tables["opposite_quadrupole"] = (
                        q,
                        dict(source, quadrupole=-source["quadrupole"]),
                    )
                for arm, pred in density.items():
                    tables[arm + "_full"] = (pred["charge"], laboratory(pred, g, x))
                key = f"{r['uid']}_{kind}"
                p = {str(s): tensor(grids[f"{key}_{s}"]) for s in panel["scales"]}
                results = qm / (key + ".npz")
                refs[key] = sha(results)
                with np.load(results) as ref:
                    if str(ref["panel_hash"]) != PANEL or not np.isfinite(ref["energy"]):
                        raise ValueError(key)
                    values = {k: score(v, t, x, p, ref, field) for k, (v, t) in tables.items()}
                rows[kind].append(
                    dict(uid=r["uid"], group=r["group"], net=r["net"], scores=values)
                )
    if [len(rows[k]) for k in ("base", "alt")] != [54, 9]:
        raise ValueError("Missing references")
    out = dict(
        panel=PANEL,
        references=refs,
        columns=COLUMNS,
        base=aggregate(rows["base"]),
        alt=aggregate(rows["alt"]),
    )
    if residuals:
        out["internal_to_point_esp"] = {
            arm: summarize(np.array([list(v.values()) for v in rows_for_arm.values()]))
            for arm, rows_for_arm in residuals.items()
        }
    return out, dict(records=rows, projection_error=residuals)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    models = {}
    digests = {}
    for arm in ("e1", "e2", "b5", "b5x"):
        file = args.root / "runs" / arm / "model.pt"
        model, tag = load_model(file)
        if tag != ("b5" if arm == "b5x" else arm):
            raise ValueError(file)
        models[arm] = model
        digests[arm] = sha(file)
    out, records = run(args.root, models)
    out["models"] = digests
    save_json(out, args.root / "qm_report.json")
    save_json(records, args.root / "qm_records.json")
    for case in ("base", "alt"):
        print(case, {k: v["mean"][:2] for k, v in out[case]["all"]["metrics"].items()})
