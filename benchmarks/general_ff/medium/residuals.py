"""Explain error to independent QM in terms of signed source and model residuals."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import torch

from medium.validate_reference import arguments, checked, digest, frames, panels, read
from predict import point_esp
from qm_report import tensor
from reference import DEBYE
from train import save_json
from verify_permanent import single_esp

ARMS = ("b7s", "b7e", "b8m", "b5all_full", "b8m_full", "b8m_direct", "b8m_cloud")
TERMS = ("model_to_source", "source_to_qm", "interaction", "model_to_qm")


def squared_terms(model, source, truth):
    """Use raw signed vectors, with the same within-molecule scaling in all terms."""
    if not (model.shape == source.shape == truth.shape and model.ndim == 1 and model.size):
        raise ValueError("Expected aligned nonempty vectors")
    a, b = model - source, source - truth
    c = model - truth
    parts = np.array([a @ a, b @ b, 2.0 * (a @ b), c @ c])
    if not np.isfinite(parts).all():
        raise ValueError("Non-finite error")
    np.testing.assert_allclose(parts[:3].sum(), parts[3], rtol=1e-11, atol=1e-10)
    return parts


def observables(x, p, q, params):
    dip = q @ x
    if params is None:
        y = point_esp(p, x, q)
    else:
        dip = dip + params["dipole"].sum(0)
        y = single_esp(
            x,
            p,
            params["core"],
            params["shell_population"],
            params["shell_inverse_width"],
            params["dipole"],
            params["quadrupole"],
        )
    return y.numpy() / np.sqrt(len(p)), (dip * DEBYE).numpy()


def metrics(x, points, methods, ref, checked_scores):
    truth = (ref["1.6"] / np.sqrt(len(points)), ref["dipole"] * DEBYE)
    source = observables(x, points, *methods["source_full"])
    parts = {}
    for arm in ARMS:
        pred = observables(x, points, *methods[arm])
        value = np.stack([squared_terms(*v) for v in zip(pred, source, truth, strict=True)])
        np.testing.assert_allclose(value[:, 3] ** 0.5, checked_scores[arm][:2], rtol=0, atol=1e-9)
        np.testing.assert_allclose(
            value[:, 1] ** 0.5, checked_scores["source_full"][:2], rtol=0, atol=1e-9
        )
        parts[arm] = value
    return parts


def aggregate(rows):
    block = {}
    for arm in ARMS:
        values = np.stack([row[arm] for row in rows])
        parts = values.mean(axis=0)
        np.testing.assert_allclose(parts[:, :3].sum(axis=1), parts[:, 3], rtol=1e-11, atol=1e-10)
        block[arm] = {}
        for j, name in enumerate(("esp", "dipole")):
            block[arm][name] = {
                **dict(zip(TERMS, parts[j].tolist(), strict=True)),
                "mean_prediction_source_norm": float(np.sqrt(values[:, j, 0]).mean()),
                "mean_prediction_qm_norm": float(np.sqrt(values[:, j, 3]).mean()),
            }
    return dict(molecules=len(rows), arms=block)


@torch.inference_mode()
def run(root, route, challenge):
    from medium.assess import load_tables, table

    results = root / "analysis"
    report = results / "molecular.json"
    summary = read(report)
    records = read(checked(results / "molecular-records.json", summary["individual"]))
    references = read(checked(results / "references.json", summary["references"]))["references"]
    by_key = {r["key"]: r for r in records}
    books = panels(root, route, challenge)
    models, sources, freeze = load_tables(root, route, books)
    if sources != summary["tables"] or summary["source"] != freeze["source"]:
        raise ValueError("Scoring provenance changed")
    folder, panel = books["primary"]
    groups = defaultdict(list)
    with np.load(folder / "points.npz") as grid:
        for subset, r, key, pos in frames("primary", panel):
            uid = r["uid"]
            row = by_key[key]
            if row["subset"] != subset or row["uid"] != uid:
                raise ValueError("Frame mismatch")
            x, p = tensor(pos), tensor(grid[key + "_1.6"])
            methods = table(r, subset, x, models["baselines"][uid], models["selected"][uid])
            with np.load(checked(folder / (key + ".npz"), references[key]["sha256"])) as ref:
                parts = metrics(x, p, methods, ref, row["scores"])
            groups[subset].append(parts)
            groups[f"{subset}/q={r['net']}"].append(parts)
            if not row["positive_homo"]:
                groups[subset + "/homo_nonpositive"].append(parts)
    if (len(groups["primary"]), len(groups["stress"])) != (576, 160):
        raise ValueError("Incomplete decomposition")
    data = {name: aggregate(block) for name, block in groups.items()}
    for k in data:
        for arm, values in data[k]["arms"].items():
            p = [values[m]["mean_prediction_qm_norm"] for m in ("esp", "dipole")]
            np.testing.assert_allclose(
                p, summary["groups"][k]["metrics"][arm]["mean"][:2], rtol=0, atol=1e-9
            )
    save_json(dict(report=digest(report), groups=data), results / "residuals.json")
    for arm in ARMS:
        print(
            arm,
            [
                np.round([v[t] for t in TERMS], 6).tolist()
                for v in data["primary"]["arms"][arm].values()
            ],
        )


if __name__ == "__main__":
    a = arguments().parse_args()
    torch.set_num_threads(1)
    run(a.root, a.route, a.challenge)
