"""Score the frozen C8 tables without evaluating a network on any target frame."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from conditioned.compare import inspect_new
from conditioned.registry import RELEASE
from conditioned.table import load_model
from consensus.coordinates import align_rmsd
from consensus.generate import BOOKS
from consensus.prepare import FILES, PREVIOUS, read_inputs, read_receipt
from consensus.statistics_c8 import MODELS, tabulate
from export_system import B8M
from medium.assess import verified_scores
from medium.qm_metrics import COLUMNS
from medium.validate_reference import SCALES, checked, digest, read
from predict import graph
from reference import ELEMENTS
from report import paired
from routed.review_routes import frozen
from train import load_weights, save_json

FROZEN = "c3313207c51b6dfa613c0d1f19c89f4f0da3573f33eecd3d1e157269900edf32"
PANELS = {
    "09": "2b2574765fc025a50fc4ade879981eec9fcb06d0b7e1025140eb989e658e880d",
    "10": "2b0b2f50fce8c169e3ccd14c06a051ef6cae8ceb90fafc4e5f620bbfd28437f0",
    "19": "f240742e53288bd99a2b446a8b28dea0929e05fd5ee5e2cfdcc0e26079844aea",
}
OLD = "91071a0e0e1ca6966bdaedaf8a3326fb8f56e329b4eb1d5bb24f3f396afc01c7"


def old_controls(a):
    control = read(checked(a.geometry / "analysis/historical-records.json", OLD))
    if a.scope != "dual":
        n = "primary" if a.scope == "primary" else "independent"
        prior = read(a.geometry / f"analysis/{n}.json")
        if prior["tables"] != PREVIOUS:
            raise ValueError("Different control table")
        control = read(checked(a.geometry / f"analysis/{n}-records.json", prior["results"]))
    return {r["key"]: r["scores"] for r in control}


def evaluation(row, charge, views, folder, grid, source, frame, earlier):
    key = row["uid"] + "_" + frame
    path = folder / (key + ".npz")
    x = row["x"] if frame == "base" else row["alt"]["x"]
    with np.load(path) as data:
        ref = dict(data)
    points = {s: grid[key + "_" + s] for s in SCALES}
    if (
        str(ref["panel_hash"]) != PANELS[source]
        or str(ref["version"]) != "2.15.1"
        or not np.isfinite(np.r_[ref["dipole"], ref["energy"]]).all()
        or ref["dipole"].shape != (3,)
        or not np.isfinite(x).all()
        or abs(np.mean(x, axis=0)).max() > 1e-9
        or any(points[k].shape != (len(ref[k]), 3) or not len(ref[k]) for k in SCALES)
    ):
        raise ValueError("Target record changed")
    if source == "19":
        inspect_new(row, ref, points)
    scores, err = verified_scores(x, {k: (q, None) for k, q in charge.items()}, points, ref, None)
    previous = 0.0
    if source != "09":
        old = earlier[key]
        single = "matched" if source == "10" else ("generated" if "generated" in old else "b8m")
        previous = max(
            float(abs(np.subtract(scores[k], old[m])).max())
            for k, m in (("single", single), ("b7s", "b7s"), ("b8m", "b8m"))
        )
        if previous > 1e-9:
            raise ValueError("Graph or reference table changed")
    heavy = np.asarray(row["z"]) > 1
    distances = [align_rmsd(x, v["x"], heavy) for v in views if v["x"] is not None]
    return dict(
        scores=scores,
        nearest=min(distances) if distances else None,
        reference=digest(path),
        points=sum(len(s) for s in points.values()),
        max_error=err,
        prior_error=previous,
    )


def verify_statistics(data, summary):
    for name in ("primary", "pooled/base", "pooled/alt", "pooled/average"):
        if name not in summary["groups"]:
            continue
        group = summary["groups"][name]
        selected = [
            r
            for r in data
            if (r["subset"] == "primary" if name == "primary" else r["subset"] in ("09", "10"))
        ]
        for key, values in group["paired"].items():
            one, two = key.split("-minus-")

            def contrast(frame, one=one, two=two):
                return np.array(
                    [
                        np.subtract(r[frame]["scores"][one], r[frame]["scores"][two])[:2]
                        for r in selected
                    ]
                )

            x = contrast("base") if name in ("primary", "pooled/base") else contrast("alt")
            if name == "pooled/average":
                x = 0.5 * (x + contrast("base"))
            stats = paired(x, [r["group"] for r in selected])
            for k in ("mean", "lower", "upper"):
                np.testing.assert_allclose(values[k], stats[k], atol=1e-11, rtol=0)


@torch.inference_mode()
def run(a):
    folder = a.root / "analysis"
    seal = read_receipt(folder / "frozen.json", FROZEN, FILES)
    graphs, views = read_inputs(a.root)
    checks = read(checked(folder / "checks.json", seal["checks"]))
    output = read(checked(folder / "charges.json", seal["charges"]))
    reference = load_weights(checked(a.geometry / "analysis/tables.pt", PREVIOUS), "cpu")
    earlier = old_controls(a)
    book = {r["uid"]: r for r in graphs}
    rows = []
    if a.scope != "primary":
        models, _ = frozen(a.route)
        net, _ = load_model(a.weights, ELEMENTS, B8M, *RELEASE)
    for source, place in (
        ("09", a.scale / "external"),
        ("10", a.route / "probes"),
        ("19", a.geometry / "probes"),
    ):
        if a.scope == "primary" and source != "19" or a.scope == "dual" and source == "19":
            continue
        panel = read(checked(place / "panel.json", PANELS[source]))
        if (
            panel["selection"] != BOOKS[source]
            or tuple(map(str, panel["scales"])) != SCALES
            or panel["grid_level"] != 4
        ):
            raise ValueError("Changed reference settings")
        with np.load(checked(place / "points.npz", panel["points_sha256"])) as grid:
            for r in panel["records"]:
                uid = r["uid"]
                if source != "19" and not r["alt"]:
                    continue
                subset = (
                    source
                    if source != "19"
                    else {"small": "small", "medium": "primary", "large": "large"}[
                        r["band"].split("_")[0]
                    ]
                )
                if a.scope == "primary" and subset != "primary":
                    continue
                if any((source if k == "source" else r[k]) != v for k, v in book[uid].items()):
                    raise ValueError("Selected graph changed")
                charge = {k: torch.tensor(v, dtype=torch.double) for k, v in output[uid].items()}
                if source == "09":
                    # Historic one-source control only, separate from the frozen C8 predictions.
                    g = graph(r["z"], r["graph"])
                    charge["b7s"] = models["b7s"](g)
                    single, base = net(
                        dict(g, x=torch.tensor(r["x"], dtype=torch.double)), reference=True
                    )
                    torch.testing.assert_close(charge["b8m"], base, atol=1e-10, rtol=0)
                    charge["single"] = single
                else:
                    old = reference[uid]
                    charge["b7s"] = old["b7s"]
                    charge["single"] = (
                        old["matched"] if source == "10" else old.get("generated", old["b8m"])
                    )
                if set(charge) != set(MODELS) or any(
                    not torch.isfinite(q).all() or abs(float(q.sum()) - r["net"]) > 1e-10
                    for q in charge.values()
                ):
                    raise ValueError("Wrong static charges")
                data = dict(
                    uid=uid,
                    group=r["group"],
                    subset=subset,
                    net=r["net"],
                    fallback=checks[uid]["fallback"],
                )
                # Both frames consume the exact same tensors.
                for frame in ("base", "alt") if source != "19" else ("base",):
                    data[frame] = evaluation(
                        r, charge, views[uid], place, grid, source, frame, earlier
                    )
                rows.append(data)
                if len(rows) % 100 == 0:
                    print(len(rows), flush=True)
    if a.scope == "all":
        for tag, keys in (("dual", ("09", "10")), ("primary", ("primary",))):
            path = folder / (tag + "-records.json")
            if path.exists() and read(path) != [r for r in rows if r["subset"] in keys]:
                raise ValueError("Prior scores changed")
    summary = tabulate(rows, a.scope)
    verify_statistics(rows, summary)
    single = folder / (a.scope + "-records.json")
    save_json(rows, single)
    frames = [r[k] for r in rows for k in ("base", "alt") if k in r]
    record = dict(
        frozen=FROZEN,
        metrics=COLUMNS,
        scope=a.scope,
        records=digest(single),
        molecules=len(rows),
        frames=len(frames),
        points=sum(v["points"] for v in frames),
        numpy_error=max(v["max_error"] for v in frames),
        previous_error=max(v["prior_error"] for v in frames),
        **summary,
    )
    save_json(record, folder / (a.scope + ".json"))
    for k in ("primary", "pooled/base", "pooled/alt", "pooled/average", "09/alt", "10/alt"):
        if k in summary["groups"]:
            metrics = summary["groups"][k]["metrics"]
            print(k, {m: np.round(v["mean"][:2], 5).tolist() for m, v in metrics.items()})
    print(summary["gates"], summary["passed"], record["numpy_error"], record["previous_error"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "scale", "route", "geometry", "weights"):
        p.add_argument(k, type=Path)
    p.add_argument("--scope", choices=("dual", "primary", "all"), default="all")
    torch.set_num_threads(1)
    run(p.parse_args())
