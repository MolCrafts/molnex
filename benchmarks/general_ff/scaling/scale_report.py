"""Locked comparison on 192 new scaffold representatives and 48 additional geometries."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from large_data import B5X, COUNT, PANEL_ALL, SPLIT_ALL, verified
from packed import sha
from predict import density_field, graph, laboratory, load_model, predict, specialize
from qm_report import COLUMNS, raw_parameters, score, tensor
from report import paired, summarize
from train import fingerprint, read_json, read_json_lines, require_go, save_json

ARMS = ("b5x", "b5all")
METHODS = ("body", "full", "direct")


def frozen(root):
    """Refuse partially trained weights, an earlier checkpoint or the wrong baseline."""
    stage = root / "calibration/b5all"
    cfg = read_json(stage / "config.json")
    require_go(cfg, stage)
    verified(root, "training.json", cfg["training"])
    verified(root, "split-all.json", SPLIT_ALL)
    verified(root, "runs/b5x/model.pt", B5X)
    folder = root / "runs/b5all"
    info = read_json(folder / "complete.json")
    log = read_json_lines(folder / "metrics.jsonl")
    if (
        cfg["experiment"] != "b5-all"
        or cfg["epochs"] != 32
        or cfg["split_all"] != SPLIT_ALL
        or cfg["control"] != B5X
        or cfg["external"] != PANEL_ALL
        or cfg["train_count"] != COUNT
        or fingerprint(cfg) != info["key"]
        or len(log) != 33
        or log[0]["step"] != 0
        or any(
            r["epoch"] != i or r["seen"] != COUNT or r["step"] <= log[i - 1]["step"]
            for i, r in enumerate(log[1:], 1)
        )
        or log[-1]["step"] != info["step"]
        or not np.allclose(log[-1]["val"], info["metrics"], atol=1e-9, rtol=1e-9)
    ):
        raise ValueError("Use the complete, signed B5-all run")
    models = {}
    files = {}
    for arm in ARMS:
        path = root / "runs" / arm / "model.pt"
        model, tag = load_model(path)
        if tag != "b5" or sum(v.numel() for v in model.parameters()) != 1004578:
            raise ValueError("Wrong target network")
        files[arm] = sha(path)
        models[arm] = model
    if files["b5x"] == files["b5all"]:
        raise ValueError("Baseline used as candidate")
    return models, files


def aggregate(rows, *, sizes=True):
    groups = np.asarray([r["group"] for r in rows])
    nets = np.asarray([r["net"] for r in rows])
    bands = np.asarray([r["band"] for r in rows])
    if len(set(groups)) != len(groups):
        raise ValueError("Each scaffold must be counted once")
    values = {k: np.array([r["scores"][k] for r in rows]) for k in rows[0]["scores"]}
    if not all(np.isfinite(v).all() for v in values.values()):
        raise ValueError("Nonfinite results")
    masks = {
        "all": np.ones(len(rows), bool),
        "neutral": nets == 0,
        "positive": nets > 0,
        "negative": nets < 0,
    }
    if sizes:
        for band in ("small", "medium"):
            m = bands == band
            for name in ("neutral", "positive", "negative"):
                masks[band + "_" + name] = m & masks[name]
            masks[band] = m
    pairs = [("b5all_" + m, "b5x_" + m) for m in METHODS]
    pairs.extend((a + "_body", "mbis") for a in ARMS)
    pairs.extend(("b5all_" + k, "mbis") for k in ("full", "direct"))
    pairs.extend(("b5all_body", "b5all_" + k) for k in ("full", "direct"))
    if "b5all_refit" in values:
        pairs.extend((a + "_body", a + "_refit") for a in ARMS)
    result = {}
    for key, ix in masks.items():
        if not ix.any():
            continue
        data = dict(
            molecules=int(ix.sum()), metrics={k: summarize(v[ix]) for k, v in values.items()}
        )
        data["paired"] = {
            a + "-minus-" + b: paired((values[a] - values[b])[ix], groups[ix]) for a, b in pairs
        }
        result[key] = data
    return result


def primary(groups):
    comparison = groups["all"]["paired"]["b5all_body-minus-b5x_body"]
    if groups["all"]["molecules"] != 192 or comparison["replicates"] != 4096:
        raise ValueError("Wrong primary endpoint")
    ok = [v < 0.0 for v in comparison["upper"][:2]]
    return dict(
        metrics=COLUMNS[:2],
        effect={k: v[:2] for k, v in comparison.items() if k != "replicates"},
        replicates=comparison["replicates"],
        pass_esp=ok[0],
        pass_dipole=ok[1],
        both=all(ok),
        preferred="b5all" if all(ok) else "b5x",
    )


def read_panel(root):
    directory = root / "external"
    panel = read_json(verified(directory, "panel.json", PANEL_ALL))
    verified(directory, "points.npz", panel["points_sha256"])
    split = read_json(verified(root, "split-all.json", SPLIT_ALL))
    if panel["selection"] != split["qm_selection"]:
        raise ValueError("Wrong panel selection")
    verified(directory, "selection.json", panel["selection"])
    for name, n in (("base", 32), ("alt", 8)):
        rows = [r for r in panel["records"] if name == "base" or r["alt"] is not None]
        counts = Counter((r["band"], r["net"]) for r in rows)
        if counts != {(b, q): n for b in ("small", "medium") for q in (-1, 0, 1)}:
            raise ValueError("Panel stratification mismatch")
    return directory, panel


@torch.no_grad()
def evaluate(r, models, grids, folder, scales, field):
    g = graph(r["z"], r["graph"])
    q, src = raw_parameters(r)
    x0 = tensor(r["x"])
    uid = r["uid"]
    preds = {}
    frozen_q = {"mbis": q}
    audit = {}
    for name, model in models.items():
        pred = model(g)
        preds[name] = pred
        direct = predict(model, g, x0, "direct")[0]
        torch.testing.assert_close(direct, pred["charge"], rtol=0, atol=1e-12)
        sub = specialize(model, set(r["z"]))
        diff = float((sub(g) - direct).abs().max())
        # This is the only reference conformation for exported charges.
        projected, residual = predict(model, g, x0, "project_body")
        drift = max(abs(float(v.sum()) - r["net"]) for v in (projected, direct))
        if diff > 1e-10 or drift > 1e-10 or not torch.isfinite(sub(g)).all():
            raise ValueError("Subnetwork or charge mismatch")
        frozen_q[name + "_body"] = projected
        frozen_q[name + "_direct"] = direct
        audit[name] = dict(
            subset=diff, drift=drift, min_valence=float(pred["valence"].min()), projection=residual
        )
    summary = {}
    refs = {}
    for kind in ("base", "alt"):
        if kind == "alt" and r["alt"] is None:
            continue
        x = x0 if kind == "base" else tensor(r["alt"]["x"])
        if x.shape != x0.shape or x.mean(0).abs().max() > 1e-9:
            raise ValueError("Invalid dipole origin")
        key = uid + "_" + kind
        grids_for = {str(s): tensor(grids[key + "_" + str(s)]) for s in scales}
        path = folder / (key + ".npz")
        refs[key] = sha(path)
        tables = {k: (v, None) for k, v in frozen_q.items()}
        if kind == "base":
            tables["source_full"] = (q, src)
        for name, pred in preds.items():
            tables[name + "_full"] = (pred["charge"], laboratory(pred, g, x))
            if kind == "alt":
                # Quantify the effect of the reference geometry separately.
                tables[name + "_refit"] = (predict(models[name], g, x, "project_body")[0], None)
        with np.load(path) as ref:
            if str(ref["panel_hash"]) != PANEL_ALL or not np.isfinite(ref["energy"]):
                raise ValueError("Mismatched QM reference " + key)
            scores = {k: score(v, t, x, grids_for, ref, field) for k, (v, t) in tables.items()}
        summary[kind] = dict(
            uid=uid, group=r["group"], net=r["net"], band=r["band"], n=len(q), scores=scores
        )
    return summary, refs, audit, {k: v.tolist() for k, v in frozen_q.items()}


def report(root):
    models, digests = frozen(root)
    folder, panel = read_panel(root)
    rows = {"base": [], "alt": []}
    reference = {}
    tables = {}
    checks = {}
    field = density_field()
    with np.load(folder / "points.npz") as grids:
        for r in panel["records"]:
            result, sha256, audit, charges = evaluate(
                r, models, grids, folder, panel["scales"], field
            )
            for name, row in result.items():
                rows[name].append(row)
            uid = r["uid"]
            reference.update(sha256)
            tables[uid] = charges
            checks[uid] = audit
    if len(reference) != 240 or len(tables) != 192:
        raise ValueError("Incomplete evaluation")
    stats = {kind: aggregate(records) for kind, records in rows.items()}
    audit = {
        name: dict(
            max_subset=max(t[name]["subset"] for t in checks.values()),
            max_drift=max(t[name]["drift"] for t in checks.values()),
            min_valence=min(t[name]["min_valence"] for t in checks.values()),
        )
        for name in ARMS
    }
    out = root / "analysis"
    out.mkdir(exist_ok=True)
    dest = out / "scale_records.json"
    save_json(dict(records=rows, charges=tables, checks=checks), dest)
    summary = dict(
        panel=PANEL_ALL,
        models=digests,
        references=reference,
        columns=COLUMNS,
        records=sha(dest),
        primary=primary(stats["base"]),
        checks=audit,
        **stats,
    )
    save_json(summary, out / "scale_report.json")
    print(summary["primary"], audit, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    torch.set_num_threads(1)
    report(p.parse_args().root.resolve())
