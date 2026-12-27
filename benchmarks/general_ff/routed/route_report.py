"""Final, locked comparisons of graph-only effective charges, including fixed-table reuse."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from large_data import verified

from packed import sha
from predict import graph, predict
from qm_report import COLUMNS, score, tensor
from report import paired, summarize
from routed.message import ARMS
from routed.review_routes import frozen
from routed.shards import read as read_subset
from routed.train_routes import PANEL, SELECTION
from train import read_json, save_json

METHODS = ("mbis", "b5x_direct", "b5all_direct", "b5x_body", "b5all_body", "b7s", "b7e")
COMPARE = [(arm, k) for arm in ARMS for k in METHODS if k not in ARMS] + [("b7e", "b7s")]


def panel(root):
    folder = root / "probes"
    p = read_json(verified(folder, "panel.json", PANEL))
    verified(folder, "selection.json", SELECTION)
    verified(folder, "points.npz", p["points_sha256"])
    if p["selection"] != SELECTION or p["scales"] != [1, 1.2, 1.6, 2.0]:
        raise ValueError("Wrong panel")
    for kind, n in (("base", 48), ("alt", 16)):
        subset = [r for r in p["records"] if kind == "base" or r["alt"]]
        cnt = Counter((r["band"], r["net"]) for r in subset)
        if (
            cnt != {(b, q): n for b in ("small", "medium") for q in (-1, 0, 1)}
            or len({r["group"] for r in subset}) != 6 * n
        ):
            raise ValueError("Invalid QM split")
    return folder, p


def summary(rows):
    groups = np.array([r["group"] for r in rows])
    if len(np.unique(groups)) != len(rows):
        raise ValueError("Duplicate scaffold")
    q = np.array([r["net"] for r in rows])
    band = np.array([r["band"] for r in rows])
    values = {k: np.array([r["scores"][k] for r in rows]) for k in METHODS}
    if not all(np.isfinite(v).all() for v in values.values()):
        raise ValueError("Invalid scores")
    categories = {
        "all": np.ones(len(rows), bool),
        "neutral": q == 0,
        "positive": q == 1,
        "negative": q == -1,
    }
    for label in ("small", "medium"):
        categories[label] = band == label
        for charge in ("neutral", "positive", "negative"):
            categories[label + "_" + charge] = categories[label] & categories[charge]
    out = {}
    for name, ix in categories.items():
        if not ix.any():
            continue
        pairs = {
            a + "-minus-" + b: paired((values[a] - values[b])[ix], groups[ix]) for a, b in COMPARE
        }
        out[name] = dict(
            molecules=int(ix.sum()),
            metrics={k: summarize(v[ix]) for k, v in values.items()},
            paired=pairs,
        )
    return out


def verdict(groups):
    if groups["all"]["molecules"] != 288:
        raise ValueError("Wrong primary panel")
    results = {}
    for candidate, other in (("b7e", "b5all_direct"), ("b7s", "b5all_direct"), ("b7e", "b7s")):
        key = candidate + "-minus-" + other
        item = groups["all"]["paired"][key]
        if item["replicates"] != 4096 or not np.isfinite(item["upper"][:2]).all():
            raise ValueError("Wrong registered test")
        results[key] = all(v < 0 for v in item["upper"][:2])
    if results["b7e-minus-b5all_direct"] and (
        not results["b7s-minus-b5all_direct"] or results["b7e-minus-b7s"]
    ):
        choice = "b7e"
    elif results["b7s-minus-b5all_direct"]:
        choice = "b7s"
    else:
        choice = "b5all_direct"
    return dict(decisions=results, preferred_direct=choice)


def generate_tables(root, record, models, files, cache):
    g = graph(record["z"], record["graph"])
    x = tensor(record["x"])
    elements = tuple(sorted(set(record["z"])))
    charges = {"mbis": tensor(record["reference"]["q"])}
    checks = {}
    for arm in ("b5x", "b5all"):
        charges[arm + "_direct"] = predict(models[arm], g, x, "direct")[0]
        charges[arm + "_body"] = predict(models[arm], g, x, "project_body")[0]
    for arm in ARMS:
        key = arm, elements
        if key not in cache:
            sub, meta = read_subset(root / "shards" / arm, elements)
            if meta["source"] != files[arm]:
                raise ValueError("Stale element partitions")
            cache[key] = sub
        sub = cache[key]
        complete = models[arm](g)
        chosen = predict(sub, g, x, "direct")[0]
        checks[arm] = dict(
            subset=float((complete - chosen).abs().max()),
            grouped=float((models[arm](g, grouped=True) - complete).abs().max()),
            dense_subset=float((sub(g) - complete).abs().max()),
            net=abs(float(chosen.sum()) - record["net"]),
        )
        if max(checks[arm].values()) > 1e-10 or not torch.isfinite(complete).all():
            raise ValueError(f"Incorrect selection or neutrality {record['uid']}")
        charges[arm] = chosen
    return charges, checks


@torch.inference_mode()
def evaluate(root):
    folder, book = panel(root)
    models, files = frozen(root)
    rows = {"base": [], "alt": []}
    refs = {}
    tables = {}
    audit = {}
    cache = {}
    with np.load(folder / "points.npz") as grids:
        for j, r in enumerate(book["records"]):
            uid = r["uid"]
            charges, checks = generate_tables(root, r, models, files, cache)
            audit[uid] = checks
            tables[uid] = {name: q.tolist() for name, q in charges.items()}
            for kind in ("base", "alt"):
                if kind == "alt" and r["alt"] is None:
                    continue
                x = tensor(r["x"] if kind == "base" else r["alt"]["x"])
                key = uid + "_" + kind
                path = folder / (key + ".npz")
                refs[key] = sha(path)
                p = {str(v): tensor(grids[key + "_" + str(v)]) for v in book["scales"]}
                with np.load(path) as ref:
                    if (
                        str(ref["panel_hash"]) != PANEL
                        or not np.isfinite(ref["energy"])
                        or x.mean(0).abs().max() > 1e-9
                    ):
                        raise ValueError(f"Stale calculation {key}")
                    scores = {k: score(q, None, x, p, ref, None) for k, q in charges.items()}
                rows[kind].append(
                    dict(
                        uid=uid,
                        group=r["group"],
                        net=r["net"],
                        n=len(r["z"]),
                        band=r["band"],
                        scores=scores,
                    )
                )
            if (j + 1) % 32 == 0:
                print(j + 1, flush=True)
    if len(refs) != 384 or len(tables) != 288:
        raise ValueError("Incomplete panel")
    results = {k: summary(v) for k, v in rows.items()}
    decision = verdict(results["base"])
    maxima = {
        a: {k: max(row[a][k] for row in audit.values()) for k in next(iter(audit.values()))[a]}
        for a in ARMS
    }
    out = root / "analysis"
    detail = out / "route_records.json"
    save_json(dict(records=rows, charges=tables, checks=audit), detail)
    report = dict(
        panel=PANEL,
        models=files,
        references=refs,
        columns=COLUMNS,
        records=sha(detail),
        primary=decision,
        checks=maxima,
        element_combinations=len(cache) // 2,
        **results,
    )
    save_json(report, out / "route_report.json")
    print(decision, maxima, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    torch.set_num_threads(1)
    evaluate(p.parse_args().root.resolve())
