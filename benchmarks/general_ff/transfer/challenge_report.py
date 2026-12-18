"""Transfer diagnostics on the preselected difficult molecules, without reselection."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from audit_challenge import METHODS, PANEL, groups, inspect, panel
from packed import sha
from qm_report import COLUMNS, score, tensor
from report import paired, summarize
from routed.review_routes import frozen
from routed.route_report import generate_tables
from train import save_json


def compare(data):
    out = {}
    for group, subsets in groups().items():
        ids = [u for u in data if data[u]["band"] in subsets]
        terms = {k: np.array([data[u]["scores"][k] for u in ids]) for k in METHODS}
        scales = [data[u]["group"] for u in ids]
        stats = {}
        for x, y in [
            ("b5all_body", "b5x_body"),
            ("b5all_body", "mbis"),
            ("b7s", "b5all_direct"),
            ("b7e", "b5all_direct"),
            ("b7e", "b7s"),
            ("b7s", "b5all_body"),
            ("b7e", "b5all_body"),
        ]:
            stats[x + "-minus-" + y] = paired((terms[x] - terms[y])[:, :2], scales)
        out[group] = dict(
            molecules=len(ids),
            metrics={k: summarize(v) for k, v in terms.items()},
            paired=stats,
            worst={k: [ids[int(np.argmax(v[:, i]))] for i in range(2)] for k, v in terms.items()},
        )
        print(
            group,
            len(ids),
            {k: [round(t, 4) for t in v.mean(0)[:2]] for k, v in terms.items()},
            flush=True,
        )
    return out


@torch.inference_mode()
def run(root, route):
    audit = inspect(root, check_scores=False)
    folder = root / "probes"
    analysis = root / "analysis"
    save_json(audit, analysis / "audit.json")
    data = panel(folder)
    networks, files = frozen(route)
    results = {}
    cache = {}
    with np.load(folder / "points.npz") as grid:
        for r in data["records"]:
            uid = r["uid"]
            charges, checks = generate_tables(route, r, networks, files, cache)
            key = uid + "_base"
            grids = {str(s): tensor(grid[key + "_" + str(s)]) for s in data["scales"]}
            path = folder / (key + ".npz")
            if sha(path) != audit["references"][key]:
                raise ValueError("Changed reference")
            with np.load(path) as ref:
                values = {
                    k: score(q, None, tensor(r["x"]), grids, ref, None) for k, q in charges.items()
                }
            results[uid] = dict(
                group=r["group"],
                net=r["net"],
                band=r["band"],
                scores=values,
                charges={k: q.tolist() for k, q in charges.items()},
                checks=checks,
            )
    dest = analysis / "challenge_records.json"
    save_json(results, dest)
    output = dict(
        models=files,
        columns=COLUMNS,
        panel=PANEL,
        records=sha(dest),
        references=audit["references"],
        groups=compare(results),
        element_combinations=len(cache) // 2,
    )
    save_json(output, analysis / "challenge_report.json")
    verified = inspect(root)
    save_json(verified, analysis / "verification.json")
    print(verified, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("route", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    run(args.root, args.route)
