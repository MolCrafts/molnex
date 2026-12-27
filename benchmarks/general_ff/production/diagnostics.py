"""Analyze gaps to independent QM only after selection. No fitted charges leave this module."""

from __future__ import annotations

from contextlib import ExitStack

import numpy as np
import torch

from medium.assess import verified_scores
from medium.point_bounds import decompose, frame
from medium.residuals import observables, squared_terms
from medium.validate_reference import checked, digest, read
from production.assessment import field, methods
from production.decomposition import HEADS, LABELS, analyze, reconcile
from production.panel_tables import PANELS, arguments, inventory, load_tables
from production.quantum import inspect
from qm_report import raw_parameters, tensor
from train import save_json


def fields(folder, uid, store, row, receipt):
    key = uid + "_base"
    path = folder / (key + ".npz")
    if receipt:
        checked(path, receipt["reference"])
    grids = {scale: store[key + "_" + scale] for scale in ("1.0", "1.2", "1.6", "2.0")}
    with np.load(path) as archive:
        ref = {k: archive[k] for k in archive.files}
    inspect(folder.name, row, grids, ref)
    return grids, ref


def signed_errors(g, raw, pos, points, data):
    grid = tensor(points["1.6"])
    ref = observables(pos, grid, *raw_parameters(g))
    truth = [data[k][1] for k in LABELS]
    results = {}
    for name in HEADS:
        prediction = observables(pos, grid, *raw[name])
        results[name] = [
            squared_terms(*v).tolist() for v in zip(prediction, ref, truth, strict=True)
        ]
    return results


def limits(data, row, charges):
    return {k: decompose(data, row["graph"]["equivalent"], row["net"], charges, k) for k in LABELS}


@torch.inference_mode()
def run(a):
    torch.set_num_threads(1)
    books, graphs = inventory(a.root, a.conditioned, a.route, a.challenge)
    params, pred, stamps = load_tables(a.root, graphs, test=a.pilot_test)
    path = a.root / "analysis"
    records = {}
    if not a.pilot_test:
        summary = read(path / "molecular.json")
        if summary["tables"] != stamps or summary["source"] != read(path / "frozen.json")["source"]:
            raise ValueError("Parameter provenance changed")
        scores = read(checked(path / "records.json", summary["individual"]))
        records = {(r["subset"], r["uid"]): r for r in scores}
    linked = {row["uid"]: row for row in books["alternate"][1]}
    output = []
    with ExitStack() as stack:
        grids = {k: stack.enter_context(np.load(a.root / k / "points.npz")) for k in PANELS}
        for first in books["independent"][1]:
            uid = first["uid"]
            paired = uid in linked
            if a.pilot_test and (
                not paired or not all((a.root / k / (uid + "_base.npz")).is_file() for k in PANELS)
            ):
                continue
            pair = [("independent", "independent", first)]
            if paired:
                pair.append(("alternate", "second", linked[uid]))
            systems = []
            expected = []
            result = dict(uid=uid)
            charges = {}
            for name, sub, geom in pair:
                row = None if a.pilot_test else records[sub, uid]
                points, ref = fields(a.root / name, uid, grids[name], geom, row)
                x = tensor(geom["x"])
                data = frame(geom["x"], points, ref)
                systems.append(data)
                raw = methods(geom, x, params[uid], pred[uid])
                if a.pilot_test:
                    raw_scores, _ = verified_scores(geom["x"], raw, points, ref, field())
                    row = dict(scores=raw_scores)
                expected.append(row)
                if name == "independent":
                    result["signed"] = signed_errors(first, raw, x, points, data)
                    charges = {m: raw[m][0].numpy() for m in ("r1", "b8m", "b7s")}
                    result["source"] = limits(systems, first, charges)
                else:
                    for m, q in charges.items():
                        np.testing.assert_array_equal(q, raw[m][0].numpy())
                    result["shared"] = limits(systems, first, charges)
            reconcile(result, expected[0], expected[1] if paired else None)
            output.append(result)
            if len(output) % 128 == 0:
                print("verified", len(output), flush=True)
            if a.pilot_test and len(output) == 8:
                break
    if a.pilot_test:
        if len(output) != 8:
            raise ValueError("Not enough completed control pairs")
        print("Integration only, eight previous-model paired replays OK")
        return
    report = analyze(output, scores)
    out = path / "diagnostic-records.json"
    save_json(output, out)
    report.update(source=summary["source"], individual=digest(out), frames=summary["individual"])
    save_json(report, path / "diagnostics.json")
    print("verified", len(output), report["bounds"]["shared"])


if __name__ == "__main__":
    p = arguments()
    p.add_argument("--pilot-test", action="store_true")
    run(p.parse_args())
