"""Test the last-step R1 response by an independent molecular linear solve."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from response_core import R1_ARM, initialize, response
from response_verify import COLUMNS, sampled, scores, solve

from nonbonded.identity import digest, read, save
from nonbonded.induction import ELEMENT
from r1_response import encode, readout
from r1_response.readout import require

BASELINE = "82097c2f37bd1145c20e25cbe950fec2fa7e078b8dc45a36cdce09daad915642"
SUMMARY = "9eea264dccb5c62e4e1d3ca7400c4fbc12bb246add3935954552bea581101074"
METHODS = ("element", "context", "r1")


def summarize(rows, values, primary=False):
    _, idx, counts = np.unique([r["group"] for r in rows], return_inverse=True, return_counts=True)
    matrices = {k: np.stack([values[r["uid"]][k] for r in rows]) for k in METHODS}
    stats = {}
    for m, x in matrices.items():
        groups = np.stack([np.bincount(idx, weights=t) / counts for t in x.T], 1)
        stats[m] = dict(
            mean=x.mean(0).tolist(),
            median=np.median(x, axis=0).tolist(),
            p90=np.quantile(x, 0.9, axis=0).tolist(),
            maximum=x.max(0).tolist(),
            equal_groups=groups.mean(0).tolist(),
        )
    report = dict(
        molecules=len(rows), scaffolds=len(counts), largest_group=int(counts.max()), scores=stats
    )
    if primary:
        report["paired"] = sampled(matrices["r1"] - matrices["element"], idx, counts)
        report["passed"] = all(x < 0 for x in report["paired"]["upper"][:2])
    return report


def observe(rec, ref, raw, idx, context, net, w):
    z = ref["z"]
    n = len(z)
    mask = raw["avg"][idx, :n, :n]
    alpha = readout.predict(z, mask.argmax(1).numpy(), context.numpy(), w)
    a = net(raw["element"][idx : idx + 1, :n], mask[None], context[None])
    np.testing.assert_allclose(alpha, a.numpy()[0], atol=1.0e-12, rtol=0)
    out, status = response(raw["xyz"][idx : idx + 1, :n], a)
    require(status.item() == 0 and rec["atoms"] == n, "Invalid tensor solve")
    torch.testing.assert_close(a[0], mask @ a[0], atol=1.0e-12, rtol=0.0)
    tensor, residual, eigen = solve(np.asarray(ref["x"]), alpha)
    err = float(abs(tensor - out[0].numpy()).max())
    require(err < 1.0e-9 and np.linalg.eigvalsh(tensor).min() > 0, "Independent response mismatch")
    return dict(
        alpha=alpha.tolist(), tensor=tensor.tolist(), error=err, residual=residual, eigen=eigen
    )


@torch.inference_mode()
def run(root, source, weights, release):
    torch.set_num_threads(2)
    out = root / "evaluation"
    stamp = readout.manifest(root / "release/manifest.json", release)
    w = readout.load(root / "release/response.npz", stamp["weights"])
    net = initialize(R1_ARM, "cpu")
    net.load_state_dict({k: torch.from_numpy(v) for k, v in w.items()}, strict=True)
    base, plan = encode.network(weights)
    require(plan == read(root / "evidence/features.json")["plan"], "Different R1 branch")
    prior = read(source / "analysis/response_tables.json", BASELINE)
    original = read(source / "analysis/response_report.json", SUMMARY)
    pred = {}
    audit = {}
    entries = []
    subsets = [("main", {"test"}), ("extra", {"showcase", "extra_CCSD", "extra_B3LYP"})]
    for section, parts in subsets:
        _, records, inputs, tensors = encode.original(source, section, parts, None)
        require(
            len(records) == (2460 if section == "main" else 64),
            "Unexpected test or extension count",
        )
        context, audit[section] = encode.hidden(records, tensors, base, inputs)
        for j, row in enumerate(records):
            uid = row["uid"]
            require(
                uid not in pred and (row["part"] != "test" or not row["pretrained"]),
                "Repeated or exposed test graph",
            )
            pred[uid] = observe(row, tensors[uid], inputs, j, context[j, : row["atoms"]], net, w)
        entries += records
    values = {}
    ranges = {z: [] for z in readout.SITES}
    for r in entries:
        uid = r["uid"]
        row = tensors[uid]
        target = np.asarray(row["A"])
        data = pred[uid]
        vals = {"r1": scores(np.asarray(data["tensor"]), target, r["atoms"])}
        for m in ("element", "context"):
            ref = prior[m][uid]
            if m == "element":
                np.testing.assert_allclose(
                    [ELEMENT[z] for z in row["z"]], ref["alpha"], rtol=0.0, atol=1e-12
                )
            tensor, _, _ = solve(np.asarray(row["x"]), np.asarray(ref["alpha"]))
            np.testing.assert_allclose(tensor, ref["tensor"], atol=1.0e-8, rtol=0.0)
            vals[m] = scores(tensor, target, r["atoms"])
        values[uid] = vals
        if r["part"] == "test":
            for z, a in zip(row["z"], data["alpha"], strict=True):
                ranges[z].append(a)
    groups = {
        p: summarize([r for r in entries if r["part"] == p], values, p == "test")
        for p in sorted(set(r["part"] for r in entries))
    }
    main = groups["test"]
    require(
        main["scaffolds"] == 728
        and main["largest_group"] == 516
        and original["columns"] == list(COLUMNS),
        "Changed metrics or groups",
    )
    by_element = {}
    for z, sites in ranges.items():
        subset = [r for r in entries if r["part"] == "test" and z in tensors[r["uid"]]["z"]]
        by_element[str(z)] = dict(
            alpha=np.quantile(sites, [0, 0.1, 0.5, 0.9, 1]).tolist(),
            sites=len(sites),
            **summarize(subset, values),
        )
    extremes = dict(
        max_error=max(p["error"] for p in pred.values()),
        max_residual=max(p["residual"] for p in pred.values()),
        min_eigen=min(p["eigen"] for p in pred.values()),
    )
    require(
        not (out / "predictions.json").exists() and not (out / "scores.json").exists(),
        "Scores already sealed",
    )
    data = save(out / "predictions.json", dict(predictions=pred, manifest=release))
    print(main["scores"]["r1"], main["paired"], main["passed"], extremes)
    print(
        save(
            out / "scores.json",
            dict(
                program=digest(__file__),
                predictions=data,
                manifest=release,
                prior=BASELINE,
                source=SUMMARY,
                columns=COLUMNS,
                checks=extremes,
                encoding=audit,
                groups=groups,
                elements=by_element,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "source", "weights"):
        p.add_argument(k, type=Path)
    p.add_argument("release")
    run(**vars(p.parse_args()))
