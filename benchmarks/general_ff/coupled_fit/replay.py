"""Independent paired replay. Use raw graphs, scalar axes and the original selection rule."""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from coupled_fit import cache, fields, kernel
from fixed_fit.contract import digest, read, require, save
from generalization.geometry import pull
from medium_fit import geometry, training
from medium_fit import replay as paired
from rank_coulomb import kernel as coulomb
from rank_fit import terms
from rigid_force import radial
from rigid_force import replay as radial_replay


def original_criterion(large, token):
    meta = read(large / "release/manifest.json", token)
    proof = read(large / "results/replay.json", meta["replay"])
    require(
        meta["choice"] == proof["choice"] == paired.winners(proof["scores"])
        and proof["protocol"] == geometry.PROTOCOL
        and proof["arrays"] == digest(large / "results/development.npz")
        and proof["program"] == digest(Path(paired.__file__)),
        "Changed 65A deployment",
    )
    with np.load(large / "results/development.npz", allow_pickle=False) as f:
        d = dict(f)
    result = {}
    for mode in kernel.MODES:
        picked = proof["choice"][mode]
        initial = paired.summarize(d, mode)
        row = training.report(paired.summarize(d, picked), initial)
        paired.compare(row, proof["scores"][picked])
        result[mode] = dict(arm=picked, raw=initial.tolist(), metrics=row)
    return result


def decision(choice, scores, criteria):
    common = {}
    own = paired.gates(choice, scores)
    for mode in kernel.MODES:
        row = criteria[mode]
        baseline = row["metrics"]
        v = paired.metrics(scores[choice[mode]])
        report = training.report(v, np.asarray(row["raw"]))
        ratio = np.asarray(report["relative"]) / baseline["relative"]
        require(np.isfinite(ratio).all(), "Cannot compare normalizations")
        passes = bool(own[mode] and report["score"] < baseline["score"] and max(ratio) <= 1.12)
        common[mode] = dict(
            against=row["arm"],
            baseline=baseline["score"],
            score=report["score"],
            ratios=ratio.tolist(),
            own=own[mode],
            passed=passes,
        )
    return common


def separate(static, h, d, corrected):
    link = h["static"]
    report = read(static / "results/replay.json", link["replay"])
    p = static / "results/development.npz"
    require(
        report["arrays"] == digest(p) and report["choice"][fields.BRANCH] == link["arm"],
        "Wrong 72A selection",
    )
    meta = read(static / "cache/fitting.json", report["sources"]["data"])
    q = static / "cache/fitting.npz"
    require(meta["arrays"] == digest(q) and meta["records"] == h["records"], "Static labels order")
    with np.load(q, allow_pickle=False) as f, np.load(p, allow_pickle=False) as r:
        ids, valid = r["ids"], f["valid"]
        np.testing.assert_array_equal(f["dev"], d["dev"])
        np.testing.assert_array_equal(f["pair"], d["pair"])
        np.testing.assert_array_equal(ids, np.flatnonzero(valid & d["dev"]))
        error = r["error"][:, coulomb.ARMS.index(link["arm"])]
        current = corrected["cp"][valid[d["dev"]]]
        diff = float(abs(current - f["y"][ids] - error).max())
    require(len(ids) == 23246 and diff < 1.0e-7, "Static heads are not aligned")
    return diff


def physical(a, dataset, names, matrices):
    rows, _ = fields.source(a)
    sites, meta = fields.tables(a, rows)
    result = []
    groups = []
    for live, rec, x, _, _ in rows:
        if rec["split"] != "dev":
            continue
        groups.append(rec["pair"])
        left, right = sites[rec["left"]], sites[rec["right"]]
        for i in range(0, len(x), 96):
            v = x[i : i + 96]
            cp, force = radial.charge(left, right, *radial.displacement(v, len(left["z"])))
            z, _ = terms.fixed(left, right, v, force=live, zero=False, scalar=True)
            zero = np.zeros_like(force)
            result.append(
                dict(
                    cp=cp + z["delta"],
                    pol=z["polar"],
                    cp_force=force + z["delta_force"] if live else zero,
                    pol_force=z["polar_force"] if live else zero,
                )
            )
    require(groups == names, "Frame order changed")
    values = {k: np.concatenate([row[k] for row in result]) for k in fields.FIELDS}
    for key in matrices:
        for prefix, suffix in (("", ""), ("f_", "_force")):
            cp, pol = "cp" + suffix, "pol" + suffix
            change = values[cp] - dataset[cp]
            if key.endswith("mutual"):
                change += values[pol] - dataset[pol]
            if prefix:
                change[~dataset["domain"]] = 0.0
            dataset[prefix + key] += change
    dataset.update(values)
    return meta


def run(a):
    torch.set_num_threads(1)
    root = a.root
    checked = read(root / "evidence/readiness.json")
    h, d = pull(root / "cache", "fitting", a.stamp)
    chosen, sources = paired.choose(root, a.previous)
    require(
        h["protocol"] == fields.SPEC == checked["protocol"]
        and h["initial"] == geometry.BASE
        and checked["inputs"] == sources["data"] == a.stamp
        and h["static"] == checked["static"]
        and h["compare"] == checked["compare"],
        "Changed data or initial coefficients",
    )
    init = paired.starts(a.previous)
    for j, m in enumerate(kernel.MODES):
        np.testing.assert_array_equal(d["start"][:, j], init[m])
    matrices = {k: v["weights"] for k, v in chosen.items()} | init
    dataset, names, encoder = paired.join(
        a.large,
        a.previous,
        a.contacts,
        a.weights,
        a.base,
        a.des,
        a.production,
        a.small,
        matrices,
        h,
    )
    args = SimpleNamespace(**vars(a), mode="joint", release=h["static"]["weights"])
    extra = physical(args, dataset, names, matrices)
    require(extra["static"] == h["static"], "Wrong correction")
    radial_replay.check(dataset, h, d, names)
    np.testing.assert_array_equal(d["medium"][d["dev"]], dataset["medium"])
    diff = separate(a.static, h, d, dataset)
    norms = {m: paired.summarize(dataset, m) for m in kernel.MODES}
    start = read(root / "evidence/calibration.json")["initial"]
    scores = {}
    for k, rec in chosen.items():
        m = k.split("_")[-1]
        initial = training.report(norms[m], norms[m])
        paired.compare(initial, start[k])
        paired.compare(initial, h["controls"]["metrics"][k])
        actual = training.report(paired.summarize(dataset, k), norms[m])
        paired.compare(actual, rec["metrics"])
        scores[k] = dict(**actual, step=rec["step"])
        print(k, scores[k], flush=True)
    choice = paired.winners(chosen)
    require(choice == paired.winners(scores), "Changed choice")
    common = decision(choice, scores, original_criterion(a.large, h["compare"]))
    out = root / "results/development.npz"
    require(not out.exists(), "Already evaluated")
    np.savez(out, **dataset)
    doc = dict(
        sources=sources,
        protocol=fields.SPEC,
        base=geometry.BASE,
        program=digest(Path(__file__)),
        readiness=digest(root / "evidence/readiness.json"),
        native=checked["native"],
        choice=choice,
        scores=scores,
        arrays=digest(out),
        records=names,
        encoder=encoder,
        physical=extra,
        static_error=diff,
        compare=h["compare"],
        common=common,
        eligible={m: v["passed"] for m, v in common.items()},
    )
    print(choice, common, diff, save(out.with_name("replay.json"), doc))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (*cache.ARGS, "weights", "base", "des", "production", "small"):
        p.add_argument(k, type=Path)
    p.add_argument("stamp")
    run(p.parse_args())
