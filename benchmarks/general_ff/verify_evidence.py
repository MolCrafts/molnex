"""Reconstruct the reported score summaries without models, labels or chemistry packages.

Requires NumPy. The historical diagnostic uses two columns, and the full
permanent diagnostics retain additional columns and different references.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def records(root, name):
    with gzip.open(root / (name + ".jsonl.gz"), "rt") as f:
        return list(map(json.loads, f))


def ids(rows):
    result = {r["uid"]: (r["group"], r["net"]) for r in rows}
    if len(result) != len(rows):
        raise ValueError("Duplicate molecule")
    return result


def scaffolds(rows):
    return {r["group"] for r in rows}


def resample(rows, model, baseline, reference):
    # Separate implementation of cluster sampling, matching the registered RNG.
    by_group = {}
    deltas = []
    for row in rows:
        s = row["scores"]
        d = np.subtract(s[model], s[baseline])
        by_group.setdefault(row["group"], []).append(d)
        deltas.append(d)
    blocks = [np.array(by_group[k]) for k in sorted(by_group)]
    totals = np.array([b.sum(0) for b in blocks])
    sizes = np.array([len(b) for b in blocks])
    rng = np.random.default_rng(137)
    draws = []
    for _ in range(128):
        take = rng.integers(len(blocks), size=(32, len(blocks)))
        draws.extend(totals[take].sum(1) / sizes[take].sum(1)[:, None])
    lower, upper = np.quantile(draws, [0.025, 0.975], axis=0)
    for actual, k in [(lower, "lower"), (upper, "upper"), (np.mean(deltas, 0), "mean")]:
        np.testing.assert_allclose(actual, reference[k], atol=1e-10, rtol=0)
    return {
        "mean": np.mean(deltas, 0)[:2].tolist(),
        "lower": lower[:2].tolist(),
        "upper": upper[:2].tolist(),
        "both_improve": bool(np.all(upper[:2] < 0)),
    }


def audit(rows, stats, reference="mbis"):
    index = ids(rows)
    net = np.array([r["net"] for r in rows])
    groups = np.array([r["group"] for r in rows])
    masks = dict(
        all=np.ones(len(rows), dtype=bool), positive=net > 0, negative=net < 0, neutral=net == 0
    )
    if "small_neutral" in stats:
        light = np.array(
            [8 <= r["n"] <= 18 and r["heavy"] <= 10 and r["max_z"] <= 17 for r in rows]
        )
        masks.update(
            plus_one=net == 1,
            minus_one=net == -1,
            multivalent=abs(net) > 1,
            small_neutral=light & (net == 0),
            small_positive=light & (net == 1),
            small_negative=light & (net == -1),
        )
    data = {
        k: np.array([r["scores"][k] for r in rows], dtype=float) for k in stats["all"]["metrics"]
    }
    if not all(np.isfinite(x).all() for x in data.values()):
        raise ValueError("Bad values")
    checks = 0
    for label, mask in masks.items():
        if not mask.any():
            if label in stats:
                raise ValueError("Empty category")
            continue
        ref = stats[label]
        if (int(mask.sum()), len(set(groups[mask]))) != (ref["molecules"], ref["scaffolds"]):
            raise ValueError(f"Wrong count for {label}")
        for k, s in ref["metrics"].items():
            width = len(s["mean"])
            values = data[k][mask, :width]
            q = np.quantile(values, [0.5, 0.9, 1.0], axis=0)
            for key, value in [
                ("mean", values.mean(0)),
                ("median", q[0]),
                ("p90", q[1]),
                ("maximum", q[2]),
            ]:
                np.testing.assert_allclose(value, s[key], atol=1e-9, rtol=0)
                checks += width
            if k != reference:
                delta = values - data[reference][mask, :width]
                np.testing.assert_allclose(
                    delta.mean(0), ref["paired_vs_reference"][k]["mean"], atol=1e-9, rtol=0
                )
                checks += width
    return {"molecules": len(index), "scaffolds": len(set(groups)), "summary_values": checks}


def verify(root, include_transfer=True):
    out = {}
    legacy = {}
    for name in ("comparison", "density-b5-b5x", "projection-b5-b5x"):
        rows = records(root, name)
        if legacy and ids(rows) != legacy:
            raise ValueError("Historical held set mismatch")
        legacy = ids(rows)
        out[name] = audit(rows, read(root / (name + ".json")))
    raw = records(root, "unseen")
    out["unseen"] = audit(raw, read(root / "unseen.json"))
    old_groups = {v[0] for v in legacy.values()}
    if old_groups & scaffolds(raw):
        raise ValueError("Repeated scaffold")
    new = {r["uid"]: r for r in raw if r["net"]}
    cohort = {
        uid
        for uid, r in new.items()
        if abs(r["net"]) == 1 and 19 <= r["n"] <= 34 and 11 <= r["heavy"] <= 16 and r["max_z"] <= 17
    }
    del raw
    matched = read(root / "matched.json")
    ions = records(root, "ion_held")
    if set(matched["selected"]) != cohort or set(legacy) & set(ids(ions)):
        raise ValueError("Matched or historical subset mismatch")
    known = [r for r in ions if r["split"] == "known_held"]
    extra = [r for r in ions if r["split"] == "new_held"]
    if (
        not scaffolds(known) <= old_groups
        or ids(extra) != ids(list(new.values()))
        or len(known) + len(extra) != len(ions)
    ):
        raise ValueError("Unexpected overlap")
    ion_held = read(root / "ion_held.json")
    if (
        ion_held["records"] != digest(root / "ion_held.jsonl.gz")
        or matched["source"] != ion_held["records"]
    ):
        raise ValueError("Wrong ion records")
    for label, rows in [("total", ions), ("new_held", extra), ("known_held", known)]:
        out[label] = audit(rows, ion_held[label])
    for label, flag in [("matched", True), ("other", False)]:
        rows = [r for r in extra if (r["uid"] in cohort) == flag]
        out[label] = audit(rows, matched[label])
        out[label]["effect"] = resample(
            rows, "b6_body", "b5x_body", matched[label]["all"]["b6_minus_b5x"]["body"]
        )
    qm = read(root / "qm_records.json")["records"]
    a = read(root / "qm_report.json")
    b = read(root / "orientation.json")
    if not ids(qm["alt"]).items() <= ids(qm["base"]).items():
        raise ValueError("Not the same molecules")
    for label in ("base", "alt"):
        out["qm_" + label] = audit(qm[label], a[label])
        out["orientation_" + label] = audit(b["records"][label], b[label])
        if ids(qm[label]) != ids(b["records"][label]):
            raise ValueError("Rigid test changed the panel")
        out["qm_" + label]["effect"] = resample(
            qm[label], "b5x_project", "mbis", a[label]["all"]["paired_vs_reference"]["b5x_project"]
        )
    x = read(root / "ion_report.json")
    out["ion_qm"] = audit(x["records"], x, "b5x_body")
    reserved = old_groups | scaffolds(extra)
    if reserved & scaffolds(qm["base"]) or (reserved | scaffolds(qm["base"])) & scaffolds(
        x["records"]
    ):
        raise ValueError("QM and evaluation scaffold overlap")
    out["ion_qm"]["effect"] = resample(
        x["records"], "b6_body", "b5x_body", x["all"]["b6_minus_b5x"]["body"]
    )
    if x["primary_pass"] != out["ion_qm"]["effect"]["both_improve"]:
        raise ValueError("Primary decision mismatch")
    if include_transfer:
        t = read(root / "transfer_report.json")
        if ids(t["records"]) != ids(x["records"]) or t["models"] != x["models"]:
            raise ValueError("Wrong paired geometry records")
        for kind in ("base", "mmff"):
            sub = [dict(r, scores=r[kind]["scores"]) for r in t["records"]]
            out["transfer_" + kind] = audit(sub, t[kind], "mbis" if kind == "base" else "b5x_body")
            out["transfer_" + kind]["effect"] = resample(
                sub, "b6_body", "b5x_body", t[kind]["all"]["b6_minus_b5x"]["body"]
            )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = verify(args.root)
    if args.output:
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(sum(v["summary_values"] for v in result.values()), "scalar summaries verified")
    print("B5x vs MBIS", result["qm_base"]["effect"])
    print("B6 vs B5x", result["ion_qm"]["effect"])
