"""Audit transfer reference files and reconstruct fixed-charge errors with NumPy."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from verify_scale import check, point_scores, read

import qm_provenance

PANEL = "4c37ae4df06d9a981feca89ffac76229b2b2aef1d3bb9d97d3c94ad72ed31f84"
SELECTION = "6549979e6d16668cff414a8f80696e0729bbee6dc7ab71a778a7119c68c89279"
BANDS = (
    "I",
    "Br",
    "B",
    "P",
    "Si",
    "large_neutral",
    "large_positive",
    "large_negative",
    "cation2",
    "anion2",
)
METHODS = ("mbis", "b5x_direct", "b5all_direct", "b5x_body", "b5all_body", "b7s", "b7e")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def groups():
    return dict(
        all=BANDS, rare=BANDS[:5], large=BANDS[5:8], divalent=BANDS[8:], **{k: (k,) for k in BANDS}
    )


def panel(folder):
    p = read(check(folder / "panel.json", PANEL))
    check(folder / "selection.json", SELECTION)
    check(folder / "points.npz", p["points_sha256"])
    rows = p["records"]
    if (
        p["selection"] != SELECTION
        or p["scales"] != [1, 1.2, 1.6, 2.0]
        or len({r["uid"] for r in rows}) != 160
        or len({r["group"] for r in rows}) != 160
        or Counter(r["band"] for r in rows) != dict.fromkeys(BANDS, 16)
        or Counter(r["net"] for r in rows) != {0: 96, 1: 16, -1: 16, 2: 16, -2: 16}
    ):
        raise ValueError("Unexpected challenge set")
    return p


def inspect(root, *, check_scores=True):
    folder = root / "probes"
    book = panel(folder)
    hashes = {}
    meta = {}
    scores = {}
    calculator = None
    worst = 0.0
    count = 0
    if check_scores:
        summary = read(root / "analysis/challenge_report.json")
        detail = read(check(root / "analysis/challenge_records.json", summary["records"]))
        if summary["panel"] != PANEL or set(detail) != {r["uid"] for r in book["records"]}:
            raise ValueError("Inconsistent panel")
    with np.load(folder / "points.npz") as f:
        for r in book["records"]:
            uid = r["uid"]
            key = uid + "_base"
            file = folder / (key + ".npz")
            hashes[key] = digest(file)
            x = np.array(r["x"])
            if abs(x.mean(0)).max() > 1e-9:
                raise ValueError("Wrong coordinate origin")
            q0 = r["reference"]["q"]
            source_diff = np.array(q0) @ x
            mu = np.array(r["reference"]["mu"]).sum(0)
            with np.load(file) as ref:
                calculator = qm_provenance.calculator(ref, calculator)
                diff = abs(float(ref["electrons"]) - (sum(r["z"]) - r["net"]))
                if (
                    str(ref["panel_hash"]) != PANEL
                    or str(ref["version"]) != "2.15.1"
                    or diff > 1e-6
                    or not np.isfinite(diff)
                    or bool(ref["iodine"]) != (53 in r["z"])
                    or not np.isfinite(
                        [ref["energy"].item(), ref["homo"].item(), *ref["dipole"]]
                    ).all()
                ):
                    raise ValueError("Invalid electronic reference " + uid)
                p = {str(s): f[key + "_" + str(s)] for s in book["scales"]}
                for k, xyz in p.items():
                    if (
                        len(xyz) == 0
                        or xyz.shape != (len(ref[k]), 3)
                        or not (np.isfinite(xyz).all() and np.isfinite(ref[k]).all())
                    ):
                        raise ValueError("Probe failure " + uid)
                offsets = [
                    float(np.linalg.norm(source_diff + t * mu - ref["dipole"]) * 4.803204712570263)
                    for t in (1, -1)
                ]
                meta[uid] = dict(
                    band=r["band"],
                    net=r["net"],
                    electrons=diff,
                    source_D=offsets[0],
                    old_sign_D=offsets[1],
                    source_drift=abs(sum(q0) - r["net"]),
                    points=sum(len(v) for v in p.values()),
                    newton=bool(ref["newton"]),
                    homo_hartree=float(ref["homo"]),
                )
                if not check_scores:
                    continue
                tab = detail[uid]
                if (
                    set(tab["charges"]) != set(METHODS)
                    or set(tab["scores"]) != set(METHODS)
                    or any(tab[k] != r[k] for k in ("net", "group", "band"))
                ):
                    raise ValueError("Invalid table")
                scores[uid] = {}
                equivalent = np.asarray(r["graph"]["equivalent"])
                for k in METHODS:
                    q = np.array(tab["charges"][k])
                    if k == "mbis":
                        np.testing.assert_array_equal(q, q0)
                    elif (
                        abs(q.sum() - r["net"]) > 1e-10
                        or max(np.ptp(q[equivalent == i]) for i in np.unique(equivalent)) > 1e-10
                    ):
                        raise ValueError("Invalid charge conservation " + uid)
                    v = np.array(point_scores(x, q, p, ref))
                    if not np.isfinite(v).all():
                        raise ValueError("Nonfinite score")
                    np.testing.assert_allclose(v, tab["scores"][k], rtol=0, atol=1e-10)
                    scores[uid][k] = v
                    worst = max(worst, float(abs(v - tab["scores"][k]).max()))
                    count += len(v)
    audit = dict(
        entries=len(meta),
        points=sum(m["points"] for m in meta.values()),
        max_electron_error=max(m["electrons"] for m in meta.values()),
        n_newton=sum(m["newton"] for m in meta.values()),
        source_D=float(np.mean([m["source_D"] for m in meta.values()])),
        old_sign_D=float(np.mean([m["old_sign_D"] for m in meta.values()])),
        source_drift=max(m["source_drift"] for m in meta.values()),
        positive_homo=dict(Counter(m["band"] for m in meta.values() if m["homo_hartree"] > 0)),
    )
    if not check_scores:
        return dict(references=hashes, meta=meta, **audit)
    if hashes != summary["references"] or count != 5600 or set(summary["groups"]) != set(groups()):
        raise ValueError("Incomplete verification")
    for name, bands in groups().items():
        target = summary["groups"][name]
        for k in METHODS:
            v = np.array([scores[u][k] for u in scores if meta[u]["band"] in bands])
            if target["molecules"] != len(v):
                raise ValueError("Wrong band size")
            for key, values in (
                ("mean", v.mean(0)),
                ("median", np.median(v, axis=0)),
                ("p90", np.quantile(v, 0.9, axis=0)),
                ("maximum", v.max(0)),
            ):
                np.testing.assert_allclose(values, target["metrics"][k][key], rtol=0, atol=1e-10)
    return dict(static_values=count, max_error=worst, **audit)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--references-only", action="store_true")
    args = p.parse_args()
    print(
        json.dumps(
            inspect(args.root, check_scores=not args.references_only), indent=2, allow_nan=False
        )
    )
