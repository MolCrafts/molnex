"""NumPy-only reconstruction of B7 static scores and paired confidence intervals."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from verify_scale import check, point_scores, read

PANEL = "2b0b2f50fce8c169e3ccd14c06a051ef6cae8ceb90fafc4e5f620bbfd28437f0"
NAMES = {"b5x_direct", "b5all_direct", "b5x_body", "b5all_body", "b7e", "b7s", "mbis"}


def references(root):
    folder = root / "probes"
    panel = read(check(folder / "panel.json", PANEL))
    check(folder / "selection.json", panel["selection"])
    hashes = {}
    probes = Counter()
    versions = Counter()
    errors = []
    with np.load(check(folder / "points.npz", panel["points_sha256"])) as grid:
        for r in panel["records"]:
            for kind in ("base", "alt"):
                if kind == "alt" and not r["alt"]:
                    continue
                key = r["uid"] + "_" + kind
                path = folder / (key + ".npz")
                with path.open("rb") as f:
                    hashes[key] = hashlib.file_digest(f, "sha256").hexdigest()
                with np.load(path) as ref:
                    if (
                        str(ref["panel_hash"]) != PANEL
                        or not np.isfinite(ref["energy"])
                        or ref["dipole"].shape != (3,)
                        or not np.isfinite(ref["dipole"]).all()
                    ):
                        raise ValueError(f"Bad reference {key}")
                    versions[str(ref["version"])] += 1
                    for v in panel["scales"]:
                        points = grid[key + "_" + str(v)]
                        value = ref[str(v)]
                        if (
                            not len(points)
                            or points.shape != (len(value), 3)
                            or not np.isfinite(points).all()
                            or not np.isfinite(value).all()
                        ):
                            raise ValueError(f"Bad probes {key}")
                        probes[kind] += len(points)
                    if kind == "base":
                        table = r["reference"]
                        d = np.array(table["q"]) @ np.array(r["x"]) - ref["dipole"]
                        mu = np.array(table["mu"]).sum(0)
                        errors.append([np.linalg.norm(d + mu), np.linalg.norm(d - mu)])
    err = np.asarray(errors) * 4.803204712570263
    if (
        len(err) != 288
        or len(hashes) != 384
        or len(versions) != 1
        or not np.isfinite(err).all()
        or err[:, 0].mean() * 10 >= err[:, 1].mean()
    ):
        raise ValueError("Incomplete QM reference set or incorrect sign")
    return dict(
        references=hashes,
        probe_counts=dict(probes),
        versions=dict(versions),
        mean_D=err.mean(0).tolist(),
        max_D=err.max(0).tolist(),
    )


def intervals(rows, report):
    if len({r["group"] for r in rows}) != len(rows):
        raise ValueError("Repeated groups")
    rows = sorted(rows, key=lambda r: r["group"])
    values = {s: np.array([r["scores"][s] for r in rows]) for s in NAMES}
    for k, v in values.items():
        for name, val in (
            ("mean", v.mean(0)),
            ("median", np.median(v, 0)),
            ("p90", np.quantile(v, 0.9, axis=0)),
            ("maximum", v.max(0)),
        ):
            np.testing.assert_allclose(val, report["metrics"][k][name], atol=1e-10, rtol=0)
    decisions = {}
    for key, stats in report["paired"].items():
        a, b = key.split("-minus-")
        diff = values[a] - values[b]
        rng = np.random.default_rng(137)
        draws = np.concatenate(
            [diff[rng.integers(len(rows), size=(32, len(rows)))].mean(1) for _ in range(128)]
        )
        lo, hi = np.percentile(draws, [2.5, 97.5], axis=0)
        if stats["replicates"] != 4096:
            raise ValueError("Wrong replicate count")
        for label, v in [
            ("mean", diff.mean(0)),
            ("lower", lo),
            ("upper", hi),
            ("better", (diff < 0).mean(0)),
        ]:
            np.testing.assert_allclose(v, stats[label], atol=1e-10, rtol=0)
        decisions[key] = bool((hi[:2] < 0).all())
    return decisions


def verify(root):
    folder = root / "probes"
    stats = read(root / "analysis/route_report.json")
    audit = references(root)
    if stats["references"] != audit["references"] or stats["panel"] != PANEL:
        raise ValueError("Changed references")
    panel = read(check(folder / "panel.json", PANEL))
    mols = {r["uid"]: r for r in panel["records"]}
    actual = read(check(root / "analysis/route_records.json", stats["records"]))
    maximum = n = 0
    tests = {}
    with np.load(check(folder / "points.npz", panel["points_sha256"])) as grid:
        for kind, expected in (("base", 288), ("alt", 96)):
            rows = actual["records"][kind]
            selected = {k for k, r in mols.items() if kind == "base" or r["alt"]}
            if len(rows) != expected or {r["uid"] for r in rows} != selected:
                raise ValueError("Unexpected panel membership")
            for r in rows:
                uid = r["uid"]
                graph = mols[uid]
                if any(graph[key] != r[key] for key in ("group", "band", "net")):
                    raise ValueError(uid)
                x = np.array(graph["x"] if kind == "base" else graph["alt"]["x"])
                key = uid + "_" + kind
                eq = np.array(graph["graph"]["equivalent"])
                params = actual["charges"][uid]
                if set(params) != NAMES or set(r["scores"]) != NAMES:
                    raise ValueError(uid)
                points = {str(s): grid[key + "_" + str(s)] for s in panel["scales"]}
                with np.load(folder / (key + ".npz")) as ref:
                    for label, q0 in params.items():
                        q = np.asarray(q0)
                        if label == "mbis":
                            np.testing.assert_array_equal(q, graph["reference"]["q"])
                        elif (
                            abs(q.sum() - graph["net"]) > 1e-10
                            or max(np.ptp(q[eq == k]) for k in np.unique(eq)) > 1e-10
                        ):
                            raise ValueError("Invalid charge table")
                        scores = point_scores(x, q, points, ref)
                        err = float(abs(np.subtract(scores, r["scores"][label])).max())
                        if not err < 1e-8:
                            raise ValueError((key, label, err))
                        maximum = max(maximum, err)
                        n += len(scores)
            tests[kind] = intervals(rows, stats[kind]["all"])
    primary = stats["primary"]
    pairs = tests["base"]
    if any(pairs[k] != v for k, v in primary["decisions"].items()):
        raise ValueError("Test interpretation changed")
    s, e = pairs["b7s-minus-b5all_direct"], pairs["b7e-minus-b5all_direct"]
    winner = "b5all_direct"
    if e:
        winner = "b7e"
    if s and (not e or not pairs["b7e-minus-b7s"]):
        winner = "b7s"
    if primary["preferred_direct"] != winner or n != 13440:
        raise ValueError("Wrong branch or missing values")
    return dict(static_values=n, max_error=maximum, preferred_direct=winner, tests=tests)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    cli.add_argument("--references-only", action="store_true")
    args = cli.parse_args()
    print(
        json.dumps(
            (references if args.references_only else verify)(args.root), indent=2, allow_nan=False
        )
    )
