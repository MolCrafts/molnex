"""Independent NumPy check of static tables, four ESP shells, dipoles and reported comparisons."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

PANEL = "2b2574765fc025a50fc4ade879981eec9fcb06d0b7e1025140eb989e658e880d"
NAMES = ("mbis", "b5x_direct", "b5x_body", "b5all_direct", "b5all_body")
KEY = "b5all_body-minus-b5x_body"


def check(path, digest):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"Digest mismatch {path}")
    return path


def read(path):
    return json.loads(path.read_text())


def resample(rows, expected):
    """One draw per scaffold. Each group in these datasets has exactly one entry."""
    if len({r["group"] for r in rows}) != len(rows):
        raise ValueError("Repeated scaffold")
    ordered = sorted(rows, key=lambda r: r["group"])
    changes = np.array(
        [np.subtract(r["scores"]["b5all_body"], r["scores"]["b5x_body"]) for r in ordered]
    )
    rng = np.random.default_rng(137)
    samples = []
    for _ in range(128):
        picks = rng.integers(len(rows), size=(32, len(rows)))
        samples.extend(changes[picks].mean(axis=1))
    left, right = np.quantile(samples, [0.025, 0.975], axis=0)
    if expected["replicates"] != len(samples):
        raise ValueError("Bootstrap count changed")
    for obs, name in (
        (changes.mean(axis=0), "mean"),
        (left, "lower"),
        (right, "upper"),
        ((changes < 0).mean(axis=0), "better"),
    ):
        np.testing.assert_allclose(obs, expected[name], atol=1e-10, rtol=0)
    return bool(np.all(right[:2] < 0))


def summarize(rows, report, *, bands):
    masks = {"all": np.ones(len(rows), bool)}
    q = np.array([r["net"] for r in rows])
    masks.update(positive=q > 0, negative=q < 0, neutral=q == 0)
    if bands:
        for band in ("small", "medium"):
            masks[band] = np.asarray([r["band"] == band for r in rows])
            for sign in ("positive", "negative", "neutral"):
                masks[band + "_" + sign] = masks[band] & masks[sign]
    checks = 0
    for name, ix in masks.items():
        group = report[name]
        if int(ix.sum()) != group["molecules"]:
            raise ValueError("Group size mismatch")
        for k, metrics in group["metrics"].items():
            arr = np.array([r["scores"][k] for r in rows])[ix]
            if not np.isfinite(arr).all():
                raise ValueError("Nonfinite scores")
            for what, obs in [
                ("mean", arr.mean(0)),
                ("median", np.quantile(arr, 0.5, axis=0)),
                ("p90", np.quantile(arr, 0.9, axis=0)),
                ("maximum", arr.max(0)),
            ]:
                np.testing.assert_allclose(obs, metrics[what], rtol=0, atol=1e-10)
                checks += obs.size
    return dict(values=checks, pass_both=resample(rows, report["all"]["paired"][KEY]))


def point_scores(coords, q, probes, ref):
    dip = np.linalg.norm(coords.T @ q - ref["dipole"]) * 4.803204712570263
    values = []
    for s in ("1.6", "1.0", "1.2", "2.0"):
        dist = np.linalg.norm(probes[s][:, None, :] - coords[None, :, :], axis=2)
        field = np.sum(q[None, :] / dist, axis=1) * 332.0637132991921
        values.append(np.sqrt(np.mean(np.square(field - ref[s]))))
    return [values[0], dip, *values[1:]]


def verify(root):
    analysis = root / "analysis"
    summary = read(analysis / "scale_report.json")
    folder = root / "external"
    panel = read(check(folder / "panel.json", PANEL))
    raw = read(check(analysis / "scale_records.json", summary["records"]))
    records = raw["records"]
    mols = {m["uid"]: m for m in panel["records"]}
    if (
        summary["panel"] != PANEL
        or set(mols) != set(raw["charges"])
        or len(mols) != 192
        or len(summary["references"]) != 240
        or summary["columns"] != ["esp_1.6", "dipole_D", "esp_1.0", "esp_1.2", "esp_2.0"]
    ):
        raise ValueError("Unexpected test inputs")
    worst = 0.0
    n = 0
    with np.load(check(folder / "points.npz", panel["points_sha256"])) as grid:
        for kind, size in (("base", 192), ("alt", 48)):
            rows = records[kind]
            if len(rows) != size or [r["uid"] for r in rows] != [
                uid for uid, m in mols.items() if kind == "base" or m["alt"] is not None
            ]:
                raise ValueError("Changed panel order or unmatched conformer")
            for row in rows:
                uid = row["uid"]
                key = uid + "_" + kind
                mol = mols[uid]
                if any(row[k] != mol[k] for k in ("net", "group", "band")):
                    raise ValueError("Record does not match panel")
                x = np.array((mol if kind == "base" else mol["alt"])["x"])
                probes = {str(s): grid[key + "_" + str(s)] for s in panel["scales"]}
                with np.load(check(folder / (key + ".npz"), summary["references"][key])) as ref:
                    if str(ref["panel_hash"]) != PANEL or not np.isfinite(ref["energy"]):
                        raise ValueError("Wrong QM reference")
                    for name in NAMES:
                        # Use exactly the same q for both geometries.
                        q = np.array(raw["charges"][uid][name])
                        if name == "mbis":
                            np.testing.assert_array_equal(q, mol["reference"]["q"])
                        else:
                            eq = np.array(mol["graph"]["equivalent"])
                            for group in np.unique(eq):
                                if np.ptp(q[eq == group]) > 1e-10:
                                    raise ValueError("Equivalent charge mismatch")
                            if abs(q.sum() - mol["net"]) > 1e-10:
                                raise ValueError("Net charge failure")
                        actual = point_scores(x, q, probes, ref)
                        err = float(np.max(np.abs(np.subtract(actual, row["scores"][name]))))
                        if not err < 1e-8:
                            raise ValueError((key, name, err))
                        n += len(actual)
                        worst = max(worst, err)
    out = {k: summarize(v, summary[k], bands=True) for k, v in records.items()}
    out.update(n_static_values=n, max_abs_difference=worst)
    if summary["primary"]["both"] != out["base"]["pass_both"]:
        raise ValueError("Inconsistent decision")
    held = read(analysis / "held_report.json")
    with gzip.open(check(analysis / "held_records.jsonl.gz", held["records"]), "rt") as f:
        rows = list(map(json.loads, f))
    if (
        len(rows) != 12552
        or len({r["uid"] for r in rows}) != len(rows)
        or {r["group"] for r in rows} & {m["group"] for m in mols.values()}
        or held["models"] != summary["models"]
    ):
        raise ValueError("Repeated or missing held molecules")
    out["held"] = summarize(rows, held, bands=False)
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    print(json.dumps(verify(cli.parse_args().root), indent=2, allow_nan=False))
