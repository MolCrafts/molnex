"""Audit the static tables and recompute the registered dimer comparisons with NumPy."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from splinter_stats import PRIMARY, by_pair, masks

from frozen_coulomb import PANEL
from pair_panel import SCALES, digest, read, write
from penetration_eval import REFERENCES, SCHEMA, poses
from spherical import METHODS, SITES, cross_distances, evaluate, slow


def records(folder, hashcode):
    b = read(folder.with_suffix(".json"), hashcode)
    p = folder.with_suffix(".npz")
    src = Path(__file__).parent
    if (
        b["sites"] != SITES
        or tuple(b["methods"]) != METHODS
        or b["file"] != digest(p)
        or b["code"] != digest(src / "penetration_eval.py")
        or b["kernel"] != digest(src / "spherical.py")
        or b["slow_max"] > 1e-8
    ):
        raise ValueError("Invalid calculation record")
    with np.load(p) as f:
        r = f["rows"]
    n = [m["n"] for m in b["pairs"]]
    if (
        r.dtype != SCHEMA
        or len(r) != b["count"]
        or not (np.diff(r["index"]) > 0).all()
        or not np.isfinite(r["reference"]).all()
        or not np.isfinite(r["energy"]).all()
        or not ((r["min_r"] > 0) & np.isfinite(r["min_r"])).all()
        or not np.isin(r["kind"], [0, 1, 2]).all()
    ):
        raise ValueError("Invalid score roster")
    np.testing.assert_array_equal(r["pair"], np.repeat(np.arange(len(n)), np.array(n, dtype=int)))
    return r, b


def describe(rows, pairs, mask):
    s = rows[mask]
    y = s["reference"]
    errors = s["energy"] - y[:, None]
    absolute = np.abs(errors)
    mae, used = by_pair(absolute, s["pair"], len(pairs))
    stats = dict(
        pair_mae=mae.mean(0),
        mae=absolute.mean(0),
        bias=errors.mean(0),
        rmse=np.mean(errors**2, 0) ** 0.5,
        p90=np.quantile(absolute, 0.9, axis=0),
        maximum=absolute.max(0),
    )
    each = {}
    for j, tag in enumerate(METHODS):
        i = int(absolute[:, j].argmax())
        d = mae[:, j] - mae[:, 0]
        pair = pairs[int(s["pair"][i])]
        each[tag] = dict(
            **{key: float(v[j]) for key, v in stats.items()},
            pair_change=float(d.mean()),
            pairs_improved=int((d < 0).sum()),
            worst=dict(
                pair=[pair["left"], pair["right"]],
                archive=pair.get("archive"),
                index=int(s["index"][i]),
                reference=float(y[i]),
                predicted=float(s["energy"][i, j]),
                distance=float(s["min_r"][i]),
            ),
        )
    perturb = {}
    for k in (2, 3):
        gap = np.abs(s["energy"][:, -1] - s["energy"][:, k])
        perturb[METHODS[k]] = dict(
            mean=float(gap.mean()), maximum=float(gap.max()), p90=float(np.quantile(gap, 0.9))
        )
    return dict(n=len(s), pairs=int(used.sum()), stats=each, native_difference=perturb)


def summarize(rows, pairs, groups):
    result = {name: describe(rows, pairs, mask) for name, mask in groups if mask.any()}
    # Independently recompute the primary endpoint using contiguous pair slices.
    points = np.cumsum([p["n"] for p in pairs])[:-1]
    reference = np.mean(
        [np.abs(a["energy"] - a["reference"][:, None]).mean(0) for a in np.split(rows, points)],
        axis=0,
    )
    np.testing.assert_allclose(
        reference, [result["main"]["stats"][k]["pair_mae"] for k in METHODS], rtol=0, atol=1e-10
    )
    return result


def collect(root, slow_checks=False):
    folder = root / "analysis"
    manifest = read(folder / "manifest.json")
    if manifest["sites"] != SITES or len(manifest["external"]) != 10:
        raise ValueError("Wrong number of archives")
    site = read(folder / "sites.json", SITES)
    table = site["tables"]
    panel = read(root / "probes/panel.json", PANEL)
    ref = read(root / "dimer.json", REFERENCES)
    dens = read(root / "density.json", ref["density"])
    rows, meta = records(folder / "scan", manifest["scan"])
    if len(rows) != 1638 or len(meta["pairs"]) != 91 or meta["source"] != REFERENCES:
        raise ValueError("Wrong scan")
    for j, p in enumerate(panel["cases"]):
        v = read(root / f"dimer/{j:02d}.json", ref["files"][str(j)])
        a = table["scan"][p["left"]]
        b = table["scan"][p["right"]]
        d = cross_distances(poses(panel["monomers"], p), len(a["z"]))
        tmp = rows[18 * j : 18 * j + 18]
        np.testing.assert_array_equal(tmp["reference"], [s["energy"] for s in v["values"]])
        np.testing.assert_array_equal(tmp["factor"], np.tile(SCALES, 3))
        np.testing.assert_array_equal(tmp["kind"], np.repeat(np.arange(3), 6))
        np.testing.assert_allclose(tmp["energy"], evaluate(d, a, b), rtol=0, atol=1e-10)
        if slow_checks:
            k = (j + 1) % 18
            np.testing.assert_allclose(tmp["energy"][k], slow(d[k], a, b), rtol=0, atol=1e-8)
    groups = [
        ("main", rows["factor"] > 0),
        ("compressed", rows["factor"] <= 0.78),
        ("far", rows["factor"] == 1.5),
    ]
    groups.extend((f"scale_{s:.2f}", rows["factor"] == s) for s in SCALES)
    groups.extend((f"pose_{j}", rows["kind"] == j) for j in range(3))
    scan = summarize(rows, meta["pairs"], groups)
    fragments = []
    pairs = []
    err = 0.0
    base = 0.0
    cases = 0
    for j, h in enumerate(manifest["external"]):
        tmp, m = records(folder / f"external/{j}", h)
        if (
            m["source"] != site["splinter"]
            or any(t["single"] for t in m["pairs"])
            or m["baseline_max"] > 1e-9
        ):
            raise ValueError("Wrong external benchmark")
        for sample in m["examples"]:
            r = tmp[sample["offset"]]
            k = m["pairs"][r["pair"]]
            a = table["prot"][k["left"]]
            b = table["lig"][k["right"]]
            d = cross_distances([sample["xyz"]], len(a["z"]))
            np.testing.assert_allclose(evaluate(d, a, b)[0], r["energy"], rtol=0, atol=1e-10)
            if slow_checks:
                np.testing.assert_allclose(slow(d[0], a, b), r["energy"], rtol=0, atol=1e-8)
            cases += 1
        err = max(err, m["slow_max"])
        base = max(base, m["baseline_max"])
        tmp["pair"] += len(pairs)
        pairs.extend(m["pairs"])
        fragments.append(tmp)
    external = np.concatenate(fragments)
    if len(external) != PRIMARY or len(pairs) != 8793 or cases != 144:
        raise ValueError("Wrong number of records")
    ext = summarize(external, pairs, ((s, q) for s, q in masks(external, pairs) if s != "all"))
    decision = {}
    for label, s in (
        ("scan", scan["main"]),
        ("compressed", scan["compressed"]),
        ("splinter", ext["main"]),
        ("lt2", ext["lt2"]),
    ):
        decision[label] = s["stats"]["native"]["pair_mae"] < s["stats"]["b5all"]["pair_mae"]
    return dict(
        scan=scan,
        external=ext,
        decision=decision,
        continue_matching=all(decision.values()),
        checks=dict(
            rotation_Ha=max(m["energy"] for m in dens["rotation"].values()),
            subtraction=meta["subtraction_max"],
            reverse=meta["reverse_max"],
            slow_scan=meta["slow_max"],
            slow_external=err,
            baseline=base,
            examples=cases,
        ),
        hashes=dict(
            manifest=digest(folder / "manifest.json"),
            sites=SITES,
            panel=PANEL,
            references=REFERENCES,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("--high-precision", action="store_true")
    a = p.parse_args()
    out = collect(a.root, a.high_precision)
    write(a.destination, out)
    for name, keys in (
        ("scan", ["main", "compressed", "far"]),
        (
            "external",
            ["main", "lt2", "2to3", "3to4", "ge4", "seen_0", "neutral", "one", "like", "opposite"],
        ),
    ):
        for k in keys:
            group = out[name][k]
            print(name, k, group["n"], [round(group["stats"][m]["pair_mae"], 5) for m in METHODS])
    print(out["checks"], out["decision"])
