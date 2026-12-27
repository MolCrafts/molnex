"""Energy, finite interval slopes, and diagnostic forces on all registered distances."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from generalization import paired
from generalization.report import ENERGY
from long_range import curves, evaluate
from long_range.quality import boundaries
from nonbonded.identity import digest, read, save

TESTS = (*ENERGY, ("pe", "pol"), ("s30", "s26"), ("s30", "p27"))


def residuals(a, keys):
    pid = a["pid"]
    sizes = np.bincount(pid)
    if (sizes < 2).any() or not np.array_equal(pid, np.repeat(np.arange(len(sizes)), sizes)):
        raise ValueError("Different curve order")
    last = np.cumsum(sizes) - 1
    terminal = last[pid]
    same = pid[1:] == pid[:-1]
    delta = np.diff(a["gap"])
    if np.any(delta[same] <= 0) or not np.array_equal(a["order"][last], np.full(len(last), 99)):
        raise ValueError("Missing far field")
    energy, force, axis, slopes, shift = {}, {}, {}, {}, {}
    for k in keys:
        error = a[k] - a["energy"]
        energy[k] = error - error[terminal]
        f = a["f_" + k] - a["force"]
        force[k] = f
        axis[k] = f[:, 0]
        shift[k] = f - f[terminal]
        slopes[k] = np.zeros(len(pid) - 1)
        slopes[k][same] = -np.diff(energy[k])[same] / delta[same]
    return dict(energy=energy, force=force, axis=axis, slope=slopes, shift=shift), same


def summary(a, desc, errors, same, mask, draw):
    pid = a["pid"]
    out = {}
    for k, block in errors.items():
        submask = (same & mask[1:] & mask[:-1]) if k == "slope" else mask
        ids = pid[:-1] if k == "slope" else pid
        data = {n: v for n, v in block.items() if n != "pol" or np.isfinite(v[submask]).all()}
        out[k] = paired.aggregate(data, ids, submask, desc, TESTS, "monomers" if draw else None)
    net = np.linalg.norm(a["net"], axis=1)
    out["net"] = paired.aggregate({"reference": net}, pid, mask, desc)
    return out


def stats(info, a):
    section = info["section"]
    desc = info["records"]
    pid = a["pid"]
    n = len(desc)
    if len(set(r["pair"] for r in desc)) != n or not all(r["partition"] == section for r in desc):
        raise ValueError("Changed split")
    np.testing.assert_array_equal(np.bincount(pid), [g["frames"] for g in desc])
    main = np.asarray([g["label"] == "main" for g in desc])
    flags = np.asarray([g["polar_elements"] for g in desc])
    if main.sum() != curves.MAIN[section] or flags.sum() != 1 or not main[flags].all():
        raise ValueError("Coverage changed")
    np.testing.assert_array_equal(np.isfinite(a["pol"]), flags[pid])
    np.testing.assert_array_equal(np.isfinite(a["f_pol"]).all(1), flags[pid])
    err, same = residuals(a, (*info["methods"], "ff", "pol"))
    bins = boundaries(a["distance"])
    scopes = {
        "primary": main,
        "all_graphs": np.ones(n, bool),
        "pol": flags,
        "outside_primary": ~main,
    }
    for group in sorted({q["group"] for q in desc}):
        scopes["source_" + group] = main & np.array([g["group"] == group for g in desc])
    panels = {}
    for tag, mask in scopes.items():
        if not mask.any():
            continue
        intervals = bins if tag in ("primary", "all_graphs", "pol") else {"main": bins["main"]}
        by_range = {}
        for k, use in intervals.items():
            keep = use & mask[pid]
            if keep.any():
                by_range[k] = summary(a, desc, err, same, keep, tag == "primary" and k == "main")
        panels[tag] = by_range
    primary = panels["primary"]["main"]
    if (
        primary["energy"]["pairs"] != curves.MAIN[section]
        or primary["slope"]["pairs"] != curves.MAIN[section]
    ):
        raise ValueError("Missing pair on primary interval")
    return dict(
        section=section,
        reference_force_valid=False,
        pairs=n,
        main=int(main.sum()),
        pol_pairs=int(flags.sum()),
        pol_comparison="insufficient",
        results=panels,
    )


def run(root, section, key):
    path = root / "evaluation" / (section + ".npz")
    info = read(path.with_suffix(".json"), key)
    if (
        info["section"] != section
        or info["reserve"] != curves.RESERVE
        or info["arrays"] != digest(path)
        or info["program"] != digest(Path(evaluate.__file__))
    ):
        raise ValueError("Changed predictions")
    with np.load(path, allow_pickle=False) as f:
        a = dict(f)
    result = stats(info, a)
    result.update(
        versions=info["versions"],
        measurements=key,
        program=digest(Path(__file__)),
        bootstrap=digest(Path(paired.__file__)),
        checks=info["checks"],
    )
    for k, m in result["results"]["primary"]["main"].items():
        print(k, {tag: row["pair_mae"] for tag, row in m["metrics"].items()})
    print(save(path.with_name(section + "-results.json"), result))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("section", choices=curves.PARTITIONS)
    p.add_argument("key")
    run(**vars(p.parse_args()))
