"""Generate fixed permanent and induced terms without opening confirmation labels.

All calls to the network are isolated graph evaluations. The 31B perturbation
is a development-only stress test. It cannot enter a training cache.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from cloud_fit import sites
from coupled_fit import audit
from cross_domain.freeze import B8M, PROJECTION
from fixed_fit.contract import digest, read, require, save
from medium import shards
from medium_contacts import panel
from medium_fit import cache
from medium_fit import geometry as medium
from nonbonded.induction import alpha
from nonbonded.pair_export import MASS
from rank_coulomb import cache as static_cache
from rank_coulomb import freeze, geometry, physics, selection
from rank_fit import data, terms
from reference import ELEMENTS
from rigid_force import radial
from static_cloud import lookup

SPEC = "3e37120fbf55b2307d0289679b2f0629c91a0bca94d0ddcf2845423d03234ce8"
BRANCH = "r2_joint"
FIELDS = ("cp", "cp_force", "pol", "pol_force")
ARGS = "root previous large contacts static des base weights".split()


def binding(static, token):
    require(bool(token) and token == selection.SIGNED, "Static weights not frozen")
    release = read(static / "release/manifest.json", token)
    report = read(static / "results/replay.json", release["replay"])
    arm = release["choice"][BRANCH]
    require(
        report["choice"] == release["choice"] and arm in ("r2_k_joint", "r2_qk_joint"),
        "Wrong branch",
    )
    item = report["scores"][arm]
    metrics = item["metrics"]
    approved = bool(metrics["recommend"] and metrics["relative"][2] < 1.0)
    return dict(
        weights=token,
        arm=arm,
        step=item["step"],
        branch=BRANCH,
        metrics=metrics,
        approved=approved,
        replay=release["replay"],
    )


def source(a):
    require(digest(a.root / "evidence/training.md") == SPEC, "Modified protocol")
    x, y, names, doc = cache.arrays(a.large, a.contacts, a.previous)
    columns = (*FIELDS, "n", "dev", "r", "atoms")
    ref = {k: np.concatenate([x[k], y[k]]) for k in columns}
    ref["live"] = np.r_[x["has_force"], np.ones(len(y["cp"]), bool)]
    require(
        len(ref["cp"]) == 235138 and len(ref["r"]) == 17656093 and ref["live"].sum() == 22080,
        "Wrong domain counts",
    )
    rows = list(data.geometry(a.des, a.base, names[:6852]))
    rows.extend(
        (
            True,
            rec,
            panel.cartesian(doc, rec, True),
            doc["monomers"][rec["left"]],
            doc["monomers"][rec["right"]],
        )
        for part, n in medium.PARTS.items()
        for _, rec in panel.selected(doc, part, n)
    )
    require([r[1]["pair"] for r in rows] == names and len(names) == 9604, "Unexpected frame order")
    return rows, ref


def inputs(a):
    rec, cols = geometry.pull(
        a.static,
        "geometry",
        static_cache.GEOMETRY,
        ("features", "fields", "count", "net", "anchor"),
    )
    require(
        rec["rank"] == medium.PARENT
        and rec["large"] == cache.GEOMETRY
        and rec["r1"] == B8M
        and rec["projection"] == PROJECTION == digest(a.weights / "31B/projection.npz")
        and rec["coupling"] == digest(Path(physics.__file__))
        and rec["program"] == digest(Path(geometry.__file__)),
        "Different graphs, ranks or projection",
    )
    ids = rec["book"]["ids"]
    static_cache.verify_catalog(ids, cols)
    p = np.cumsum(np.r_[0, cols["count"]], dtype=int)
    return {k: (slice(p[i], p[i + 1]), cols["net"][i]) for i, k in enumerate(ids)}, cols


def correction(a):
    if a.mode == "joint":
        link = binding(a.static, a.release)
        require(link["approved"], "No paired fit under 78A protocol")
        selected = selection.load(a.weights, selection.plan(a.weights, sorted(MASS), 2, "joint"))
        w = freeze.recover(a.static, BRANCH, a.release)
        np.testing.assert_array_equal(w, selected[1])
        return w, False, link
    require(a.release is None and a.mode in ("original", "diagnostic"), "Invalid request")
    if a.mode == "diagnostic":
        cloud = lookup.load(a.weights, lookup.plan(a.weights, sorted(MASS)))
        return cloud[1], True, dict(branch="31B", approved=False)
    return np.zeros((256, 2)), False, dict(branch="R1", approved=False)


def table(original, descriptor, w, effective):
    q, grid = sites.correct(*descriptor, w, effective)
    require(
        abs(sum(q) - original["net"]) < 1e-10 and np.isfinite(grid).all() and np.isfinite(q).all(),
        "Invalid charges",
    )
    return dict(
        original, q=q.tolist(), grid=grid.tolist(), alpha=alpha(original, "element").tolist()
    )


def tables(a, rows):
    index, cols = inputs(a)
    model, _ = shards.load(a.weights / "b8m", ELEMENTS, "joint", expected_hash=B8M)
    w, effective, link = correction(a)
    with np.load(a.weights / "31B/projection.npz", allow_pickle=False) as f:
        transform = dict(f)
    memo = {}
    result = {}
    err = 0.0
    for _, rec, _, one, two in rows:
        for label, info in (("left", one), ("right", two)):
            k = rec[label]
            s = info["smiles"]
            if k in result:
                require(result[k]["smiles"] == s and result[k]["z"] == info["z"], "Ambiguous site")
                continue
            if s not in memo:
                site, hf = physics.encode(s, model, transform)
                memo[s] = (table(site, hf, w, effective), hf)
            site, hf = memo[s]
            sl, net = index[k]
            require(
                site["z"] == info["z"] and site["net"] == net, "Wrong order or molecular charge"
            )
            for value, key in zip(hf, ("features", "fields"), strict=True):
                err = max(err, float(abs(value - cols[key][sl]).max()))
            result[k] = site
    require(len(result) == 961 and len(memo) == 961 and err < 1e-10, "Training features mismatch")
    return result, dict(static=link, graphs=len(memo), sites=len(cols["count"]), parity=err)


def physical(a, b, x, live):
    d, r = radial.displacement(x, len(a["z"]))
    cloud, fc = radial.charge(a, b, d, r)
    pieces = []
    pivot = 1e6
    err = 0.0
    for i in range(0, len(x), 128):
        part, qa = terms.fixed(a, b, x[i : i + 128], force=live, zero=False)
        pieces.append(part)
        pivot = min(pivot, qa["minimum_eigenvalue"])
        err = max(err, qa["residual"])

    def merge(k):
        return np.concatenate([v[k] for v in pieces])

    out = dict(cp=cloud + merge("delta"), pol=merge("polar"))
    if live:
        out.update(cp_force=fc + merge("delta_force"), pol_force=merge("polar_force"))
    return out, r, pivot, err


def coverage(rows):
    tags = set()
    selected = set()
    for j, (_, meta, _, a, b) in enumerate(rows):
        atoms = set(a["z"] + b["z"])
        group = "medium" if j >= 6852 else ("organic" if j >= 2244 else "des")
        new = {(group, meta["split"], c) for c in atoms}
        if new - tags or j % 317 == 0 or j in (2243, 2244, 6851, 6852, 9283, 9284, len(rows) - 1):
            selected.add(j)
            tags.update(new)
    return selected


def label(a):
    return a.mode + ("-probe" if a.probe else "")


def run(a):
    torch.set_num_threads(1)
    start = perf_counter()
    rows, ref = source(a)
    book, meta = tables(a, rows)
    chosen = coverage(rows)
    print("preflight", meta["graphs"], meta["parity"], len(chosen), flush=True)
    out = {k: ref[k].copy() for k in FIELDS}
    fd = {}
    peaks = {k: 0.0 for k in FIELDS}
    pivot = 1e6
    residual = 0.0
    pos = loc = count = frames = 0
    live_dev = a.mode == "diagnostic"
    for j, (live, rec, x, _, _) in enumerate(rows):
        sl = slice(pos, pos + len(x))
        pos = sl.stop
        dev = rec["split"] == "dev"
        a1, b1 = book[rec["left"]], book[rec["right"]]
        n1, n2 = len(a1["z"]), len(b1["z"])
        require(
            rec["split"] in ("fit", "dev")
            and np.all(ref["live"][sl] == live)
            and np.all(ref["dev"][sl] == dev)
            and np.all(ref["n"][sl] == n1 * n2)
            and np.all(ref["atoms"][sl] == n1 + n2),
            "Wrong fragments or split",
        )
        part = slice(loc, loc + len(x) * n1 * n2)
        loc = part.stop
        if (live_dev and not dev) or (a.probe and j not in chosen):
            continue
        vals, r, lo, res = physical(a1, b1, x, live or j in chosen)
        if j in chosen:
            fd[str(j)] = audit.check(a1, b1, x[0], vals)
        require(np.max(abs(r.ravel() - ref["r"][part])) < 1e-12, "Geometry mismatch")
        for k in FIELDS:
            if k.endswith("_force") and not live:
                require(not ref[k][sl].any(), "Unexpected DES force labels")
                continue
            v = vals[k]
            require(np.isfinite(v).all(), "Nonfinite terms")
            diff = float(abs(v - ref[k][sl]).max())
            if a.mode == "original":
                require(
                    diff < (1e-6 if k.endswith("_force") else 1e-7),
                    ("Reproduction failure", j, k, diff),
                )
            peaks[k] = max(peaks[k], diff)
            out[k][sl] = v
        count += 1
        frames += len(x)
        pivot = min(pivot, lo)
        residual = max(residual, res)
        if count % 512 == 0 or count == 1:
            print("paired", count, j, frames, round(perf_counter() - start, 1), peaks, flush=True)
    require(
        pos == 235138 and loc == 17656093 and len(fd) > 0 and pivot > 0 and residual < 1e-10,
        "Insufficient coverage",
    )
    path = a.root / "cache" / (label(a) + ".npz")
    if not a.probe:
        require(
            (count, frames) == ((1072, 23720) if live_dev else (9604, 235138)), "Incomplete pass"
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise FileExistsError(path)
        if live_dev:
            out = {k: v[ref["dev"]] for k, v in out.items()}
        np.savez(path, **out)
        meta["arrays"] = digest(path)
    meta.update(
        program=digest(Path(__file__)),
        audit=digest(Path(audit.__file__)),
        spec=SPEC,
        source=static_cache.GEOMETRY,
        mode=a.mode,
        probe=a.probe,
        count=count,
        frames=frames,
        pivot=pivot,
        residual=residual,
        fd=fd,
        peaks=peaks,
        seconds=perf_counter() - start,
    )
    print(peaks, pivot, residual, len(fd), max(max(z.values()) for z in fd.values()))
    print(save(a.root / "records" / (label(a) + ".json"), meta))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ARGS:
        p.add_argument(name, type=Path)
    p.add_argument("mode", choices=("original", "diagnostic", "joint"))
    p.add_argument("--release")
    p.add_argument("--probe", action="store_true")
    run(p.parse_args())
