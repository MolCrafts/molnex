"""Revisit previous energy panels with a single table per graph for each frozen branch.

ByteFF fields are read only for the comparison columns. The independent cloud-fit
electrostatic score is never inserted into a total energy.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from spherical import COULOMB, cross_distances, valence_delta

from cloud_fit import freeze as cloud
from compare.energies import OFFICIAL, point
from cross_domain import comparison, context, frames, rescore
from generalization import freeze, readouts
from nonbonded import sealed
from nonbonded.baseline import tables
from nonbonded.identity import digest, read, save
from nonbonded.sources import groups
from nonbonded.transfer import SITES
from rigid_force import freeze as forces

SPEC = "76c538f66e98878864c6dd3ba8593d0205fba05e51e04a9d8914a117e97933f9"
PANELS = ("fig", "des", "splinter", "atlas")
PREVIOUS = {"s25": "old_static", "p25": "old_mutual", "s26": "static", "p26": "mutual"}
NEW = ("s27", "p27", *readouts.EXTRA)
ES = ("des", "splinter")


def releases(a):
    if (
        not (freeze.OUT and cloud.OUT and forces.OUT)
        or digest(a.trial / "evidence/retrospective.md") != SPEC
    ):
        raise ValueError("Retrospective analysis requires signed selections")
    return dict(spec=SPEC, energy=freeze.OUT, electrostatic=cloud.OUT, force=forces.OUT)


def inputs(a, name):
    if name == "atlas":
        d, m, _, _ = comparison.atlas(a)
        desc = None
    else:
        d, m, desc = comparison.panels(a, name)
    for k, p in PREVIOUS.items():
        d[k] = d[p]
    if name == "splinter":
        raw, x, extra = rescore.reference(a, name)
        if extra != desc:
            raise ValueError("SPLINTER roster")
        for k in ("pid", "point", "cp", "induced", "pol_total", "total"):
            np.testing.assert_equal(d[k], raw[k])
        d.update(
            target=x["es_reference"],
            pol=x["pol"],
            ff=x["ff"],
            es_valid=np.ones(len(d["pid"]), bool),
        )
    elif name == "des":
        d.update(target=d["sapt"][:, 0], es_valid=d["sapt_valid"].astype(bool))
    return d, m, desc


def chunks(a, name, d, desc):
    if name == "atlas":
        _, catalog, roster, ref = frames.roster(a.root)
        registry = read(a.root / "records/r1.json", frames.TABLES)["tables"]
        for take, r, x in frames.blocks(catalog, roster, ref):
            yield take, [registry[r[k]] for k in ("left", "right")], x, None
        return
    if name == "splinter":
        sites = read(a.production / "contacts/sites.json", SITES)["tables"]
        registry = {f"{family}/{k}": v for family, t in sites.items() for k, v in t.items()}
        items = rescore.legacy_groups(sites, desc, a.coordinates)
    else:
        registry = tables(a.base)
        items = groups(
            a.base, name, choose={"test"} if name == "des" else {"fig"}, labels=True, unsealed=True
        )
    raw = read(a.base / "records/catalog-official.json", sealed.EXTERNAL) if name == "des" else {}
    offset = 0
    for j, (r, x, y) in enumerate(items):
        take = slice(offset, offset + r["n"])
        offset += r["n"]
        if len(x) != r["n"]:
            raise ValueError("Wrong block size")
        if name == "splinter":
            if not (d["pid"][take] == j).all():
                raise ValueError("Wrong SPLINTER pair order")
        else:
            np.testing.assert_array_equal(d["total"][take], y["total"])
            if not (d["record"][take] == r["record"]).all():
                raise ValueError("Wrong panel order")
            if name == "des":
                np.testing.assert_array_equal(d["target"][take], y["sapt"][:, 0])
        keys = r["left"], r["right"]
        keep = d["good"][take]
        if not keep.all():
            if keep.any() or all(k in registry for k in keys):
                raise ValueError("Changed support")
            continue
        official = None
        if name == "des" and all("params" in raw[k]["ff"] for k in keys):
            official = [raw[k]["ff"]["params"]["q"] for k in keys]
        yield take, [registry[k] for k in keys], x, official
    if offset != len(d["pid"]):
        raise ValueError("Wrong corpus length")


def electrostatic(a, b, dist):
    def one(t, left):
        shape = (-1, 1) if left else (1, -1)
        q, c, k = [np.asarray(t[name]).reshape(shape) for name in ("q", "core", "grid")]
        return q, (c, c - q, k)

    qa, aa = one(a, True)
    qb, bb = one(b, False)
    return (COULOMB * (qa * qb + valence_delta(dist, aa, bb)) / dist).sum((1, 2))


def candidate(left, right, distance, d, take, methods, check):
    a, l = left
    b, r = right
    out = {}
    worst = 0.0
    np.testing.assert_allclose(distance.min((1, 2)), d["nearest"][take], atol=1e-10, rtol=0)
    for k in (*PREVIOUS, *methods):
        rep, disp = context.interaction(l[k], r[k], distance)
        if check:
            reverse = context.interaction(r[k], l[k], distance.transpose(0, 2, 1))
            np.testing.assert_allclose(reverse, (rep, disp), rtol=1e-12, atol=1e-8)
        y = d["cp"][take] + rep + disp
        if k.startswith("p"):
            y += d["induced"][take]
        if k in PREVIOUS:
            diff = np.abs(y - d[k][take])
            worst = max(worst, float(diff.max()))
            np.testing.assert_allclose(y, d[k][take], rtol=1.0e-11, atol=1.0e-8)
        else:
            out[k] = y
    if "cloud" in l:
        if check:
            np.testing.assert_allclose(
                electrostatic(a, b, distance), d["cp"][take], rtol=1e-12, atol=1e-9
            )
        out["cloud"] = electrostatic(l["cloud"], r["cloud"], distance)
        out["mono_q"] = point(a["q"], b["q"], distance, COULOMB)
    return out, worst


def run(a, name, cache):
    provenance = releases(a)
    d, _, desc = inputs(a, name)
    live = np.ones(len(d["pid"]), bool) if name == "atlas" else d["good"]
    assigned = np.zeros_like(live, dtype=int)
    keys = list(NEW)
    if name in ES:
        keys.extend(["cloud", "mono_q"])
    out = {k: np.full(len(live), np.nan) for k in keys}
    if name == "des":
        out["ff"] = np.full(len(live), np.nan)
    worst = 0.0
    for j, (take, pair, x, official) in enumerate(chunks(a, name, d, desc)):
        l, r = [cache.get(t) for t in pair]
        distance = cross_distances(x, len(l[0]["z"]))
        terms, err = candidate(l, r, distance, d, take, NEW, not j % 64)
        if official is not None:
            out["ff"][take] = point(*official, distance, OFFICIAL)
        worst = max(worst, err)
        for k in keys:
            out[k][take] = terms[k]
        assigned[take] += 1
        if (j + 1) % 512 == 0:
            print(name, j + 1, len(cache.memo), worst, flush=True)
    if not np.array_equal(assigned, live) or not all(
        np.array_equal(np.isfinite(out[k]), live) for k in keys
    ):
        raise ValueError("Missing scores")
    if name == "des" and not np.array_equal(
        np.isfinite(out["ff"]), np.isfinite(d["ff_total"]) & live
    ):
        raise ValueError("Different official charge coverage")
    folder = a.trial / "retrospective"
    folder.mkdir(exist_ok=True)
    dst = folder / (name + ".npz")
    np.savez(dst, **out)
    record = dict(
        source=digest(Path(__file__)),
        original=comparison.OUTPUTS[name],
        panel=name,
        arrays=digest(dst),
        verify=worst,
        parity=cache.worst,
        frames=int(live.sum()),
        **provenance,
    )
    print(name, record, save(dst.with_suffix(".json"), record), flush=True)


def parser(description):
    p = argparse.ArgumentParser(description=description)
    for name in (
        "trial",
        "force",
        "physical",
        "root",
        "base",
        "production",
        "earlier",
        "coordinates",
    ):
        p.add_argument(name, type=Path)
    p.add_argument("panels", nargs="+", choices=PANELS)
    return p


if __name__ == "__main__":
    args = parser(__doc__).parse_args()
    torch.set_num_threads(1)
    releases(args)
    registry = readouts.tablebook(
        args.production, args.base, args.root, args.trial, args.force, args.physical
    )
    for case in args.panels:
        run(args, case, registry)
