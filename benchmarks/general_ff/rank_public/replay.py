"""Static public-panel replay on the pre-existing common domains, without dynamics."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from spherical import cross_distances

from axes import recipes
from cluster_transfer import data
from cross_domain import comparison, context
from generalization import channels, history
from native_rank import selection
from native_release import weights
from native_tables import inference
from nonbonded.baseline import static, tables
from nonbonded.identity import digest, hashtext, pair, read, save
from nonbonded.induction import alpha
from nonbonded.sources import groups, inventory
from rank_fit import terms

SPEC = "a628fef4120cc7f354c307dd1955df6f5e6527b10d79fea0d52b2b23c11405bd"
PREVIOUS = {
    "fig": "95e42948ff1c288d3e5555d976a9e2b4af0177ed130404389b10b471770d8211",
    "des": "7ac8262bc1d0b48b5ae49c13e9798ab350e3076c188ad3c8fd98422adea447ae",
}
SIZES = {"fig": (3771, 75512), "des": (211, 18927)}
OLD = ("s27", "p27", "s30", "p30")


def inputs(a, name):
    if digest(a.dest / "evidence/spec.md") != SPEC:
        raise ValueError("Changed protocol")
    original, masks, _ = history.inputs(a, name)
    p = a.previous / "retrospective" / (name + ".npz")
    meta = read(p.with_suffix(".json"), PREVIOUS[name])
    if (
        meta["energy"] != selection.READOUTS["27A"]
        or meta["force"] != selection.READOUTS["30A"]
        or meta["original"] != comparison.OUTPUTS[name]
        or digest(p) != meta["arrays"]
    ):
        raise ValueError("Wrong historical reference")
    with np.load(p, allow_pickle=False) as f:
        original.update({k: f[k] for k in OLD})
    common = masks["common"]
    counts = (len(np.unique(original["pid"][common])), int(common.sum()))
    if counts != SIZES[name] or not np.all(common <= masks["primary"]):
        raise ValueError(("Changed common domain", name, counts))
    if not all(
        np.isfinite(original[k][common]).all() for k in (*OLD, "total", "ff_total", "pol_total")
    ):
        raise ValueError("Nonfinite baseline")
    return original, masks


def roster(a, name, d, masks):
    registry = tables(a.base)
    _, catalog = inventory(a.base)
    rows = []
    valid = masks["common"]
    seen = np.zeros_like(valid, dtype=int)
    pos = 0
    parts = {"fig"} if name == "fig" else {"test"}
    for g, x, y in groups(a.base, name, choose=parts, labels=True, unsealed=True):
        sl = slice(pos, pos + len(x))
        pos += len(x)
        np.testing.assert_array_equal(y["total"], d["total"][sl])
        if not (d["record"][sl] == g["record"]).all() or len(x) != g["n"]:
            raise ValueError("Incorrect geometry order")
        if not valid[sl].any():
            continue
        if not valid[sl].all() or len(np.unique(d["pid"][sl])) != 1:
            raise ValueError("Partial support or fragmented pair ID")
        seen[sl] += 1
        # Mapped graph IDs may differ by atom order. Match the original split,
        # which identifies an unordered pair by canonical unmapped monomers.
        endpoints = sorted(catalog[g[k]]["key"] for k in ("left", "right"))
        if hashtext(pair(*endpoints)) != g["pair"]:
            raise ValueError("Monomer keys do not identify the registered pair")
        rows.append(
            (sl, dict(g, endpoints=endpoints), x, registry[g["left"]], registry[g["right"]])
        )
    if pos != len(valid) or not np.array_equal(seen, valid):
        raise ValueError("Incomplete common support")
    return rows


class Reader:
    """Reuse one R1 forward pass per graph for every static short-range table."""

    def __init__(self, root, elements, control):
        self.labels = ["s30r2", "p30r2"] if control else ["s30r2", "p30r2", "s60r2", "p60r2"]
        self.sign = {}
        self.tables = {}
        self.cache = {}
        self.maxerr = 0.0
        for k in self.labels:
            cfg = data.setting(k)
            info = selection.plan(root, cfg, elements)
            self.sign[k] = info
            if not self.tables:
                self.net, w, t = selection.load(root, info)
            else:
                if {n: h for n, h in info["files"].items() if n.startswith("b8m/")} != {
                    n: h
                    for n, h in self.sign[self.labels[0]]["files"].items()
                    if n.startswith("b8m/")
                }:
                    raise ValueError("Different R1 graph selection")
                list(inference.checked_files(root, info))
                w, t = weights.readout(root, dict(info, version=cfg["short_range"]))
            self.tables[k] = w, t

    @torch.inference_mode()
    def get(self, site):
        s = site["smiles"]
        if s not in self.cache:
            info, g, ties, r, h = inference.evaluate_graph(s, self.net)
            physical = inference.describe(s, info, ties, r, h)[0]
            axis = recipes(*(g[k].numpy() for k in ("z", "pairs", "equivalent", "node")))
            coeff = r["physical"]["coefficients"].numpy()
            if coeff.shape != (len(site["z"]), 5) or not np.isfinite(coeff).all():
                raise ValueError("Incomplete multipoles")
            physical.update(
                recipe=axis.tolist(),
                coeff=coeff.tolist(),
                alpha=alpha(physical, "element").tolist(),
            )
            radial = {
                k: channels.parameters(physical, h, t, w) for k, (w, t) in self.tables.items()
            }
            self.cache[s] = physical, radial
        physical, radial = self.cache[s]
        if site["z"] != physical["z"] or site["net"] != physical["net"]:
            raise ValueError("Changed graph or atom order")
        for key in ("q", "core", "grid", "effective"):
            err = float(np.max(np.abs(np.subtract(site[key], physical[key]))))
            if not err < 1e-10:
                raise ValueError(("Changed R1 table", key, err))
            self.maxerr = max(self.maxerr, err)
        return physical, radial


def replay(a, name):
    d, masks = inputs(a, name)
    rows = roster(a, name, d, masks)
    elements = sorted({z for *_, u, v in rows for site in (u, v) for z in site["z"]})
    reader = Reader(a.weights, elements, a.control)
    live = masks["common"]
    y = {k: np.full(len(live), np.nan) for k in reader.labels}
    pairs = {}
    audit = dict(min_eig=1.0, residual=0.0, cp=0.0, induction=0.0, old=0.0, axis=0.0, checked=0)

    def verify(k, actual, original):
        err = float(np.max(np.abs(actual - original)))
        if not err < 1.0e-8:
            raise ValueError(("Failed parity", k, j, err))
        audit[k] = max(audit[k], err)

    for j, (sl, g, x, sa, sb) in enumerate(rows):
        i = int(d["pid"][sl.start])
        key = g["endpoints"]
        if pairs.setdefault(i, key) != key:
            raise ValueError("Different pair endpoints for the same ID")
        u, lu = reader.get(sa)
        v, lv = reader.get(sb)
        radius = cross_distances(x, len(u["z"]))
        np.testing.assert_allclose(radius.min((1, 2)), d["nearest"][sl], atol=1e-10, rtol=0.0)
        cp = static(sa, sb, radius)[0]
        verify("cp", cp, d["cp"][sl])
        t, q = terms.fixed(u, v, x, force=False)
        audit["residual"] = max(audit["residual"], q["residual"])
        audit["min_eig"] = min(audit["min_eig"], q["minimum_eigenvalue"])
        verify("induction", t["original"], d["induced"][sl])
        if not j % 128:
            scalar, _ = terms.fixed(u, v, x, force=False, zero=False, scalar=True)
            for k in ("delta", "polar"):
                verify("axis", scalar[k], t[k])
            audit["checked"] += len(x)
        for k in reader.labels:
            rep, disp = context.interaction(lu[k], lv[k], radius)
            zero = cp + rep + disp
            pol = k.startswith("p")
            if k[1:3] == "30":
                verify("old", zero + pol * t["original"], d[k[:3]][sl])
            y[k][sl] = zero + t["delta"] + pol * t["polar"]
        if not j % 256:
            print(name, j, len(rows), len(reader.cache), audit, flush=True)
    if (
        not all(np.array_equal(np.isfinite(s), live) for s in y.values())
        or not audit["min_eig"] > 0
        or not audit["residual"] < 1.0e-10
        or len(pairs) != SIZES[name][0]
    ):
        raise ValueError("Unverified response or support")
    meta = dict(
        spec=SPEC,
        name=name,
        control=a.control,
        previous=PREVIOUS[name],
        graphs=len(reader.cache),
        r1=reader.maxerr,
        audit=audit,
        plans=reader.sign,
        sources={
            p.stem: digest(p)
            for p in (
                Path(__file__),
                Path(terms.__file__),
                Path(channels.__file__),
                Path(selection.__file__),
                Path(weights.__file__),
            )
        },
        records=len(rows),
        pairs=len(pairs),
        frames=int(live.sum()),
    )
    folder = a.dest / "records" / ("control" if a.control else "final")
    folder.mkdir(exist_ok=True)
    target = folder / (name + ".json")
    if target.exists():
        raise FileExistsError(target)
    if not a.control:
        f = target.with_suffix(".npz")
        np.savez_compressed(
            f,
            **{k: v[live] for k, v in y.items()},
            pid=d["pid"][live],
            identities=np.asarray([pairs[i] for i in sorted(pairs)]),
        )
        meta["arrays"] = digest(f)
    print(save(target, meta))


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("dest", "base", "root", "previous", "weights"):
        p.add_argument(name, type=Path)
    p.add_argument("name", choices=PREVIOUS)
    p.add_argument("--control", action="store_true")
    return p


if __name__ == "__main__":
    args = cli().parse_args()
    replay(args, args.name)
