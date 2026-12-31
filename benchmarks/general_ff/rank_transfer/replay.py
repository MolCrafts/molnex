"""Evaluate each geometry in its own local axes. No integration or parameter fitting."""

from __future__ import annotations

import hashlib
from time import perf_counter

import numpy as np
import torch
from spherical import cross_distances

from cross_domain import context
from generalization import history
from native_rank import reference, selection
from nonbonded.identity import digest, save
from nonbonded.induction import ELECTRIC, masks
from rank_fit import terms
from rank_public import replay as public
from rank_transfer import panel

RADIAL = ("s30r2", "p30r2", "s60r2", "p60r2")
KEYS = ("dipole", "quad", "induced2", *RADIAL)


def source():
    return {
        k: digest(m.__file__)
        for k, m in dict(
            public=public,
            context=context,
            reference=reference,
            terms=terms,
            history=history,
            panel=panel,
        ).items()
    } | {"replay": digest(__file__)}


def dipole(u, v, xyz):
    x = torch.as_tensor(xyz, dtype=torch.float64)
    n = len(u["z"])
    mu = torch.cat((terms.moments(u, x[:, :n])[0], terms.moments(v, x[:, n:])[0]), 1)
    q = x.new_tensor(u["q"] + v["q"])
    cross = torch.from_numpy(masks(u, v)[0])
    i, j = torch.nonzero(torch.triu(cross, 1), as_tuple=True)
    dist = (x[:, i] - x[:, j]).norm(dim=-1)
    total = reference.permanent(x, q, mu, torch.zeros((*mu.shape, 3), dtype=x.dtype), i, j)
    return (ELECTRIC * (total - (q[i] * q[j] / dist).sum(1))).numpy()


def verify(audit, key, value, expected, atol=1.0e-8):
    if np.shape(value) != np.shape(expected):
        raise ValueError(("Shape", key))
    err = float(np.max(np.abs(np.subtract(value, expected))))
    if not err < atol:
        raise ValueError(("Historical parity", key, err))
    audit[key] = max(audit.get(key, 0.0), err)


def independent(reader, left, right, x, audit, t, dip):
    # Explicitly load just two dipole coefficients per atom for the independent check.
    items = {k: (s["smiles"], None) for k, s in zip("ab", (left, right), strict=True)}
    info, loaded = reader.single
    tables, _ = selection.evaluate(items, loaded, info)
    for k, site in zip("ab", (left, right), strict=True):
        u = tables[k]
        verify(audit, "subset", u["coeff"], np.asarray(site["coeff"])[:, :2], 1.0e-10)
        verify(audit, "subset", u["q"], site["q"], 1.0e-10)
        verify(audit, "subset", u["recipe"], site["recipe"])
        u["coeff"] = np.pad(u["coeff"], ((0, 0), (0, 3))).tolist()
    y = torch.as_tensor(x[:1], dtype=torch.float64)
    mu, tensor = reference.moments(tables, y, True)
    if tensor.abs().max() > 0:
        raise ValueError("Unexpected quadrupole")
    q = y.new_tensor(tables["a"]["q"] + tables["b"]["q"])
    i, j = torch.nonzero(torch.triu(torch.from_numpy(masks(left, right)[0]), 1), as_tuple=True)
    r = (y[:, i] - y[:, j]).norm(dim=-1)
    z = reference.permanent(y, q, mu, tensor, i, j) - (q[i] * q[j] / r).sum(1)
    verify(audit, "dipole", dip[:1], z.numpy() * ELECTRIC)
    scalar, _ = terms.fixed(left, right, x[:1], force=False, zero=False, scalar=True)
    for k in ("delta", "polar"):
        verify(audit, "axis", scalar[k], t[k][:1])
    audit["checked"] += 1


def compute(reader, pair, xyz, pos, d, audit, check):
    (u, lu), (v, lv) = [reader.get(t) for t in pair]
    x = np.asarray(xyz, dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError("Bad coordinate")
    r = cross_distances(x, len(u["z"]))
    verify(audit, "distance", r.min((1, 2)), d["nearest"][pos], 1.0e-10)
    cp = history.electrostatic(u, v, r)
    verify(audit, "cp", cp, d["cp"][pos], 1.0e-7)
    t, q = terms.fixed(u, v, x, force=False)
    audit["residual"] = max(audit["residual"], q["residual"])
    audit["min_eig"] = min(audit["min_eig"], q["minimum_eigenvalue"])
    verify(audit, "induction", t["original"], d["induced"][pos], 1.0e-7)
    dip = dipole(u, v, x)
    if check:
        independent(reader, u, v, x, audit, t, dip)
    out = dict(dipole=cp + dip, quad=cp + t["delta"], induced2=t["polar"])
    for k in RADIAL:
        rep, disp = context.interaction(lu[k], lv[k], r)
        zero = cp + rep + disp
        pol = k[0] == "p"
        if k[1:3] == "30":
            verify(audit, "old", zero + pol * t["original"], d[k[:3]][pos], 1.0e-7)
        out[k] = zero + t["delta"] + pol * t["polar"]
    return out


def run(a):
    started = perf_counter()
    d, _, desc, old, live = panel.inputs(a)
    print("ready", a.name, round(perf_counter() - started, 2), flush=True)
    elements = panel.ELEMENTS[:-1] if a.name == "splinter" else panel.ELEMENTS
    reader = public.Reader(a.weights, elements, False)
    plan = selection.plan(
        a.weights,
        dict(permanent_rank=1, penetration=False, polarization=False, short_range="off"),
        elements,
    )
    reader.single = plan, selection.load(a.weights, plan)
    audit = dict(residual=0.0, min_eig=1.0, checked=0)
    entries = {k: [] for k in ("pos", "group", *KEYS)}
    rows = 0
    for nj, (j, pos, pair, x) in enumerate(panel.chunks(a, d, desc, live)):
        for offset in range(0, len(x), 64):
            take = slice(offset, offset + 64)
            out = compute(reader, pair, x[take], pos[take], d, audit, not offset and not nj % 64)
            for k in KEYS:
                entries[k].append(out[k])
        entries["pos"].append(pos)
        entries["group"].append(np.full(len(pos), j))
        rows += len(pos)
        if nj < 2 or not (nj + 1) % 64:
            print(
                "evaluated",
                nj + 1,
                rows,
                len(reader.cache),
                round(perf_counter() - started, 1),
                audit,
                flush=True,
            )
        if a.pilot and nj + 1 >= a.pilot:
            break
    arrays = {k: np.concatenate(v) for k, v in entries.items()}
    if (
        not all(np.isfinite(v).all() and v.shape == (rows,) for v in arrays.values())
        or len(np.unique(arrays["pos"])) != rows
        or audit["residual"] > 1.0e-10
        or audit["min_eig"] <= 0
        or not audit["checked"]
    ):
        raise ValueError("Invalid shard")
    folder = a.dest / ("pilot" if a.pilot else "shards")
    folder.mkdir(exist_ok=True)
    path = folder / f"{a.name}-{a.shards}-{a.index}.npz"
    np.savez(path, **arrays)
    record = dict(
        name=a.name,
        index=a.index,
        shards=a.shards,
        pilot=a.pilot,
        spec=panel.SPEC,
        past=panel.PAST[a.name],
        readout=old["readout"],
        source=source(),
        sign=reader.sign,
        dipole=plan,
        graphs=sorted(hashlib.sha256(s.encode()).hexdigest() for s in reader.cache),
        parity=reader.maxerr,
        checks=audit,
        arrays=digest(path),
        seconds=perf_counter() - started,
        rows=rows,
    )
    print("completed", a.name, rows, len(reader.cache), round(record["seconds"], 1), audit)
    print(save(path.with_suffix(".json"), record))


if __name__ == "__main__":
    p = panel.parser()
    p.add_argument("index", type=int)
    p.add_argument("--pilot", type=int, default=0)
    a = p.parse_args()
    if not 0 <= a.index < a.shards or a.pilot < 0:
        p.error("Invalid shard or pilot")
    torch.set_num_threads(1)
    run(a)
