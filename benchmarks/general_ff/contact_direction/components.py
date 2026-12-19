"""Directional and magnitude terms of a fragment-force error; no pairwise labels inferred."""

from __future__ import annotations

from collections import Counter

import molpy as mp
import numpy as np

from field_response.common import require
from generalization import organic

SYMBOLS = {1: "H", 6: "C", 7: "N", 8: "O", 9: "F", 15: "P", 16: "S", 17: "Cl"}


def axes(z, w, x, scan):
    a = np.asarray(z)
    b = np.asarray(w)
    ra, rb = [np.asarray([organic.RADII[e] for e in block]) for block in (a, b)]
    points = np.asarray(x, dtype=float)
    d = mp.Box(mp.core.Cell.undefined()).pairwise_delta(points[: len(a)], points[len(a) :])
    vec, norm = mp.op.normalize_vectors(d)
    direction, _ = mp.op.normalize_vectors(np.asarray(scan, dtype=float), min_length=1.0e-10)
    gap = norm / (ra[:, None] + rb[None, :])
    require(norm.min() >= 1.4 and len(a) + len(b) == len(x), "Invalid geometry")
    top = np.argsort(gap.ravel(), kind="stable")[:3]
    selected = vec.reshape(-1, 3)[top]
    p, q = np.unravel_index(top[0], norm.shape)
    u, v = np.unravel_index(np.argmin(norm), norm.shape)
    elem = sorted([int(a[p]), int(b[q])])
    contacts = int((gap < 1.10).sum())
    return dict(
        scan=direction,
        contact=selected[0],
        nearest=vec[u, v],
        directions=selected,
        count=contacts,
        ratio=float(gap[p, q]),
        minimum=float(norm[u, v]),
        kind="-".join(SYMBOLS[e] for e in elem),
        hydrogens=elem.count(1),
        same=bool(u == p and v == q),
        ties=bool(np.ptp(gap.ravel()[top[:2]]) < 1e-10),
    )


def spans(dirs):
    require(dirs.ndim == 3 and dirs.shape[1:] == (3, 3), "Need three contact vectors")
    out = {}
    for n in range(1, 4):
        _, s, vt = np.linalg.svd(dirs[:, :n], full_matrices=False)
        mask = s > 1.0e-6 * s[:, :1]
        projector = (vt.transpose(0, 2, 1) * mask[:, None, :]) @ vt
        require(abs(projector @ projector - projector).max() < 1.0e-9, "Not a projector")
        out["top" + str(n)] = (projector, mask.sum(1))
    return out


def squares(y):
    return np.sum(y * y, axis=-1)


def parts(pred, truth, geometry, projectors):
    require(
        pred.shape == truth.shape == (len(geometry), 3)
        and np.isfinite(pred).all()
        and np.isfinite(truth).all(),
        "Missing forces",
    )
    e = pred - truth
    total = squares(e)
    pa = np.sqrt(squares(pred))
    ta = np.sqrt(squares(truth))
    diff = (pa - ta) ** 2
    angular = 2 * (pa * ta - np.sum(pred * truth, axis=1))
    np.testing.assert_allclose(diff + angular, total, rtol=2.0e-10, atol=1.0e-8)
    valid = (ta >= 1.0) & (pa > 1e-12)
    angle = np.full(len(pa), np.nan)
    angle[valid] = np.degrees(
        np.arccos(
            np.clip(np.sum(pred[valid] * truth[valid], axis=1) / (pa[valid] * ta[valid]), -1, 1)
        )
    )
    vals = dict(
        total=total, size=diff, direction=np.maximum(angular, 0.0), magnitude=ta, angles=angle
    )
    for k in ("scan", "contact", "nearest"):
        r = np.vstack([g[k] for g in geometry])
        along = (e * r).sum(1)
        vals[k] = along * along
        vals[k + "_bias"] = along
        vals[k + "_transverse"] = squares(e - along[:, None] * r)
        np.testing.assert_allclose(
            vals[k] + vals[k + "_transverse"], total, atol=1e-9, rtol=1e-10
        )
    for k, (p, _) in projectors.items():
        vals[k] = squares(np.einsum("ijk,ik->ij", p, e))
    np.testing.assert_allclose(vals["top1"], vals["contact"], atol=1.0e-9, rtol=1e-10)
    require(
        (vals["top1"] <= vals["top2"] + 1e-8).all()
        and (vals["top2"] <= vals["top3"] + 1e-8).all(),
        "Non-monotone span",
    )
    return vals


def groups(g):
    columns = {
        k: np.asarray([r[k] for r in g])
        for k in ("kind", "count", "hydrogens", "category", "face", "same")
    }
    n = columns["count"]
    selections = {
        "contacts_0_1": n <= 1,
        "contacts_2_4": (n >= 2) & (n <= 4),
        "contacts_5_9": (n >= 5) & (n < 10),
        "contacts_10_plus": n >= 10,
    }
    for k in ("kind", "category", "hydrogens", "face", "same"):
        for category in sorted(set(columns[k])):
            selections[k + "_" + str(category)] = columns[k] == category
    return selections


def draw(names):
    lut, inv = np.unique(np.asarray(names).ravel(), return_inverse=True)
    indices = inv.reshape(-1, 2)
    require(len(lut) > 1 and len(indices) == len(names), "Missing monomer ID")
    rng = np.random.default_rng(112)
    m = rng.multinomial(len(lut), np.full(len(lut), 1.0 / len(lut)), size=4096)
    return (m[:, indices[:, 0]] * m[:, indices[:, 1]]).astype(float)


def describe(values, mask, design=None):
    s = {k: v[mask] for k, v in values.items()}
    n = len(s["total"])
    require(n > 0 and s["total"].sum() > 0, "Empty subgroup")
    den = float(s["total"].sum())
    keys = ("size", "direction", "scan", "nearest", "contact", "top2", "top3")
    fraction = {k: float(s[k].sum() / den) for k in keys}
    v = np.sqrt(s["total"])
    valid = s["angles"][np.isfinite(s["angles"])]
    angle = np.percentile(valid, [50, 95, 100]).tolist() if len(valid) else []
    stats = dict(
        samples=len(v),
        true_average=float(np.mean(s["magnitude"])),
        angles=len(valid),
        degrees=angle,
        force=float(v.mean()),
        rms=float(np.sqrt(np.mean(v**2))),
        p95=float(np.percentile(v, 95)),
        peak=float(v.max()),
        tail5=float(np.sort(s["total"])[-max(1, int(np.ceil(n * 0.05))) :].sum() / den),
        component=fraction,
        signed={k: float(s[k + "_bias"].mean()) for k in ("contact", "scan", "nearest")},
        orthogonal=float(np.mean(np.sqrt(s["contact_transverse"]))),
    )
    if design is not None:
        draws = design @ np.column_stack([s["total"], *[s[k] for k in keys]])
        require(
            len(draws) == 4096 and min(draws[:, 0]) > 0,
            "No observations in repeated monomer draw",
        )
        ci = np.percentile(draws[:, 1:] / draws[:, 0:1], [2.5, 97.5], axis=0).T
        stats["interval"] = {k: row.tolist() for k, row in zip(keys, ci, strict=True)}
    return stats


def geometry_stats(geometry, projectors):
    g = geometry
    return dict(
        count=len(g),
        contacts=np.percentile([r["count"] for r in g], [0, 50, 95, 100]).tolist(),
        matching=sum(r["same"] for r in g),
        ties=sum(r["ties"] for r in g),
        type=dict(Counter(r["kind"] for r in g)),
        rank={k: dict(Counter(r.tolist())) for k, (_, r) in projectors.items()},
    )


def cancellation(perm, rest, total, geometry):
    np.testing.assert_allclose(perm + rest, total, atol=1.0e-8, rtol=0)
    d = np.array([r["contact"] for r in geometry])

    def components(x):
        a = np.sum(x * d, 1)[:, None] * d
        return (x, a, x - a)

    out = {}
    for label, x, y, z in zip(
        ("full", "parallel", "normal"),
        components(perm),
        components(rest),
        components(total),
        strict=True,
    ):
        cross = 2 * np.sum(x * y, axis=1)
        entries = {
            k: float(squares(v).mean())
            for k, v in (("permanent", x), ("remainder", y), ("total", z))
        }
        entries.update(cross=float(cross.mean()), opposite=float((cross < 0).mean()))
        check = (
            entries["total"] - entries["permanent"] - entries["remainder"] - entries["cross"]
        )
        require(abs(check) < 1e-7, "Component error sum")
        out[label] = entries
    return out
