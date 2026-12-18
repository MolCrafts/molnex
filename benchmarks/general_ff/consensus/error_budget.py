"""Diagnostic squared-error identities. No fitted table is exposed by this module."""

from __future__ import annotations

import numpy as np

NAMES = ("esp", "dipole")


def delta(system, base, guess, scores, old_scores):
    result = []
    for i, key in enumerate(NAMES):
        a, y = system[key]
        r = y - a @ base
        u = a @ (guess - base)
        old = float(r @ r)
        size = float(u @ u)
        alignment = float(2 * (r @ u))
        new = float((r - u) @ (r - u))
        np.testing.assert_allclose(
            [old, new, old + size - alignment],
            [old_scores[i] ** 2, scores[i] ** 2, scores[i] ** 2],
            atol=1e-10,
            rtol=1e-10,
        )
        result.append([old, size, alignment, new])
    return result


def explain(values):
    terms = np.array(values)
    if (
        not len(terms)
        or terms.shape != (len(terms), 2, 4)
        or not np.isfinite(terms).all()
        or (terms[:, :, [0, 1, 3]] < 0).any()
    ):
        raise ValueError("Invalid correction identity")
    old, size, aligned, new = terms.transpose(2, 0, 1)
    np.testing.assert_allclose(new - old, size - aligned, atol=1e-10, rtol=1e-10)
    if (np.abs(aligned) > 2 * np.sqrt(size * old) + 1e-10).any():
        raise ValueError("Impossible correction alignment")
    a = terms.mean(0)
    norm = 2 * np.sqrt(a[:, 0] * a[:, 1])
    cosine = np.divide(a[:, 2], norm, out=np.zeros(2), where=norm > 0)
    return dict(
        count=len(terms),
        base_mse=a[:, 0].tolist(),
        step_mse=a[:, 1].tolist(),
        overlap=a[:, 2].tolist(),
        new_mse=a[:, 3].tolist(),
        change=(a[:, 3] - a[:, 0]).tolist(),
        cosine=cosine.tolist(),
        opposed=(aligned < 0).mean(0).tolist(),
        mean_error_before=np.sqrt(old).mean(0).tolist(),
        mean_error_after=np.sqrt(new).mean(0).tolist(),
    )


def ceilings(rows):
    if not rows:
        raise ValueError("Missing bound data")
    data = {}
    for metric in NAMES:
        field = [r["bounds"][metric] for r in rows]
        values = {k: np.array([v[k] for v in field]) for k in field[0]}
        if (
            any(not np.isfinite(x).all() or (x < 0).any() for x in values.values())
            or any(
                (values[a] > values[b] + 1e-8).any()
                for a, b in (("free", "tied"), ("tied", "static"))
            )
            or any(
                (values["static"] > values[k] + 1e-8).any()
                for k in values
                if k not in ("free", "tied", "static", "peak")
            )
        ):
            raise ValueError("Invalid ordering of charge-only lower bounds")
        pooled = {k: float(v.mean()) for k, v in values.items() if k != "peak"}
        scale = pooled["b8m"]
        if scale <= 0:
            raise ValueError("Missing graph error")
        f, t, s = (pooled[k] for k in ("free", "tied", "static"))
        fractions = np.array([f, t - f, s - t, scale - s]) / scale
        data[metric] = dict(
            mse=pooled,
            fraction_b8m_mse=fractions.tolist(),
            peak_e=np.quantile(values["peak"], [0.5, 0.9, 1]).tolist(),
        )
    return data


def aggregate(rows, paired):
    if len({r["group"] for r in rows}) != len(rows) or len({r["uid"] for r in rows}) != len(rows):
        raise ValueError("Duplicate graph or scaffold")
    sets = {}
    if paired:
        if len(rows) != 126 or sum(r["symmetric_distance"] >= 0.1 for r in rows) != 101:
            raise ValueError("Changed transfer panel")
        for phase in ("source", "target"):
            sets[phase] = [(r, phase) for r in rows]
            sets[phase + "/distinct"] = [(r, phase) for r in rows if r["symmetric_distance"] >= 0.1]
    else:
        valid = [r for r in rows if "generated" in r["source"]]
        if len(rows) != 432 or len(valid) != 423:
            raise ValueError("Changed independent panel")
        sets["primary"] = [(r, "source") for r in rows]
        sets["supported"] = [(r, "source") for r in valid]
        sets["supported/near"] = [(r, "source") for r in valid if r["source_distance"] < 0.1]
        sets["supported/apart"] = [(r, "source") for r in valid if r["source_distance"] >= 0.1]
    groups = {}
    for k, items in sets.items():
        common = set.intersection(*(set(r[frame]) for r, frame in items))
        required = {"single", "mean8", "c8"}
        if paired or k != "primary":
            required.add("c8a")
        if k.startswith("supported"):
            required.add("generated")
        if common != required:
            raise ValueError("Missing contrast or target-conditioned charge")
        groups[k] = {m: explain([r[phase][m] for r, phase in items]) for m in sorted(common)}
    if paired:
        return dict(groups=groups, bounds=ceilings(rows))
    return dict(groups=groups)
