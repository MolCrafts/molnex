"""Analytic two-point lower bound for a height-only local coefficient, without fitting."""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np

import reference
from field_response import common as c
from three_axis import labels, strict


def lower_bounds(h, f, rhs, k):
    """For a normal dipole K*h+B*f, eliminate B, then optionally both K and B."""
    h, f, rhs = (np.asarray(a, dtype=float) for a in (h, f, rhs))
    c.require(
        h.ndim == 1
        and h.shape == f.shape == rhs.shape
        and len(h) >= 3
        and (f > 0).all()
        and (h > 0).all()
        and np.isfinite([h, f, rhs]).all(),
        "Bad height panels",
    )

    def lower(n, y):
        cases = []
        for p in combinations(range(len(h)), n):
            idx = list(p)
            g = f[idx]
            w = np.array([g[1], -g[0]]) if n == 2 else np.cross(h[idx], g)
            if np.abs(w).sum() < 1e-12:
                continue
            w = w / np.sum(abs(w))
            c.require(
                abs(w @ g) < 1.0e-12 and (n == 2 or abs(w @ h[idx]) < 1e-12), "Elimination failed"
            )
            cases.append((abs(float(w @ y[idx])), idx))
        c.require(cases, "No independent heights")
        value, indices = max(cases)
        return dict(worst_at_least_D=value, heights=h[indices].tolist())

    r = rhs - k * h
    return dict(
        required_D=(r / f).tolist(), heights=h.tolist(), fixed=lower(2, r), joint=lower(3, rhs)
    )


def run(root, stamp):
    receipt = c.read(root / "records/strict.json", stamp)
    c.require(
        receipt["program"] == c.digest(strict.__file__)
        and receipt["plan"] == strict.PLAN
        and receipt["source"] == strict.SEALED
        and len(receipt["files"]) == 28,
        "Incomplete control",
    )
    earlier = c.read(root / "records/results.json", strict.SEALED)
    d, rows = labels.load(root)
    graphs = c.read(root / "evidence/predictions.json", d["predictions"])["graphs"]
    display = {}
    for name, t in graphs.items():
        positive = sorted(
            [r for r in rows if r["band"] == name and r["h"] >= 0], key=lambda r: r["h"]
        )
        data = []
        for r in positive:
            key = r["uid"]
            raw = c.read(root / "strict" / (key + ".json"), receipt["files"][key])
            prev = next(v for v in earlier["summary"][name]["points"] if v["height"] == r["h"])
            old, new, qm = np.asarray(prev["dipole_D"])[:, 2]
            now = np.asarray(raw["dipole"]) * reference.DEBYE
            c.require(np.isfinite(now).all() and raw["uid"] == key, "Nonfinite dipole")
            data.append([r["h"], old, new, qm, float(now[2]), float(np.linalg.norm(now[:2]))])
        a = np.asarray(data)
        h, old, new, y, control, _ = a[a[:, 0] >= 0.001].T
        x = np.minimum(3 * h, 1.0)
        f = (15 * x - 10 * x**3 + 3 * x**5) / 8
        amplitude = t["coeff"][0][1] * reference.DEBYE
        k = float((old[-1] - amplitude) / h[-1])
        np.testing.assert_allclose(old, k * h + amplitude, atol=1e-11, rtol=0)
        np.testing.assert_allclose(new, k * h + amplitude * f, atol=1e-11, rtol=0)
        mismatch = h[(new * control < 0) & (abs(control) >= 1.0e-3) & (abs(new) >= 1.0e-3)]
        record = dict(
            K_D=k,
            B_D=amplitude,
            positive=a.tolist(),
            max_difference_D=float(np.max(abs(y - control))),
            reversal_heights=mismatch.tolist(),
            bound=lower_bounds(h, f, control, k),
        )
        display[name] = record
        print(name, record["max_difference_D"], mismatch, record["bound"])
    print(
        c.save(
            root / "records/attainable.json",
            dict(
                program=c.digest(__file__),
                parent=stamp,
                baseline=strict.SEALED,
                columns=["height", "R1_D", "C2_D", "DF_D", "strict_D", "in_plane_D"],
                controls=display,
                training=False,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("receipt")
    a = p.parse_args()
    run(a.root, a.receipt)
