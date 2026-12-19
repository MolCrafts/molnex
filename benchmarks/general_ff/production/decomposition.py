"""Reconcile diagnostics with independent frame scores. Only NumPy is needed."""

from __future__ import annotations

import numpy as np

LABELS = ("esp", "dipole")
HEADS = ("r1", "b8m", "b7s", "r1_full", "b8m_full", "b5all_full")
MATRIX = ("free", "tied", "static", "r1", "b8m", "b7s", "peak")


def reconcile(block, original, second):
    """Verify squared errors against the independently computed, unsquared errors."""
    for label, k in zip(LABELS, (0, 1), strict=True):
        base = np.array([original["scores"][arm][k] for arm in HEADS])
        terms = np.array([block["signed"][arm][k] for arm in HEADS], dtype=float)
        if (
            terms.shape != (len(HEADS), 4)
            or not np.isfinite(terms).all()
            or np.min(terms[:, :2]) < 0
        ):
            raise ValueError("Invalid signed decomposition")
        np.testing.assert_allclose(terms[:, :3].sum(1), terms[:, 3], rtol=1e-11, atol=1e-10)
        np.testing.assert_allclose(terms[:, 1], terms[0, 1], rtol=0, atol=1e-12)
        np.testing.assert_allclose(terms[:, 3], base**2, rtol=1e-10, atol=1e-10)
        for scope, frames in (("source", [original]), ("shared", [original, second])):
            if scope == "shared" and second is None:
                if scope in block:
                    raise ValueError("Unexpected paired entry")
                continue
            row = block[scope][label]
            data = np.array([row[x] for x in MATRIX], dtype=float)
            if (
                not np.isfinite(data).all()
                or data.min() < 0
                or (np.diff(data[:3]) < -1e-8).any()
                or data[2] > min(data[3:6]) + 1e-8
                or len(frames) == 1
                and abs(data[1] - data[2]) > 1e-9
            ):
                raise ValueError("Invalid point-charge lower bound")
            target = np.mean(
                [[r["scores"][x][k] ** 2 for x in MATRIX[3:6]] for r in frames], axis=0
            )
            np.testing.assert_allclose(data[3:6], target, atol=1e-10, rtol=1e-10)


def lower_limits(records, scope):
    result = {}
    for name in LABELS:
        vals = np.array([[r[scope][name][k] for k in MATRIX] for r in records])
        averages = vals.mean(0)
        free, tied, static, actual = averages[:4]
        if actual <= 0 or not np.isfinite(averages).all():
            raise ValueError("Undefined fraction")
        pieces = [free, tied - free, static - tied, actual - static]
        shares = np.array(pieces) / actual
        np.testing.assert_allclose(shares.sum(), 1.0, rtol=0, atol=1e-12)
        result[name] = dict(
            mean_squared=dict(zip(MATRIX[:-1], averages[:-1].tolist(), strict=True)),
            mean_root=dict(zip(MATRIX[:-1], np.sqrt(vals[:, :-1]).mean(0).tolist(), strict=True)),
            fraction=dict(
                zip(
                    ("monopole", "equivalence", "reuse", "unexplained"),
                    shares.tolist(),
                    strict=True,
                )
            ),
            peak_abs_e_p50_p90_max=np.quantile(vals[:, -1], [0.5, 0.9, 1.0]).tolist(),
        )
    return dict(molecules=len(records), **result)


def describe(records):
    values = {}
    for arm in HEADS:
        v = np.asarray([r["signed"][arm] for r in records])
        values[arm] = {
            tag: dict(
                prediction_vs_source_sq=float(v[:, j, 0].mean()),
                source_vs_qm_sq=float(v[:, j, 1].mean()),
                cross=float(v[:, j, 2].mean()),
                prediction_vs_qm_sq=float(v[:, j, 3].mean()),
                mean_prediction_vs_qm=float(np.sqrt(v[:, j, 3]).mean()),
                mean_source_vs_qm=float(np.sqrt(v[:, j, 1]).mean()),
            )
            for j, tag in enumerate(LABELS)
        }
    return dict(molecules=len(records), methods=values)


def analyze(records, frames):
    first = {r["uid"]: r for r in frames if r["subset"] == "independent"}
    second = {r["uid"]: r for r in frames if r["subset"] == "second"}
    if (
        (len(records), len(first), len(second)) != (1152, 1152, 288)
        or {r["uid"] for r in records} != first.keys()
        or not second.keys() <= first.keys()
    ):
        raise ValueError("Incomplete diagnostics")
    for r in records:
        key = r["uid"]
        reconcile(r, first[key], second.get(key))
    matched = [r for r in records if r["uid"] in second]
    groups = {"independent": records}
    for q in (-1, 0, 1):
        groups["q=" + str(q)] = [r for r in records if first[r["uid"]]["net"] == q]
    return dict(
        signed={k: describe(rows) for k, rows in groups.items()},
        bounds=dict(
            independent=lower_limits(records, "source"),
            matched_source=lower_limits(matched, "source"),
            shared=lower_limits(matched, "shared"),
        ),
    )
