"""Errors by physical component on a matched three-pose separation series."""

from __future__ import annotations

import numpy as np

from rank_validation import metrics as paired
from split_readout import linear
from split_readout.kernel import checked

CONTRASTS = (
    ("j88", "j72"),
    ("j88", "j1"),
    ("rp88", "rp60"),
    ("rs88", "rs60"),
    ("rp88", "rp78"),
    ("rs88", "rs78"),
    ("p88", "shift"),
    ("p88", "p65"),
    ("p88", "p78"),
    ("s88", "s65"),
    ("s88", "s78"),
)


def baseline(d):
    y = dict(j1=d["r1"], j72=d["cloud"])
    for n in ("60", "65", "78"):
        j = y["j72" if n == "78" else "j1"]
        y["rp" + n] = d["m" + n] + d["induced"]
        y["rs" + n] = d["s" + n]
        for tag in ("p", "s"):
            y[tag + n] = j + y["r" + tag + n]
    y["shift"] = y["rp60"] + y["j72"]
    return y


def predictions(d, design, w):
    initial = linear.baseline(d)
    parts, totals, delta = linear.predict(design, w, initial)
    y = baseline(d)
    y.update(
        j88=parts[:, :, 0],
        rs88=parts[:, :, 1],
        rp88=parts[:, :, 2],
        s88=totals[:, :, 0],
        p88=totals[:, :, 1],
    )
    checked(
        all(np.isfinite(val).all() and val.shape == d["r1"].shape for val in y.values()),
        "Incomplete prediction",
    )
    return y, delta


def intervals(err):
    return np.stack((abs(err[..., 0]), np.linalg.norm(err[..., 1:], axis=-1)), axis=-1)


def summary(e):
    checked(
        e.ndim == 2 and e.shape[1] == 4 and np.isfinite(e).all() and len(e) > 0, "Unpaired response"
    )
    m = intervals(e)
    return dict(
        mae=m.mean(0).tolist(),
        rmse=np.sqrt(np.mean(m * m, axis=0)).tolist(),
        bias=e.mean(0).tolist(),
        median=np.median(m, axis=0).tolist(),
        p95=np.percentile(m, 95, axis=0).tolist(),
        maximum=m.max(0).tolist(),
    )


def quadratic(dj, dr, total):
    """For force, use the inner product of the two vector errors before averaging."""

    def quadratic_mean(q):
        return np.mean(intervals(q) ** 2, axis=0)

    np.testing.assert_allclose(dj + dr, total, rtol=0, atol=1e-8)
    dots = np.column_stack((dj[:, 0] * dr[:, 0], (dj[:, 1:] * dr[:, 1:]).sum(1)))
    cross = 2 * dots.mean(0)
    delta = abs(quadratic_mean(total) - quadratic_mean(dj) - quadratic_mean(dr) - cross)
    checked(delta.max() < 1e-7, "Broken energy or vector-force decomposition")
    return dict(cross=cross.tolist(), opposing=(dots < 0).mean(0).tolist(), identity=delta.tolist())


def errors(pred, total, j):
    checked(
        j.shape == total.shape and total.shape[1] == 4 and len(total) % 3 == 0,
        "Expected pairs with three poses",
    )
    result = {}
    for name, value in pred.items():
        checked(value.shape == total.shape, "Missing component predictions")
        target = j if name.startswith("j") else total - j if name.startswith("r") else total
        result[name] = value - target
    return result


def describe(pred, total, j, names, category, face):
    error = errors(pred, total, j)
    npairs = len(names)
    checked(
        names.shape == (npairs, 2)
        and len(total) == 3 * npairs
        and len(category) == len(face) == npairs
        and len(set(tuple(sorted(q)) for q in names)) == npairs,
        "Mismatched paired labels",
    )
    all_rows = np.arange(len(total))
    groups = {"all": all_rows}
    for i, key in enumerate(("near", "mid", "far")):
        groups[key] = all_rows[i::3]
    for field, data in (("category", category), ("face", face)):
        for label in np.unique(data):
            groups[field + "_" + str(label)] = np.flatnonzero(np.repeat(data == label, 3))
    result = {}
    for key, idx in groups.items():
        metrics = {name: summary(v[idx]) for name, v in error.items()}
        cancellation = {}
        for profile in ("s", "p"):
            for n in ("60", "65", "78", "88"):
                cloud = {"60": "j1", "65": "j1", "78": "j72", "88": "j88"}[n]
                cancellation[profile + n] = quadratic(
                    error[cloud][idx], error["r" + profile + n][idx], error[profile + n][idx]
                )
        result[key] = dict(frames=len(idx), metrics=metrics, terms=cancellation)
    means = {key: intervals(value).reshape(npairs, 3, 2).mean(1) for key, value in error.items()}
    tests = paired.compare(means, names, sensitivity=True, contrasts=CONTRASTS)
    passed = all(
        tests[contrast][name]["both"]
        for contrast in ("j88-j72", "rp88-rp60")
        for name in ("pairs", "endpoints")
    )
    return dict(
        groups=result,
        contrasts=tests,
        component_check=passed,
        pairs=npairs,
        frames=len(total),
        unique=len(np.unique(names)),
        resamples=paired.SAMPLES,
        seed=paired.SEED,
    )
