"""Learn two observable quantities, keeping the static/polarizable difference fixed."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from field_response import common as c
from geometry_audit import sensitivity as s
from medium_contacts import panel
from paired_overlap import data, kernel, pilot
from split_readout import kernel as k
from split_readout import metrics, predict, revisit
from split_readout.kernel import checked

COUNTS = dict(dev=320, confirm=384)
BASE = ("j72", "rp78", "rs78", "s78", "p78")


def solve(x, y):
    n = len(x)
    checked(
        x.shape == (n, 4, k.FEATURES)
        and y.shape == (n, 4, 2)
        and n > 0
        and np.isfinite(x).all()
        and np.isfinite(y).all(),
        "Wrong design",
    )
    scale = np.array([1.0, k.SCALE, k.SCALE, k.SCALE])[None, :, None]
    a = (x * scale).reshape(4 * n, -1)
    b = (y * scale).reshape(4 * n, -1)
    mat = a.T @ a / n
    rhs = a.T @ b / n
    w = np.empty_like(rhs)
    info = {}
    for i, reg in enumerate(data.REGULARIZATION):
        m = mat.copy()
        m.flat[:: len(m) + 1] += reg
        w[:, i] = cho_solve(cho_factor(m, lower=True), rhs[:, i])
        residual = float(abs(m @ w[:, i] - rhs[:, i]).max())
        checked(residual < 1.0e-9, "Unconverged regression")
        norm = float(w[:, i] @ w[:, i])
        before = float(np.sum(b[:, i] ** 2) / n)
        after = float(np.sum((a @ w[:, i] - b[:, i]) ** 2) / n)
        checked(after + reg * norm <= before + 1.0e-10, "Training lost to a null model")
        info[("j", "t")[i]] = dict(
            reg=reg, square_norm=norm, residual=residual, initial=before, fitted=after
        )
    return w, info


def corrections(base, x, w):
    checked(
        x.ndim == 3 and x.shape[1:] == (4, k.FEATURES) and x.shape[:2] == base["j72"].shape,
        "Missing rows",
    )
    j, t = (x @ w).transpose(2, 0, 1)
    # Compute physical channels from independently packed coefficients.
    add = (x @ kernel.expand(w)).transpose(2, 0, 1)
    output = dict(j=base["j72"] + add[0])
    worst = {}
    for v, i in (("s", 1), ("p", 2)):
        r = base["r" + v + "78"]
        v0 = base[v + "78"]
        output["r" + v] = r + add[i]
        output[v] = output["j"] + output["r" + v]
        output[v + "_move"] = output["j"] + r
        output["r" + v + "_fixed"] = r - add[0]
        output[v + "_fixed"] = output["j"] + output["r" + v + "_fixed"]
        for name, expected in ((v, v0 + t), (v + "_move", v0 + j), (v + "_fixed", v0)):
            worst[name] = float(abs(output[name] - expected).max())
    worst["mode"] = float(abs((output["p"] - output["s"]) - (base["p78"] - base["s78"])).max())
    checked(
        max(worst.values()) < 1.0e-9 and np.isfinite(list(worst.values())).all(),
        "Inconsistent components",
    )
    return output, worst


def prepare(a, phase, proj, d, site):
    base, ids, meta = predict.sealed(a.history, s.LOCK, phase)
    checked(meta["weights"] == s.WEIGHTS, "Wrong historical model")
    if phase == "dev":
        idx = np.flatnonzero(d["dev"])
    else:
        d = revisit.load(a.history, predict.REVISIT)
        doc = panel.inputs(a.contacts)
        rows = panel.selected(doc, phase, COUNTS[phase])
        _, site, offsets, _ = revisit.sitebook(
            rows, doc, a.large, a.static, a.joint, a.weights, proj
        )
        np.testing.assert_array_equal(
            np.repeat([[*offsets[r["left"]], *offsets[r["right"]]] for _, r in rows], 3, axis=0),
            d["slices"],
        )
        idx = np.arange(3 * COUNTS[phase])
    for key in ids:
        np.testing.assert_array_equal(ids[key], d[key][idx[::3] // 3])
    for key, v in metrics.baseline(d).items():
        np.testing.assert_allclose(v[idx], base[key], atol=1.0e-10, rtol=0)
    return d, site, idx, base, ids


def archive(root, label, values):
    f = root / "records" / (label + ".npz")
    with f.open("xb") as stream:
        np.savez(stream, **values)
    return c.digest(f)


def run(a):
    test = c.read(a.root / "records/pilot.json", a.pin)
    checked(test["signature"] == pilot.signature(a.root), "Pilot required")
    d, z, idx, y, proj, mask = data.inputs(a.history, a.audit)
    checked(test["mask"] == mask, "Changed quarantine")
    reports = {}
    weights = {}
    for name, fn in data.DESIGNS.items():
        start = perf_counter()
        x = data.dense(d, z, idx, fn)
        w, stats = solve(x, y)
        reports[name] = dict(fit=stats, seconds=perf_counter() - start)
        if name == "contact":
            reports[name]["parity"] = pilot.compare(d, z, idx[::119], w, x[::119], proj)
        weights[name] = w
        print("fit", name, reports[name])
        del x
    files = {"weights": archive(a.root, "weights", dict(**weights, **proj))}
    tests = {}
    for phase in COUNTS:
        exam, site, i, base, ids = prepare(a, phase, proj, d, z)
        store = {}
        checks = {}
        for name, fn in data.DESIGNS.items():
            x = data.dense(exam, site, i, fn)
            outputs, identity = corrections(base, x, weights[name])
            store.update({name + "_" + k: v for k, v in outputs.items()})
            checks[name] = dict(identity=identity)
            if name == "contact":
                checks[name]["parity"] = pilot.compare(
                    exam, site, i[::41], weights[name], x[::41], proj
                )
            del x
        tests[phase] = checks
        files[phase] = archive(a.root, phase, dict(**ids, **store))
        print(phase, checks)
    return c.save(
        a.root / "records/lock.json",
        dict(
            signature=test["signature"],
            pilot=a.pin,
            selection=mask,
            history=s.LOCK,
            code=c.digest(__file__),
            data=files,
            targets_used=["fit"],
            fit=reports,
            tests=tests,
        ),
    )


def sealed(root, pin, label):
    lock = c.read(root / "records/lock.json", pin)
    f = root / "records" / (label + ".npz")
    checked(
        lock["signature"] == pilot.signature(root)
        and lock["code"] == c.digest(__file__)
        and lock["history"] == s.LOCK
        and lock["targets_used"] == ["fit"]
        and c.digest(f) == lock["data"][label],
        "Changed model or predictions",
    )
    with np.load(f, allow_pickle=False) as raw:
        return dict(raw)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "history", "audit", "contacts", "large", "static", "joint", "weights"):
        p.add_argument(key, type=Path)
    p.add_argument("pin")
    print(run(p.parse_args()))
