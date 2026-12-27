"""Secondary sealed estimates on the same paired test. Keep the primary report untouched."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from deformation_check import score, supplement
from field_response.common import require
from nonbonded.identity import digest, read, save
from reference import DEBYE

# Replays use the MolPy scorer. The original reports and their producer
# digests are independently pinned by deformation_check.sensitivity.
SCORE = "bddc4ed5e25604c998443a74dd875f09b81ea534e065efa2a78ae4312f6741fd"
FLOW = "8785c2bea6a4a7790cb5710e509c01bf13494fdc6378d1656637d24b3d8e6ead"
COMPACT = "cbb3633fcdf314ca66341c29df348778a41fa081df21328059ede9329ccd112e"
PAIRS = (
    ("all", "r1"),
    ("shared_all", "all"),
    ("physical_all", "all"),
    ("physical_all", "shared_all"),
    ("shared_all", "prior"),
    ("physical_all", "prior"),
    ("prior", "r1"),
    ("shared_local", "local"),
    ("physical_local", "local"),
    ("flow_edge", "prior"),
    ("flow_edge_atom", "prior"),
    ("flow_edge", "direct"),
    ("flow_edge_atom", "direct"),
    ("flow_edge", "flow_zero"),
    ("flow_edge_atom", "flow_edge"),
)


def load(root, token, rows, methods):
    p = root / "records/predictions.npz"
    desc = read(p.with_suffix(".json"), token)
    names = desc["methods"]
    require(
        desc["arrays"] == digest(p)
        and desc["code"] == digest(supplement.__file__)
        and desc["parent"] == supplement.PARENT == score.labels.PREDICTIONS
        and desc["frames"] == len(rows)
        and names[0] == "prior"
        and len(set(names)) == len(names)
        and not set(names[1:]).intersection(methods),
        "Wrong supplement",
    )
    with np.load(p, allow_pickle=False) as f:
        values = dict(f)
    j = methods.index("prior")
    actual = values["moments_D"]
    expected = np.array([r["dipoles"][j] for r in rows]) * DEBYE
    require(
        actual.shape == (len(rows), len(names), 3) and np.isfinite(actual).all(),
        "Wrong dipoles",
    )
    np.testing.assert_allclose(actual[:, 0], expected, atol=1e-10, rtol=0)
    for k in supplement.SURFACES:
        expected = [r["potentials"][k][j] for r in rows]
        sizes = np.cumsum([0, *map(len, expected)])
        np.testing.assert_array_equal(values["index" + k], sizes)
        require(
            values[k].shape == (sizes[-1], len(names)) and np.isfinite(values[k]).all(),
            "Wrong grids",
        )
        np.testing.assert_allclose(
            values[k][:, 0], np.concatenate(expected), atol=1e-10, rtol=0
        )
    return names[1:], values


def prepare(a):
    info, rows = score.labels.load(a.root)
    names = list(info["methods"])
    extra = []
    for path, token in ((a.flow, FLOW), (a.compact, COMPACT)):
        more, data = load(path, token, rows, names)
        names.extend(more)
        extra.append(data)
    require(
        digest(score.__file__) == SCORE and len(rows) == 306 and len(names) == 25,
        "Panel versions",
    )
    return info, rows, names, extra


def frame(root, r, index, extra):
    """Append all predicted values to the sealed original controls in their common order."""
    p = root / "qm" / (r["uid"] + "_base.npz")
    pred = np.array(r["dipoles"]) * DEBYE
    moments = np.vstack([pred, *[m["moments_D"][index, 1:] for m in extra]])
    with np.load(p, allow_pickle=False) as d:
        y = d["dipole"] * DEBYE
        esp = {}
        for k in supplement.SURFACES:
            blocks = [np.asarray(r["potentials"][k])]
            for v in extra:
                first, last = v["index" + k][index : index + 2]
                blocks.append(v[k][first:last, 1:].T)
            esp[k] = np.sqrt(np.mean((np.vstack(blocks) - d[k]) ** 2, axis=-1))
    return y, moments, esp


def contrast(x, net, names, pairs=PAIRS):
    n = len(net)
    require(x.shape == (n, len(names), len(score.METRICS)), "Score dimensions")
    d = np.stack([x[:, names.index(a)] - x[:, names.index(b)] for a, b in pairs], axis=1)
    samples = (score.draws(net) @ d.reshape(n, -1)).reshape(
        score.REPS, len(pairs), len(score.METRICS)
    )
    lo, hi = np.quantile(samples, [0.025, 0.975], axis=0)
    values = {}
    for i, (a, b) in enumerate(pairs):
        cols = {}
        for j, key in enumerate(score.METRICS):
            v = d[:, i, j]
            cols[key] = dict(
                delta=float(v.mean()),
                ci95=[float(lo[i, j]), float(hi[i, j])],
                improved=int((v < 0).sum()),
                max_rise=float(v.max()),
            )
            if key in score.DISTANCES:
                cols[key].update(worse_05=int((v > 0.5).sum()), better_05=int((v < -0.5).sum()))
        values[a + "_vs_" + b] = cols
    return values


def run(a):
    info, rows, methods, extra = prepare(a)
    print(len(rows), len(methods), flush=True)
    if a.forecasts_only:
        return
    require(a.primary, "Complete primary scoring first")
    path = a.root / "records"
    primary = read(path / "scores.json", a.primary)
    require(
        primary["program"] == SCORE
        and primary["lock"] == supplement.PARENT
        and primary["arrays"] == digest(path / "scores.npz")
        and primary["methods"] == info["methods"]
        and primary["columns"] == list(score.METRICS),
        "Primary score changed",
    )
    receipt = read(path / "qm.json", primary["labels"])
    panel = score.forecast.panel(a.root)
    net = np.array([t["net"] for t in panel])
    require(
        receipt["program"] == digest(score.labels.__file__)
        and receipt["lock"] == supplement.PARENT
        and len(receipt["checks"]) == len(rows) == len(panel) * 2
        and len(set(net)) == 3,
        "Incomplete checks",
    )
    values = []
    for i, t in enumerate(panel):
        side = []
        for j in range(2 * i, 2 * i + 2):
            r = rows[j]
            q = a.root / "qm" / (r["uid"] + "_base.npz")
            require(
                r["parent"] == t["uid"] and digest(q) == receipt["checks"][j]["file"],
                "Label mismatch",
            )
            side.append(frame(a.root, r, j, extra))
        y, p, esp = zip(*side, strict=True)
        values.append(
            score.errors(
                np.array((t["x"], t["alternate"])),
                np.array(t["z"]),
                np.array(y),
                np.array(p),
                esp,
            )
        )
    data = np.stack(values)
    with np.load(path / "scores.npz", allow_pickle=False) as d:
        np.testing.assert_array_equal(d["net"], net)
        np.testing.assert_allclose(
            data[:, : len(info["methods"])], d["values"], rtol=1e-11, atol=1e-11
        )
    report = score.report(data, net, methods)
    paired = {"all": contrast(data, net, methods)}
    for k in (-1, 0, 1):
        paired[str(k)] = contrast(data[net == k], net[net == k], methods)
    out = path / "additional.npz"
    np.savez(out, values=data, net=net)
    for key in ("shared_all", "physical_all", "flow_edge", "flow_edge_atom"):
        print(
            key, [round(report["overall"]["methods"][key][s]["mean"], 4) for s in score.METRICS]
        )
    print(
        save(
            out.with_suffix(".json"),
            dict(
                program=digest(__file__),
                primary=a.primary,
                flow=FLOW,
                compact=COMPACT,
                arrays=digest(out),
                methods=methods,
                columns=score.METRICS,
                paired=paired,
                reps=score.REPS,
                seed=score.SEED,
                **report,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "flow", "compact"):
        p.add_argument(k, type=Path)
    p.add_argument("--primary")
    p.add_argument("--forecasts-only", action="store_true")
    run(p.parse_args())
