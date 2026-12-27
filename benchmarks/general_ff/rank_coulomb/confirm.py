"""Score the preselected static heads and references once their predictions are sealed."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from fixed_fit.contract import digest, read, require, save
from medium_coulomb import ledger
from medium_fit.confirm import subsets
from rank_coulomb import predictions, preflight, selection
from rank_validation import metrics

MODELS = predictions.MODELS
PRIMARY = ("r2_joint", "r2")
TESTS = tuple(
    dict.fromkeys(
        (
            PRIMARY,
            *(
                (f"r{k}_joint", other)
                for k in range(3)
                for other in (f"r{k}", f"r{k}_old", "cloud", "ff", "pol")
            ),
            *((f"r{k}_old", f"r{k}") for k in range(3)),
            *((f"r{k}", other) for k in range(3) for other in ("cloud", "ff", "pol")),
            ("r2_joint", "r0_joint"),
            ("r2_joint", "r1_joint"),
            ("r1_joint", "r0_joint"),
            ("r2", "r0"),
            ("r1", "r0"),
            ("cloud", "ff"),
            ("cloud", "pol"),
            ("ff", "pol"),
        )
    )
)


def ready(root, large, contacts, weights, isolated, stamp):
    path = isolated / "evidence/predictions.npz"
    require(len(stamp) == 64, "Prediction signature missing")
    lock = read(path.with_suffix(".json"), stamp)
    require(
        lock["protocol"] == ledger.SPEC
        and lock["source"] == ledger.ISOLATED
        and lock["plan"] == ledger.PLAN
        and lock["program"] == digest(Path(predictions.__file__))
        and lock["reference"] == digest(Path(ledger.__file__))
        and lock["fit"] == selection.SPEC
        and lock["controls"] == predictions.CONTROLS
        and tuple(lock["models"]) == MODELS
        and tuple(lock["engine"]) == predictions.NATIVE
        and lock["rows"] == 1152
        and lock["pairs"] == 384
        and lock["split"] == "confirm"
        and lock["arrays"] == digest(path)
        and lock["history"] == digest(root / "results/history.json"),
        "Different prediction record",
    )
    signed = predictions.verified(root, weights, lock["manifest"])
    doc, rows, ids, base, _ = predictions.original(root, large, contacts)
    require(
        lock["graphs"] == ids
        and lock["orientations"] == base["orientations"]
        and lock["records"] == base["pairs"]
        and lock["indices"] == [j for j, _ in rows]
        and lock["development"] == signed["origin"]["development"]
        and all(lock[k] == signed[k] for k in ("replay", "selection", "choice", "freeze")),
        "Data, model or protocol mismatch",
    )
    meta, arrays = predictions.reference(root, lock["manifest"], lock["offline"])
    native, diff = predictions.native(
        root, lock["manifest"], lock["offline"], lock["native"], base, arrays["energy"]
    )
    require(diff == lock["difference"] and meta["loader"] == lock["origin"], "Wrong deployment")
    with np.load(path, allow_pickle=False) as source:
        data = dict(source)
    for k, v in arrays.items():
        np.testing.assert_array_equal(v, data[k])
    np.testing.assert_array_equal(native, data["native"])
    np.testing.assert_array_equal(data["keys"], base["keys"])
    np.testing.assert_array_equal(data["names"], [[r["left"], r["right"]] for _, r in rows])
    np.testing.assert_array_equal(
        data["nearest"], [[p["nearest"] for p in r["poses"]] for _, r in rows]
    )
    return lock, data, doc, [v for _, v in rows]


def contrast(mae, names, full):
    d = np.column_stack([mae[a] - mae[b] for a, b in TESTS])
    band = metrics.resample(d, names, sensitivity=full)
    out = {}
    for j, (a, b) in enumerate(TESTS):
        col = d[:, j]
        info = dict(left=a, right=b, mean=float(col.mean()), better=float(np.mean(col < 0.0)))
        for key, intervals in band.items():
            lo, hi = intervals[:, j]
            info[key] = dict(lower=float(lo), upper=float(hi))
        out[a + "-" + b] = info
    return out


def summary(x):
    e = abs(x)
    return dict(
        mae=float(e.mean()),
        rmse=float(np.sqrt((e**2).mean())),
        bias=float(x.mean()),
        pair_rmse=float(np.sqrt((e**2).mean(1)).mean()),
        median=float(np.median(e)),
        p95=float(np.percentile(e, 95)),
        maximum=float(e.max()),
    )


def by_group(diff, names, full):
    errors = {k: diff[:, :, j] for j, k in enumerate(MODELS)}
    metrics = {k: summary(e) for k, e in errors.items()}
    mae = {k: abs(e).mean(1) for k, e in errors.items()}
    return dict(
        frames=int(diff.shape[0] * diff.shape[1]),
        pairs=len(names),
        graphs=len(set(np.ravel(names))),
        metrics=metrics,
        contrasts=contrast(mae, names, full),
    )


def regions(doc, rows, diff, dipoles, ids):
    # Elements can co-occur. Report occurrence on either molecule and on
    # each oriented endpoint separately, without claiming independent tests.
    out = {}
    for z, element in (
        (1, "H"),
        (6, "C"),
        (7, "N"),
        (8, "O"),
        (9, "F"),
        (15, "P"),
        (16, "S"),
        (17, "Cl"),
    ):
        members = {k for k in ids if z in doc["monomers"][k]["z"]}
        parts = {}
        for name, sides in (
            ("either", ("left", "right")),
            ("left", ("left",)),
            ("right", ("right",)),
        ):
            mask = np.array([any(r[t] in members for t in sides) for r in rows])
            parts[name] = dict(
                pairs=int(mask.sum()),
                mae=abs(diff[mask]).mean((0, 1)).tolist() if mask.any() else None,
            )
        sel = [j for j, k in enumerate(ids) if k in members]
        out[element] = dict(
            **parts, monomers=len(sel), dipole=dipoles[sel].mean(0).tolist() if sel else None
        )
    return out


def endpoint_mae(names, x):
    lut, pos = np.unique(names, return_inverse=True)
    pos = pos.reshape(-1, 2)
    table = np.zeros((len(lut), x.shape[2]))
    e = abs(x).mean(1)
    np.add.at(table, pos[:, 0], e)
    np.add.at(table, pos[:, 1], e)
    counts = np.bincount(pos.ravel())
    require(counts.min() > 0, "Missing endpoint")
    return dict(
        count=len(lut),
        degree=[int(counts.min()), int(counts.max())],
        mae=(table / counts[:, None]).mean(0).tolist(),
    )


def decision(development, primary, delta):
    return bool(
        development
        and np.isfinite(delta)
        and delta <= 0.03
        and all(primary[k]["upper"] < 0 for k in ("pairs", "endpoints"))
    )


def score(root, large, contacts, weights, isolated, stamp, labels):
    lock, values, doc, rows = ready(root, large, contacts, weights, isolated, stamp)
    order, y, mu, quality = ledger.extract(
        isolated, contacts, doc, "confirm", labels, preflight.PLAN, stamp
    )
    require(list(order) == lock["indices"], "Different pose ordering")
    targets = np.array([mu[k] for k in lock["orientations"]])
    predicted = values["energy"].copy()
    # Where the three R1 and six new arms are available, score the energy
    # printed by LAMMPS. All nine columns have a second analytic check.
    for j, k in enumerate(predictions.NATIVE):
        predicted[:, MODELS.index(k)] = values["native"][:, j]
    diff = (predicted - y[:, None]).reshape(384, 3, len(MODELS))
    dip = np.linalg.norm(values["moment"] - targets[:, None, :], axis=2)
    require(
        dip.shape == (128, len(MODELS)) and np.isfinite(dip).all() and np.isfinite(diff).all(),
        "Missing values",
    )
    groups = {}
    for name, index, sl in subsets(rows):
        names = values["names"][index]
        groups[name] = by_group(diff[index, sl, :], names, name == "all")
    moments = {
        k: dict(
            mean=float(v.mean()),
            rmse=float(np.sqrt((v * v).mean())),
            median=float(np.median(v)),
            p95=float(np.percentile(v, 95)),
            maximum=float(v.max()),
        )
        for k, v in zip(MODELS, dip.T, strict=True)
    }
    primary = groups["all"]["contrasts"]["-".join(PRIMARY)]
    delta = moments[PRIMARY[0]]["mean"] - moments[PRIMARY[1]]["mean"]
    accepted = decision(lock["development"][PRIMARY[0]], primary, delta)
    secondary = regions(doc, rows, diff, dip, lock["graphs"])
    out = root / "evaluation"
    out.mkdir(exist_ok=True)
    path = out / "confirm.npz"
    require(not path.exists(), "Confirmation exists")
    np.savez(
        path,
        error=diff,
        dipole=dip,
        energy=y.reshape(384, 3),
        vectors=targets,
        prediction=predicted,
    )
    report = dict(
        protocol=selection.SPEC,
        manifest=lock["manifest"],
        lock=stamp,
        labels=labels,
        methods=MODELS,
        primary=PRIMARY,
        accepted=accepted,
        development=lock["development"],
        source=quality,
        dipole_difference=delta,
        groups=groups,
        moments=moments,
        elements=secondary,
        endpoints=endpoint_mae(values["names"], diff),
        arrays=digest(path),
        program=digest(Path(__file__)),
    )
    print("decision", accepted, delta, primary)
    print(save(path.with_suffix(".json"), report))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in "root large contacts weights isolated".split():
        p.add_argument(k, type=Path)
    p.add_argument("stamp")
    p.add_argument("labels")
    score(**vars(p.parse_args()))
