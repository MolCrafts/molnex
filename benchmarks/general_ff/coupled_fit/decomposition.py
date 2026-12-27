"""Match the 64 total energies to the 71 frozen-density controls, after both locks."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from fixed_fit.contract import require
from medium_fit import confirm, reference
from nonbonded.identity import digest, read, save
from rank_validation import metrics

PLAN = "5fb82008f36d42121592f57b820a681ca198c22a23200e6adb6e5e453cda2bde"
SCORED = "1ef98f20e583f0f6a37c5e62fbd3c6e73874caeb9f9ee8256d373d9b9911955f"
LIMIT = 4e-5
BRANCHES = {"mutual": "p", "static": "s"}


def locked(path, stamp):
    meta = read(path.with_suffix(".json"), stamp)
    f = path.with_suffix(".npz")
    require(digest(f) == meta["arrays"], "Different sealed arrays")
    with np.load(f, allow_pickle=False) as z:
        return meta, dict(z)


def verify(root, large, contacts, static, isolated, before, after):
    require(
        digest(root / "evidence/decomposition.md") == PLAN
        and digest(Path(__file__).with_name("DECOMPOSITION.md")) == PLAN,
        "Plan changed",
    )
    a, v = locked(large / "evaluation/results", before)
    b, u = locked(root / "evaluation/results", after)
    j, y = locked(static / "evaluation/confirm", SCORED)
    aa, ap = locked(large / "evaluation/predictions", a["predictions"])
    bb, bp = locked(root / "evaluation/predictions", b["lock"])
    jj, jp = locked(isolated / "evidence/predictions", j["lock"])
    require(
        a["predictions"] == b["shared_with"] == bb["prior"]
        and a["ledger"] == b["receipt"] == digest(contacts / "qm/confirm.json")
        and aa["keys"] == bb["keys"] == jj["keys"]
        and aa["pairs"] == bb["pairs"] == jj["records"]
        and aa["indices"] == bb["indices"] == jj["indices"]
        and jj["pairs"] == len(set(aa["pairs"])) == 384
        and len(set(aa["keys"])) == len(set(aa["indices"])) == 384
        and jj["models"] == j["methods"]
        and j["accepted"],
        "Unpaired controls or samples",
    )
    for pred, observed in ((ap, v), (bp, u), (v, u)):
        for k, val in pred.items():
            np.testing.assert_array_equal(val, observed[k])
    doc, roster, _ = reference.roster(large, contacts, "confirm")
    rows = [r for _, r in roster]
    require([i for i, _ in roster] == aa["indices"], "Reordered contact ledger")
    for k in ("keys", "names", "nearest"):
        np.testing.assert_array_equal(jp[k], v[k])
    np.testing.assert_array_equal(jp["names"], [[r["left"], r["right"]] for r in rows])
    np.testing.assert_array_equal(jp["nearest"], [[z["nearest"] for z in r["poses"]] for r in rows])
    np.testing.assert_array_equal(jp["keys"], aa["keys"])
    model = j["methods"]
    native = jp["energy"].copy()
    require(len(set(jj["engine"])) == 9, "Unexpected native controls")
    for i, k in enumerate(jj["engine"]):
        native[:, model.index(k)] = jp["native"][:, i]
    np.testing.assert_array_equal(y["prediction"], native)
    err = native.reshape(384, 3, len(model)) - y["energy"].reshape(384, 3, 1)
    np.testing.assert_array_equal(err, y["error"])
    require(np.isfinite(err).all(), "Invalid electrostatic deviations")
    return (
        rows,
        u,
        dict(zip(model, err.transpose(2, 0, 1), strict=True)),
        dict(
            original=a["predictions"],
            refit=b["lock"],
            static=j["lock"],
            total=a["ledger"],
            coulomb=j["labels"],
            contacts=doc.get("design") if isinstance(doc.get("design"), str) else None,
        ),
    )


def decompose(total, permanent):
    """The residual includes *all* components outside the frozen-density Coulomb term."""
    t, c = np.asarray(total, float), np.asarray(permanent, float)
    require(t.shape == c.shape and t.size > 0 and np.isfinite([t, c]).all(), "Unmatched errors")
    r = t - c

    def stats(z):
        return dict(
            bias=float(z.mean()), mae=float(abs(z).mean()), rmse=float(np.sqrt(np.mean(z * z)))
        )

    lhs = float(np.mean(t * t))
    cross = float(2 * np.mean(c * r))
    rhs = float(np.mean(c * c) + np.mean(r * r) + cross)
    require(abs(lhs - rhs) <= 1e-11 * max(1.0, lhs, abs(cross)), "MSE decomposition failed")
    return dict(
        total=stats(t),
        permanent=stats(c),
        remainder=stats(r),
        cross=cross,
        different_sign=float(np.mean(c * r < 0)),
        identity=abs(lhs - rhs),
    )


def analyze(v, statics, rows):
    methods = {"ff": "ff", "pol": "pol"}
    for mode, prefix in BRANCHES.items():
        methods.update({prefix + k + "r2": "r2" for k in ("60", "65")})
        methods[prefix + "78r2"] = "r2_joint"
        methods.update({k + "_" + mode: "r2_joint" for k in ("shift60", "shift65")})
    total = {k: v[k] - v["energy"] for k in methods}
    delta = statics["r2_joint"] - statics["r2"]
    checks = {}
    for mode, prefix in BRANCHES.items():
        for old in ("60", "65"):
            name = "shift" + old + "_" + mode
            gap = float(abs(v[name] - v[prefix + old + "r2"] - delta).max())
            require(gap < LIMIT, f"Change outside the penetration kernel in {name} ({gap})")
            checks[name] = gap
    errors = metrics.errors(v, methods)
    reports = {}
    for name, ids, sl in confirm.subsets(rows):
        x = (ids, sl)
        metrics_by_method = {k: decompose(total[k][x], statics[c][x]) for k, c in methods.items()}
        branches = {}
        for mode, prefix in BRANCHES.items():
            old = prefix + "65r2"
            shifted = "shift65_" + mode
            new = prefix + "78r2"
            improve = np.abs(statics["r2_joint"][x]) < np.abs(statics["r2"][x])
            worse = errors[shifted][x][..., 0] > errors[old][x][..., 0]
            changed = improve & worse
            recover = errors[new][x][..., 0] < errors[shifted][x][..., 0]
            scores = {k: errors[k][x].mean((0, 1)) for k in (old, shifted, new)}
            branches[mode] = dict(
                mean={k: s.tolist() for k, s in scores.items()},
                shifted=(scores[shifted] - scores[old]).tolist(),
                refit=(scores[new] - scores[shifted]).tolist(),
                combined=(scores[new] - scores[old]).tolist(),
                static_better=int(improve.sum()),
                total_worse=int(worse.sum()),
                conflict=int(changed.sum()),
                fraction=float(changed.mean()),
                recovered=int((changed & recover).sum()),
            )
        reports[name] = dict(
            pairs=len(ids), frames=delta[x].size, methods=metrics_by_method, branches=branches
        )
    return reports, checks


def run(root, large, contacts, static, isolated, before, after):
    rows, u, statics, order = verify(root, large, contacts, static, isolated, before, after)
    groups, checks = analyze(u, statics, rows)
    path = root / "evaluation/decomposition.json"
    require(not path.exists(), "Existing decomposition")
    print(checks, groups["all"]["branches"])
    print(
        save(
            path,
            dict(
                plan=PLAN,
                source=digest(__file__),
                baseline=before,
                refit=after,
                electrostatic=SCORED,
                locks=order,
                maxima=checks,
                groups=groups,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "large", "contacts", "static", "isolated"):
        p.add_argument(k, type=Path)
    p.add_argument("before")
    p.add_argument("after")
    run(**vars(p.parse_args()))
