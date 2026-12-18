"""Score both designs with shared-monomer resampling, including worst-case controls."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from contact_direction.report import geometry
from field_response import common as c
from generalization import paired
from geometry_audit import sensitivity as s
from medium_contacts import panel
from paired_overlap import train
from split_readout import metrics, predict, score
from split_readout.kernel import checked

PARENT = dict(
    j="j72",
    s="s78",
    p="p78",
    rs="rs78",
    rp="rp78",
    s_move="s78",
    p_move="p78",
    rs_fixed="rs78",
    rp_fixed="rp78",
)


def align(a, doc, part):
    base, ids, _ = predict.sealed(a.history, s.LOCK, part)
    models = train.sealed(a.root, a.pin, part)
    for k in ids:
        np.testing.assert_array_equal(ids[k], models.pop(k))
    rows = panel.selected(doc, part, train.COUNTS[part])
    checked(
        [i for i, _ in rows] == ids["indices"].tolist()
        and [r["key"] for _, r in rows] == ids["keys"].tolist(),
        "Wrong panel",
    )
    total, j, token = score.targets(
        a.history,
        a.previous,
        a.forces,
        a.joint,
        part,
        ids,
        s.LOCK,
        s.CONFIRM if part == "confirm" else None,
    )
    checked(
        c.read(a.history / "eval" / (part + ".json"), s.RELEASE[part])["labels"] == token,
        "Wrong reference",
    )
    p = {name: base[name] for name in (*train.BASE, "p88", "j88", "rp88", "s88", "rs88")}
    for name, values in models.items():
        design, which = name.split("_", 1)
        if which in ("p_fixed", "s_fixed"):
            np.testing.assert_allclose(values, p[which[0] + "78"], atol=1.0e-9, rtol=0)
        else:
            checked(which in PARENT, "Unknown head")
            p[which + "_" + design] = values
    return p, ids, rows, total, j, token


def summarise(err):
    m = metrics.intervals(err)
    return dict(
        **metrics.summary(err),
        tail5=np.sort(m, axis=0)[-int(np.ceil(len(m) * 0.05)) :].mean(0).tolist(),
    )


def contrasts(errors, names):
    values = {k: metrics.intervals(v).reshape(len(names), -1, 2).mean(1) for k, v in errors.items()}
    tests = [
        (k + "_" + code, base) for k, base in PARENT.items() for code in ("absolute", "contact")
    ]
    tests.extend((k + "_contact", k + "_absolute") for k in ("j", "s", "p", "rs", "rp"))
    contrasts = {a + "-" + b: values[a] - values[b] for a, b in tests}
    delta = np.column_stack(list(contrasts.values()))
    lo, hi = paired.endpoint(delta, names)
    return {
        k: dict(
            difference=v.mean(0).tolist(),
            low=lo[2 * i : 2 * i + 2].tolist(),
            high=hi[2 * i : 2 * i + 2].tolist(),
        )
        for i, (k, v) in enumerate(contrasts.items())
    }


def describe(errors, names):
    checked(all(len(v) % len(names) == 0 for v in errors.values()), "Incomplete scans")
    return dict(
        pairs=len(names),
        frames=len(errors["j72"]),
        metrics={k: summarise(v) for k, v in errors.items()},
        paired=contrasts(errors, names),
        cancellation={
            key + code: metrics.quadratic(
                errors["j" + ("72" if code == "78" else code)],
                errors["r" + key + code],
                errors[key + code],
            )
            for code in ("78", "88", "_absolute", "_contact")
            for key in ("s", "p")
        },
    )


def direction(g, errors, total, ids):
    # Sign relative to the closest normalized intermolecular A-to-B vector.
    e = np.array([r["contact"] for r in g])
    result = {}
    for key in ("s", "p"):
        pred = {
            name: np.sum((errors[key + name] + total)[::3, 1:] * e, axis=1)
            for name in ("78", "_absolute", "_contact", "_move_contact")
        }
        ref = np.sum(total[::3, 1:] * e, axis=1)
        out = {}
        for name, value in pred.items():
            flipped = (pred["78"] > 0) & (value < 0) & (ref > 0)
            out[name] = dict(
                wrong=int(np.sum(value * ref < 0)),
                new_attraction=int(flipped.sum()),
                new_keys=ids["indices"][flipped].tolist(),
                strongest=float(value[flipped].min()) if flipped.any() else None,
            )
        result[key] = out
    return result


def gate(groups):
    checks = {}
    for k in ("j", "s", "p"):
        name = k + "_contact"
        ref = PARENT[k]
        limits = {}
        for part in ("near", "all", "heavy", "hydrogen"):
            g = groups[part]
            candidate, parent = (g["metrics"][t] for t in (name, ref))
            for stat in ("mae", "tail5", "maximum"):
                ratio = np.array(candidate[stat]) / np.array(parent[stat])
                limits[part + "_" + stat] = bool(np.max(ratio) <= 1.10)
            if part == "near":
                limits["near_force"] = bool(candidate["mae"][1] <= 0.90 * parent["mae"][1])
                limits["near_paired"] = bool(g["paired"][name + "-" + ref]["high"][1] < 0)
        checks[k] = dict(
            passed=all(limits.values()), failures=[label for label, ok in limits.items() if not ok]
        )
    return checks


def phase(a, doc, part):
    p, ids, rows, total, j, token = align(a, doc, part)
    errs = metrics.errors(p, total, j)
    g = [geometry(doc, 0, r) for _, r in rows]
    heavy = np.array([z["hydrogens"] == 0 for z in g])
    ix = np.arange(len(rows))
    groups = {"all": describe(errs, ids["names"])}
    for name, pose, mask in (
        ("near", 0, ix),
        ("middle", 1, ix),
        ("far", 2, ix),
        ("heavy", 0, ix[heavy]),
        ("hydrogen", 0, ix[~heavy]),
    ):
        groups[name] = describe(
            {k: v[3 * mask + pose] for k, v in errs.items()}, ids["names"][mask]
        )
    worst = {}
    for k in ("j", "s", "p"):
        for design in ("_contact", "_move_contact") if k != "j" else ("_contact",):
            for which, arr in (
                ("residual", errs[k + design]),
                ("shift", p[k + design] - p[PARENT[k]]),
            ):
                for i, label in enumerate(("energy", "force")):
                    values = metrics.intervals(arr)[:, i]
                    loc = int(values.argmax())
                    pair = loc // 3
                    worst[k + design + "_" + which + "_" + label] = dict(
                        row=pair,
                        frame=loc % 3,
                        number=int(ids["indices"][pair]),
                        key=str(ids["keys"][pair]),
                        value=float(values[loc]),
                    )
    output = dict(
        groups=groups,
        worst=worst,
        checks=gate(groups),
        attraction=direction(g, errs, total, ids),
        labels=token,
    )
    print(part, output["checks"], output["attraction"])
    for key in ("near", "all", "heavy", "hydrogen"):
        fmt = groups[key]["metrics"]
        print(
            key,
            " ".join(
                name + " %.3f/%.3f" % tuple(fmt[name]["mae"])
                for name in (
                    "j72",
                    "j88",
                    "j_absolute",
                    "j_contact",
                    "s78",
                    "s_contact",
                    "p78",
                    "p_absolute",
                    "p_contact",
                    "p_move_contact",
                )
            ),
        )
    return output


def run(a):
    doc = panel.inputs(a.contacts)
    summary = {part: phase(a, doc, part) for part in train.COUNTS}
    passed = all(v["passed"] for r in summary.values() for v in r["checks"].values())
    return c.save(
        a.root / "records/evaluation.json",
        dict(
            code=c.digest(__file__),
            pin=a.pin,
            history=s.LOCK,
            statistics_passed=passed,
            deploy=False,
            retrospective=True,
            splits=summary,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "history", "contacts", "previous", "forces", "joint"):
        p.add_argument(key, type=Path)
    p.add_argument("pin")
    print(run(p.parse_args()))
