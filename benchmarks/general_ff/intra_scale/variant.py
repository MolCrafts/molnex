"""Generate scaled and complementary curves with fixed R1 sites, bonded terms and exclusions."""

from __future__ import annotations

import itertools
import shutil
from pathlib import Path

import numpy as np

from intra_scale import plan
from native_tables import periodic
from native_torsion import export
from nonbonded.pair_export import CUT, INNER, TAPER, emit_curve, pair_value
from torsion_scan import common as c
from torsion_scan import deck

TEST = "3dfcac579d0558264927fd6f2c4acb12f9c2fae2c25c5c61f0da0ab13e7e5fc5"


def aggregate(systems, name, fit):
    keys = [k for k in plan.groups(fit) if k.split("-")[0] == name]
    x = np.concatenate([systems[k]["xyz"] for k in keys])
    r1, r2 = deck.LEFT, deck.RIGHT
    nearest, diameter = deck.copy_distances(x)
    c.require(diameter < TAPER and nearest > 16, "Overlapping copies")
    return keys, np.concatenate([x + r1, x + r2], axis=1), nearest


def variants(a, b, s):
    c.require(np.isfinite(s) and 0 <= s <= 1, "Invalid electrostatic scaling")
    weights = export.parts(a, b)
    rows = [
        (x, y, export.ELECTRIC * v) for (x, y, _), v in zip(weights, (s, 1.0 - s), strict=True)
    ]
    r = np.r_[np.geomspace(INNER, TAPER, 64), np.linspace(TAPER, CUT, 27)]
    total = np.array(pair_value(r, a, b, export.ELECTRIC))
    radial = np.array(pair_value(r, a, b, 0.0))
    target = s * (total - radial) + 0.5 * radial
    u, v = (np.array(pair_value(r, *args)) for args in rows)
    delta = max(
        float(np.max(abs(x - y) / (1 + abs(y)))) for x, y in ((u, target), (u + v, total))
    )
    c.require(delta < 1.0e-10, "Curve reconstruction failed")
    return rows, delta


def replace(src, out, s):
    index = c.read(src / "inference.json")
    h = c.read(src / "deck.json", index["deck"])
    p = c.read(src / "parameters.json", h["parameters"])
    c.require(
        index["graphs"] == 1
        and index["copies"] == 2
        and index["graph_calls_per_step"] == 0
        and all(c.digest(src / k) == v for k, v in h["files"].items())
        and p["scale14"] == export.topology.SCALED,
        "Original export changed",
    )
    out.mkdir(parents=True)
    for k in ("system.data", "system.prm"):
        shutil.copyfile(src / k, out / k)
    params = out / "system.prm"
    params.write_text(
        export.unique(
            params.read_text(),
            f"mpole-14-scale {plan.BASE:.17g}\n",
            f"mpole-14-scale {s:.17g}\n",
        )
    )
    mapping = export.representatives(p, h["atom_types"])
    test = 0.0
    n = 0
    with (out / "system.table").open("x") as f:
        f.write("# UNITS: real  CONTRIBUTOR: MolNex  COMMENT: scaled 1-4 and complement\n")
        for i, j in itertools.combinations_with_replacement(sorted(mapping), 2):
            a = periodic.pair(mapping[i], mapping[j])
            b = periodic.pair(mapping[j], mapping[i])
            rows, error = variants(a, b, s)
            test = max(test, error)
            for tag, v in zip(("A", "B"), rows, strict=True):
                emit_curve(f, f"{tag}{i}_{j}", *v)
                n += 1
    c.require(
        n == h["curves"]
        and (
            s != plan.BASE
            or all(c.digest(out / k) == h["files"][k] for k in ("system.table", "system.prm"))
        ),
        "Base deck failed reproduction",
    )
    p["scale14"] = dict(p["scale14"], permanent_and_penetration=s)
    p["intra_scaling_spec"] = plan.SPEC
    return p, index["deck"], test


def parent(systems, folder, weights, name, profile, fit, archive=None):
    keys, x, cross = aggregate(systems, name, fit)
    req = deck.settings(systems[keys[0]], name, profile)
    c.require(
        all(
            systems[k]["molecule"] == systems[keys[0]]["molecule"]
            and systems[k]["harmonic"] == req["harmonic"][name]
            for k in keys
        ),
        "Changing parameters across angles",
    )
    if fit:
        root = archive / (name + "-" + profile)
        doc = c.read(archive / "summary.json", plan.RUN)
        status = c.read(root / "engine/status.json", doc["records"][root.name])
        case = c.read(root / "input/case.json", status["case"])
        src = root / "periodic"
        c.require(
            c.digest(src / "deck.json") == case["deck"] and c.read(src / "request.json") == req,
            "Wrong parent sites",
        )
    else:
        src = folder / "templates" / (name + "-" + profile)
        export.execute(weights, req, src)
    return src, keys, x, cross


def create(inputs, out, branch, scale, fit):
    src, keys, x, cross = inputs
    dest = out / "input"
    p, origin, err = replace(src, dest, scale)
    (dest / "system.in").write_text(deck.schedule((src / "system.in").read_text()))
    option = "polarization MUTUAL\npolar-iter 250\npolar-eps 1e-10\n"
    (dest / "system.key").write_text("cutoff 14\ntaper 12\n" + option)
    (dest / "poses.dump").write_text(
        deck.table.dump(x, deck.table.bounds((src / "system.data").read_text()))
    )
    meta = dict(
        source=c.digest(Path(__file__)),
        parent=origin,
        curve_error=err,
        scans=keys,
        frames=len(x),
        profile=branch,
        fit=fit,
        design=plan.PREVIOUS if fit else TEST,
        min_cross_A=cross,
        spec=plan.SPEC,
        scale=scale,
        network_calls_per_frame=0,
        parameters=c.save(dest / "parameters.json", p),
        files={k: c.digest(dest / k) for k in deck.SCAN_FILES},
    )
    return c.save(dest / "case.json", meta)
