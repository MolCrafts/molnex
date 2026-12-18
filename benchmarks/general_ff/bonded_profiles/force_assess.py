"""Frozen two-domain validation against both controls, with separate new molecular panels."""

from __future__ import annotations

import argparse
import hashlib
from contextlib import ExitStack
from pathlib import Path

import h5py
import numpy as np
import torch

from bonded_profiles import (
    balanced,
    balanced_assess,
    balanced_select,
    census,
    comparison,
    force_select,
    force_training,
    frozen,
    mixture,
    models,
    projection,
    scans,
    targets,
)
from bonded_profiles import physics as h
from bonded_profiles import representability as rep
from chemistry import group_key
from conformers import pack
from field_response.common import digest, read, require, save

CHECK = "5d9490640fe9b7b360d70cc2db2a42f59b02f03a6689e805545f7be7e8048a7b"
PANEL = "fa02ef4ba4a0e031fcd922fdc93ac1645b463548c9b6b06d506333f56e63bbe3"
FRESH = {"spice": 102310, "scan": 45343}
GROUPS = "e17d1b84c265fd6484cb6aff4f707741dcd619dce1ec6f7091293b1dd4e50c5d"


def setup(a):
    nets, seals = comparison.setup(a)
    rec = a.experiment / "records"
    folder = a.experiment / "models"
    prior = read(rec / "preflight.json", CHECK)
    lock = read(rec / "lock.json", a.lock)
    cfg = read(folder / "settings.json", lock["table"])
    require(
        prior["identity"]["program"] == digest(force_training.__file__)
        and prior["identity"]["survey"] == digest(balanced_select.__file__)
        and prior["identity"]["plan"]
        == lock["plan"]
        == force_training.PLAN
        == digest(a.experiment / "evidence/spec.md")
        and lock["program"] == digest(force_select.__file__)
        and lock["preflight"] == CHECK
        and lock["panel"] == digest(rec / "fresh-panel.json") == PANEL
        and lock["mixture"] == digest(mixture.__file__)
        and lock["parent"] == seals["144"] == balanced.PARENT
        and lock["lj"] == digest(folder / "contact.json") == digest(a.spice / "models/contact.json")
        and cfg == {k: lock[k] for k in ("fractions", "models", "settings")}
        and cfg["fractions"] == lock["development"]["selected"]["fractions"]
        and cfg["settings"] == nets["144"][1]
        and all(lock["candidates"][k] == v for k, v in cfg["models"].items())
        and len(lock["candidates"]) == 10
        and lock["development"]["choices"] == 844,
        "Different selection",
    )
    nets["156"] = (mixture.networks(folder, cfg), cfg["settings"])
    return nets, seals, lock["passed"]


def labels(g, r):
    n, m = r["frames"], len(r["z"])
    x = census.coordinates(g, r)
    require(
        hashlib.sha256(np.ascontiguousarray(x, dtype="<f8").tobytes()).hexdigest()
        == r["coordinates"],
        "Coordinate mismatch",
    )
    e = pack.field(g, "dft_total_energy", (n,), "hartree")
    grad = pack.field(g, "dft_total_gradient", (n, m, 3), "hartree/bohr")
    if "formation_energy" in g:
        form = pack.field(g, "formation_energy", (n,), "hartree")
        require(np.ptp(e - form) < 1e-8, "Inconsistent electronic energy")
    return x, targets.KCAL * (e - e.mean()), (-targets.KCAL / pack.BOHR) * grad


def enrolled(a, stack, seals):
    if not a.fresh:
        return balanced_assess.enrolled(a, stack, seals)
    fresh = read(a.experiment / "records/fresh-panel.json", PANEL)
    info = fresh["proof"]
    require(
        frozen.historical(info, "force_panel.py")
        and info["plan"] == force_training.PLAN
        and info["scans"] == frozen.PROGRAM["scans.py"]
        and info[a.data] == digest(a.source)
        and info["spice"] == pack.SOURCE
        and info["scan"] == scans.FILES[46][0]
        and len({r["group"] for k in FRESH for r in fresh[k]["rows"]}) == 4096,
        "Different panel or inputs",
    )
    db = stack.enter_context(h5py.File(a.source, "r", rdcc_nbytes=64 * 1024**2))
    rows = fresh[a.data]["rows"]
    fn = labels if a.data == "spice" else scans.label
    return rows, (fn(db[r["uid"]], r) for r in rows), PANEL, None


def control_changes(old, summary, flags, missing):
    """Quantify every migration difference. The original tolerance still gates release."""
    previous = old["full"]
    require(
        all(previous[k] == summary[k] for k in ("graphs", "frames"))
        and old["flagged_frames"] == flags,
        "Changed historical coverage",
    )
    values = {}
    changed = []
    for name in comparison.KEYS:
        before, after = [data["metrics"][name] for data in (previous, summary)]
        if before["worst_ids"] != after["worst_ids"]:
            changed.append(name)
        values[name] = {
            key: np.subtract(after[key], before[key]).tolist()
            for key in ("mean", "median", "p95", "worst")
        }
    peak = float(max(np.max(np.abs(v)) for data in values.values() for v in data.values()))
    delta_lj = missing - old["unfitted_lj_graphs"]
    passed = peak < 2e-9 and not changed and not delta_lj
    if passed:
        balanced_assess.reproduce(old, summary, flags, missing)
    return dict(
        error=peak, passed=passed, deltas=values, changed_worst_ids=changed, unfitted_delta=delta_lj
    )


def compute(a):
    torch.set_num_threads(1)
    tag = ("new-" if a.fresh else "") + a.data
    path = a.experiment / "records" / (tag + "-comparison.json")
    require(not path.exists(), "Existing comparison")
    nets, seals, accepted = setup(a)
    table, alt, support = models.pair_tables(a.experiment / "models/contact.json")
    audit = read(a.groups, GROUPS)
    require(audit["preprocessing"] == frozen.native(), "Unverified MolPy implementation")
    panel = (
        ("156/" + a.data)
        if a.fresh
        else ("spice/confirmation" if a.data == "spice" else "scan46/confirmation")
    )
    excluded = {
        row["uid"]: (row["historical"], scaffold)
        for scaffold, entries in audit["merged"].items()
        for row in entries
        if row["panel"] == panel
    }
    out = []
    unique = []
    flags = missing = 0
    with ExitStack() as stack:
        records, points, stamp, old = enrolled(a, stack, seals)
        require(
            len({r["group"] for r in records}) == len(records) == len({r["uid"] for r in records}),
            "Duplicates",
        )
        graphs = models.graphs([r["smiles"] for r in records], a.weights, table)
        for i, (r, (x, e, f), (mol, g)) in enumerate(zip(records, points, graphs, strict=True)):
            require(np.array_equal(r["z"], g.z) and r["frames"] == len(e), "Wrong position map")
            flags += int((~h.label_quality(x, f)).sum())
            missing += int(any(not support[models.vdw.NAMES[k]] for k in g.types))
            val = {"prior": comparison.errors(e, f, h.evaluate(g, x, h.prior(g)))}
            for key, (branches, options) in nets.items():
                c = models.predict(branches, g)
                val[key] = comparison.errors(e, f, h.evaluate(g, x, c))
                for name in rep.PROFILES:
                    profile = h.PROFILES[name]
                    v, y, _ = projection.project(
                        g, c, profile, alt, projection.Settings(**options[name])
                    )
                    val[key + "-" + name] = comparison.errors(e, f, h.evaluate(v, x, y, profile))
            out.append((r["uid"], len(e), val))
            if r["uid"] in excluded:
                require(excluded[r["uid"]] == (r["group"], group_key(mol)), "Grouping changed")
            else:
                unique.append(out[-1])
            if (i + 1) % 256 == 0:
                print(tag, i + 1, flags, flush=True)
    methods = [*comparison.KEYS, "156", *("156-" + k for k in rep.PROFILES)]
    pairs = [("156", k) for k in ("140", "144", "prior")]
    for name in rep.PROFILES:
        pairs.extend([("156-" + name, k + "-" + name) for k in ("140", "144")])
        pairs.append(("156-" + name, "156"))
    require(
        len(out) == audit["panels"][panel] and len(unique) == audit["distinct"][panel],
        "Panel coverage",
    )
    summary = comparison.summary(out, methods, pairs)
    sensitivity = comparison.summary(unique, methods, pairs)
    if old is None:
        require(
            summary["graphs"] == 2048 and summary["frames"] == FRESH[a.data],
            "Incomplete evaluation",
        )
        changes = None
    else:
        changes = control_changes(old, summary, flags, missing)
    note = dict(
        full=summary,
        distinct=sensitivity,
        grouping=GROUPS,
        controls=changes,
        preprocessing=frozen.native(),
        program=digest(__file__),
        fields=comparison.FIELDS,
        methods={**seals, "156": a.lock},
        source=tag,
        targets=stamp,
        development_passed=accepted,
        retrospective=not a.fresh,
        control_max_error=changes["error"] if changes is not None else None,
        flagged_frames=flags,
        unfitted_lj_graphs=missing,
        scoring=digest(comparison.__file__),
        resamples=4096,
        seed=143,
    )
    print(save(path, note), flush=True)


def decision(experiment, key):
    rec = experiment / "records"
    lock = read(rec / "lock.json", key)
    receipts = {}
    metrics = {}
    control_checks = {}
    for prefix in ("", "new-"):
        for domain in FRESH:
            tag = prefix + domain
            path = rec / (tag + "-comparison.json")
            data = read(path)
            require(
                data["program"] == digest(__file__)
                and data["source"] == tag
                and data["scoring"] == digest(comparison.__file__)
                and data["methods"]["156"] == key
                and data["development_passed"] == lock["passed"]
                and data["retrospective"] == (prefix == "")
                and data["grouping"] == GROUPS
                and data["preprocessing"] == frozen.native()
                and (
                    data["targets"] == PANEL
                    if prefix
                    else data["control_max_error"] == data["controls"]["error"]
                ),
                "Inconsistent comparisons",
            )
            receipts[tag] = digest(path)
            if prefix:
                metrics[domain] = data["full"]["metrics"]
            else:
                control_checks[domain] = (
                    data["controls"]["passed"] and data["control_max_error"] < 2e-9
                )

    def ratios(field):
        return np.array(
            [
                np.asarray(d["156"][field][:2]) / np.asarray(d["144"][field][:2])
                for d in metrics.values()
            ]
        )

    main = ratios("mean")
    tail = ratios("p95")
    tests = dict(
        development=lock["passed"],
        original_controls=all(control_checks.values()),
        means=bool((main <= 1).all()),
        gain=bool(main.mean() <= 0.99),
        p95=bool((tail <= 1.03).all()),
    )
    return dict(
        program=digest(__file__),
        lock=key,
        inputs=receipts,
        fields=["energy", "force"],
        domains=list(metrics),
        ratios=main.tolist(),
        score=float(main.mean()),
        tails=tail.tolist(),
        checks=tests,
        eligible=all(tests.values()),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("spice", "scan", "joint", "experiment", "weights", "source"):
        p.add_argument(name, type=Path)
    p.add_argument("data", choices=FRESH)
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--lock", required=True)
    p.add_argument("--groups", type=Path, required=True)
    compute(p.parse_args())
