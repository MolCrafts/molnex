"""Locked 25/26 historical panels, with preregistered 27, 30 and 31 readouts."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from compare.precision_results import attribution, boot_mean
from cross_domain import comparison
from generalization import history
from nonbonded.identity import digest, read, save

METHODS = (*history.PREVIOUS, *history.NEW, "ff_total", "pol_total")
TESTS = tuple(
    (prefix + trial, ref if ref.endswith("_total") else prefix + ref)
    for prefix in ("s", "p")
    for trial, refs in (
        ("27", ("25", "26", "ff_total", "pol_total")),
        ("30", ("25", "26", "27", "e", "ff_total", "pol_total")),
        ("e", ("27", "pol_total")),
    )
    for ref in refs
) + (
    ("p27", "s27"),
    ("p30", "s30"),
    ("p25", "pol_total"),
    ("p26", "pol_total"),
    ("s26", "ff_total"),
)
ELECTRO = ("cp", "cloud", "point", "mono_q", "ff", "pol")
DIFF = tuple(("cloud", k) for k in ELECTRO if k != "cloud") + (
    ("cp", "ff"),
    ("cp", "pol"),
    ("point", "ff"),
)
INTERVALS = (
    "primary",
    "common",
    "paper",
    "opt_raw",
    "unique",
    "ge2",
    "lt2",
    "attractive",
    "neutral",
    "opposite",
    "phosphorus",
    "sulfur",
    "chon",
    "SH250x10",
    "R739x5",
)


def terms(d, panels, name, desc):
    total = {}
    for key, take in panels.items():
        if not take.any():
            continue
        core = key in INTERVALS
        report = comparison.summarize(
            d, take, core, desc, methods=METHODS, tests=TESTS if core else ()
        )
        if not set((*history.PREVIOUS, *history.NEW)) <= set(report["metrics"]):
            raise ValueError("Missing totals")
        total[key] = report
    es = {}
    if name in history.ES:
        common = panels["primary"] & d["es_valid"] & np.isfinite(d["pol"]) & np.isfinite(d["ff"])
        groups = {**panels, "common": common}
        if "mono" in groups:
            del groups["mono"]
        for k, mask in groups.items():
            valid = mask & d["es_valid"]
            if not valid.any():
                continue
            core = k in INTERVALS
            es[k] = comparison.summarize(
                dict(d, total=d["target"]),
                valid,
                core,
                desc,
                methods=ELECTRO,
                tests=DIFF if core else (),
            )
            if not {"cloud", "cp", "point", "mono_q"} <= es[k]["metrics"].keys():
                raise ValueError("Missing electrostatic energies")
    by_energy = {}
    checks = {}
    for k in (*history.PREVIOUS, *history.NEW):
        grouping = dict(
            d, mutual=d[k], good=panels["primary"], mono=np.zeros_like(panels["primary"])
        )
        scores = attribution(grouping)
        expected = (
            total["common"]["metrics"][k]["pair_mae"]
            - total["common"]["metrics"]["pol_total"]["pair_mae"]
        )
        np.testing.assert_allclose(
            sum(v["contribution"] for v in scores.values()), expected, rtol=0.0, atol=1.0e-9
        )
        by_energy[k] = scores
        if name == "fig":
            checks[k] = boot_mean(grouping, panels["paper"])
    return dict(total=total, electrostatic=es, components=by_energy, paper_pooled=checks)


def previous(root, name, report):
    path = root / "evaluation" / (name + "-results.json")
    original = read(path)["results"]
    for tag in ("common", "primary", "paper"):
        if tag not in report["total"]:
            continue
        a = report["total"][tag]
        b = original[tag]
        if a["rows"] != b["rows"] or a["pairs"] != b["pairs"]:
            raise ValueError("Old panel changed")
        for k, src in [
            *history.PREVIOUS.items(),
            ("pol_total", "pol_total"),
            ("ff_total", "ff_total"),
        ]:
            if (k in a["metrics"]) != (src in b["metrics"]):
                raise ValueError((tag, k, "Changed coverage"))
            if k in a["metrics"]:
                for key in ("pair_mae", "mean_pair_rmse", "pooled_mae", "pooled_rmse", "maximum"):
                    np.testing.assert_allclose(
                        a["metrics"][k][key], b["metrics"][src][key], rtol=0.0, atol=1e-10
                    )
    return digest(path)


def run(a, name):
    provenance = history.releases(a)
    dst = a.trial / "retrospective"
    src = dst / (name + ".json")
    doc = read(src)
    path = src.with_suffix(".npz")
    if (
        any(doc[k] != v for k, v in provenance.items())
        or doc["source"] != digest(Path(history.__file__))
        or doc["arrays"] != digest(path)
        or doc["original"] != comparison.OUTPUTS[name]
        or doc["panel"] != name
        or not 0 <= doc["verify"] < 1.0e-7
        or not 0 <= doc["parity"] < 1.0e-10
    ):
        raise ValueError("Unverified history")
    d, panels, desc = history.inputs(a, name)
    with np.load(path, allow_pickle=False) as f:
        if set(f.files) & set(d):
            raise ValueError("Overwriting locked baselines")
        d.update(dict(f))
    report = terms(d, panels, name, desc)
    old = previous(a.root, name, report)
    for k in ("primary", "common", "paper", "opt_raw", "phosphorus"):
        for metric in ("total", "electrostatic"):
            if k in report[metric]:
                s = report[metric][k]
                print(
                    name,
                    metric,
                    k,
                    s["pairs"],
                    s["rows"],
                    {l: round(t["pair_mae"], 5) for l, t in s["metrics"].items()},
                    flush=True,
                )
    print(
        save(
            dst / (name + "-results.json"),
            dict(
                releases=provenance,
                old=old,
                readout=digest(src),
                source=digest(Path(__file__)),
                seed=137,
                replicates=4096,
                **report,
            ),
        ),
        flush=True,
    )


if __name__ == "__main__":
    args = history.parser(__doc__).parse_args()
    for panel in args.panels:
        run(args, panel)
