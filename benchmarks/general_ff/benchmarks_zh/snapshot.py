"""Reconstruct the Chinese reference report directly from signed aggregate results.

No geometries, per-compound coordinates, force-field weights, external code
or model outputs for individual molecules are distributed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

FILES = {
    "atlas": "ba067d43cf4c359e0307d1a7546a55889f52461e14403e3cccde65e18e9b2b31",
    "fig": "126089f25b0875d4dbde9ddb0ee069114cb3d18b02d34a50bb6bdfdc68ab6c4a",
    "des": "ea8c54722a75e693a3267bc3dd8e42639a739e31b6b8eec2b5dc5a30113d4955",
    "splinter": "657156f9d11270c726531e72d5b5afc39f2d4804cd160ebe6cf561a47bddb36e",
    "single": "5210cc324c39a9231a2fb7aceba5c283aa0b8a76a0f1377c64463f756c2bea75",
    "old_splinter": "48dcce03b76c0a88575fac9811942c26bb59ff67a9eb47f4899dd13816f4aad2",
    "old_fig": "72c29d29b378f0a297488074c32aae4a3913d93184089a5a2b4c2b21771b06c2",
    "development": "9772fbe8b6b96e061794b56b32dbc9031a63f6c0075ebe4ec4a32ea468978e3e",
}
SETS = {
    "fig": (
        "common",
        "paper",
        "attractive",
        "weak",
        "repulsive",
        "above",
        "ge2",
        "lt2",
        "neutral",
        "ion",
        "novel",
        "familiar",
    ),
    "atlas": (
        "common",
        "primary",
        "unique",
        "common_R739x5",
        "common_SH250x10",
        "R739x5",
        "SH250x10",
        "HB375x10",
        "D1200",
        "IHB100x10",
        "D442x10",
        "HB300SPXx10",
        "phosphorus",
        "sulfur",
        "no_ps",
        "chon",
        "common_both_novel",
        "common_one_novel",
        "common_ge2",
        "common_lt2",
    ),
    "splinter": (
        "common",
        "primary",
        "opt_raw",
        "opt_perturb",
        "random",
        "matched",
        "ge2",
        "lt2",
        "neutral",
        "ion",
        "opposite",
        "like",
        "attractive",
        "weak",
        "repulsive",
        "above",
    ),
    "des": (
        "common",
        "primary",
        "ge2",
        "lt2",
        "neutral",
        "ion",
        "novel",
        "familiar",
        "opposite",
        "attractive",
        "repulsive",
        "weak",
    ),
}
IDENTITIES = {
    "old_static": "MolNex 25 S",
    "old_mutual": "MolNex 25 P",
    "static": "MolNex 26A S",
    "mutual": "MolNex 26A P",
    "ff_total": "ByteFF-26",
    "pol_total": "ByteFF-Pol-25",
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def source(path, key):
    if digest(path) != FILES[key]:
        raise ValueError(("Different result", key))
    return json.loads(path.read_bytes())


def validate(group):
    if not 0 < group["pairs"] <= group["rows"]:
        raise ValueError("Missing pairs")
    for k, v in group["paired"].items():
        a, b = k.split("-")
        for i, m in enumerate(("pair_mae", "mean_pair_rmse")):
            delta = group["metrics"][a][m] - group["metrics"][b][m]
            if not math.isclose(delta, v["delta"][i], abs_tol=1e-9, rel_tol=1e-9):
                raise ValueError("Contradictory aggregate")
            if "pairs" in v and v["pairs"]["lower"][i] > v["pairs"]["upper"][i]:
                raise ValueError("Invalid confidence interval")


def snapshot(base, new, organic):
    old = source(base / "precision/splinter-results.json", "old_splinter")
    paper = source(base / "precision/fig-results.json", "old_fig")
    single = source(base / "precision/single-results.json", "single")
    results = {k: source(new / ("evaluation/" + k + "-results.json"), k) for k in SETS}
    if len({r["release"] for r in results.values()}) != 1:
        raise ValueError("Mixed parameters")
    data = {k: {s: v["results"][s] for s in SETS[k]} for k, v in results.items()}
    for panels in data.values():
        for group in panels.values():
            validate(group)
    for k, src in (("fig", paper), ("splinter", old)):
        a = data[k]["common"]
        b = src["groups"]["common"]
        if (a["pairs"], a["rows"]) != (b["pairs"], b["rows"]):
            raise ValueError("Different support")
        for v in ("mutual", "static", "pol_total", "ff_total"):
            key = "old_" + v if v in ("static", "mutual") else v
            if not math.isclose(
                a["metrics"][key]["pair_mae"], b["metrics"][v]["pair_mae"], abs_tol=1.0e-10
            ):
                raise ValueError("Old and replayed scores disagree")
    controls = old["source"]["contacts"]
    d = source(organic / "evidence/development.json", "development")
    panels = {
        k: single["groups"][k]["common"] for k in ("independent", "matched", "second", "both")
    }
    for k, v in panels.items():
        if sum(v["charges"].values()) != v["n"] or v["n"] != (1046 if k == "independent" else 260):
            raise ValueError("Missing molecular profiles")
    return dict(
        asof="2026-12-13",
        release=results["fig"]["release"],
        models=IDENTITIES,
        results=data,
        direct=paper["source"]["direct"],
        threshold=paper["groups"]["paper_original"],
        electrostatic={k: controls[k] for k in ("common", "ge2", "lt2", "opt_raw")},
        units=dict(esp="kcal/(mol e)", dipole="D", energy="kcal/mol"),
        gap=results["fig"]["gap"],
        single=panels,
        columns=single["columns"],
        development=d["results"],
        legacy=old["groups"]["common"],
        inputs=FILES,
    )


def csv_files(out, data):
    with (out / "general-ff-26-energy.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        names = (
            "pair_mae",
            "mean_pair_rmse",
            "pair_bias",
            "pooled_mae",
            "pooled_rmse",
            "pooled_bias",
            "p50",
            "p90",
            "p95",
            "p99",
            "maximum",
            "share_top1",
        )
        w.writerow(["dataset", "subset", "pairs", "frames", "model", "unit", *names])
        for k, parts in data["results"].items():
            for name, p in parts.items():
                for m, metric in p["metrics"].items():
                    w.writerow(
                        [
                            k,
                            name,
                            p["pairs"],
                            p["rows"],
                            IDENTITIES[m],
                            "kcal/mol",
                            *[metric[n] for n in names],
                        ]
                    )
    with (out / "general-ff-26-electrostatic.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "target",
                "subset",
                "net_charge",
                "molecules_or_pairs",
                "frames",
                "model",
                "unit",
                "mean",
                "p50",
                "p90",
                "maximum",
                "mean_pair_rmse",
            ]
        )
        for k, g in data["single"].items():
            for net, h in (("all", g), *g["net"].items()):
                for m, v in h["metrics"].items():
                    for j, metric in enumerate(data["columns"]):
                        unit = data["units"]["dipole" if j == 1 else "esp"]
                        w.writerow(
                            [
                                metric,
                                k,
                                net,
                                h["n"],
                                h["n"] * (2 if k == "both" else 1),
                                m,
                                unit,
                                *[v[u][j] for u in ("mean", "p50", "p90", "maximum")],
                                "",
                            ]
                        )
        for k, g in data["electrostatic"].items():
            for m, v in g["metrics"].items():
                w.writerow(
                    [
                        "sapt0_elst",
                        k,
                        "all",
                        g["pairs"],
                        g["n"],
                        m,
                        "kcal/mol",
                        v["pair_mae"],
                        v["p50"],
                        v["p90"],
                        v["maximum"],
                        v["mean_pair_rmse"],
                    ]
                )


def render(data, out):
    out.mkdir(exist_ok=True, parents=True)
    info = json.dumps(data, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    if "<" in info:
        raise ValueError("HTML metacharacters in data")
    (out / "general-ff-26.json").write_text(info + "\n")
    csv_files(out, data)
    root = Path(__file__).parent
    body = (root / "report.html.in").read_text()
    for token, value in (
        ("@DATA@", info),
        ("@CSS@", (root / "report.css").read_text()),
        ("@VIEWER@", (root / "viewer.js").read_text()),
    ):
        if body.count(token) != 1:
            raise ValueError("Unfilled layout")
        body = body.replace(token, value)
    page = out / "general-ff-26.html"
    page.write_text(body)
    checksum = out / "general-ff-26.sha256"
    files = sorted(k for k in out.glob("general-ff-26*") if k != checksum)
    checksum.write_text("".join(f"{digest(k)}  {k.name}\n" for k in files))
    print(page, page.stat().st_size, digest(page))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("base", "new", "organic", "out"):
        p.add_argument(k, type=Path)
    args = p.parse_args()
    render(snapshot(args.base, args.new, args.organic), args.out)
