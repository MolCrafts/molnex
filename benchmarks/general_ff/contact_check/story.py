"""Offline view of the locked SHEF and MolLR25 A scores. No model evaluation."""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
from pathlib import Path

import molpy as mp
import numpy as np

from contact_check import panel
from nonbonded.identity import digest, read

LOCAL = Path(__file__).resolve().parent
PLAN = "b05d18984a9055764f35e676b730b7786c18f0afd69aa4a19988fdf9980f65bf"
DISSOCIATION = "46a302cf8b976497e4987f9bbc78495d77b83ff7d37574ba4989cd93f14bb3f0"
FIELDS = (
    "total",
    "sapt",
    "m06",
    "coulomb",
    "reference_exchange",
    "reference_induction",
    "reference_dispersion",
    "mono",
    "cp",
    "induced",
    "rep_p27",
    "disp_p27",
    "rep_s27",
    "disp_s27",
    "s25",
    "s26",
    "s27",
    "p25",
    "p26",
    "p27",
    "ff",
    "pol",
    "ff_q",
    "ELEC",
)
SUMMARY = ("number", "label", "donor", "acceptor", "nearest", "farthest", "seen", "reason")


def rows(base, root):
    plan = read(root / "records/full.json", PLAN)
    record = read(base / "evaluation/shef-results.json", panel.SCORES)
    meta = read(base / "evaluation/shef.json", record["source"])
    path = base / "evaluation/shef.npz"
    if digest(path) != meta["arrays"] or record["versions"]["27A"] != panel.RELEASE:
        raise ValueError("Model or panel changed")
    with np.load(path, allow_pickle=False) as f:
        arrays = {k: f[k] for k in FIELDS}
    result = []
    for i, (item, raw) in enumerate(zip(plan["records"], meta["records"], strict=True)):
        energies = {k: float(a[i]) if math.isfinite(a[i]) else None for k, a in arrays.items()}
        common = item["label"] in ("Cl", "P", "S")
        if (
            item["row"] != i
            or raw["file"] != item["file"]
            or any(item[k] != energies[k] for k in ("s27", "p27", "total"))
            or any(
                (v is None) != (k in ("pol", "ELEC") and not common)
                for k, v in energies.items()
            )
        ):
            raise ValueError("Inconsistent SHEF correspondence")
        positions = np.concatenate([m["xyz"] for m in item["request"]["molecules"]])
        first, second = item["closest"]
        if (
            abs(
                mp.Box(mp.core.Cell.undefined()).bond_lengths(positions, [(first, second)])[0]
                - item["nearest"]
            )
            > 1e-10
        ):
            raise ValueError("Wrong contact")
        result.append(
            dict(
                **{k: item[k] for k in (*SUMMARY, "n", "closest", "bonds")},
                z=[panel.SYMBOLS[z] for z in item["z"]],
                xyz=positions.round(8).tolist(),
                **energies,
            )
        )
    for key, seq in (
        ("all", result),
        ("common", [r for r in result if r["pol"] is not None]),
        ("missing", [r for r in result if r["pol"] is None]),
        ("seen_0", [r for r in result if not r["seen"]]),
        *(("label_" + z, [r for r in result if r["label"] == z]) for z in panel.LABELS),
    ):
        truth = record["results"][key]["energy"]
        if len(seq) != truth["pairs"]:
            raise ValueError("Wrong selection")
        for method, metrics in truth["metrics"].items():
            diff = np.array([r[method] - r["total"] for r in seq])
            if (
                abs(abs(diff).mean() - metrics["pair_mae"]) > 1e-10
                or abs(diff.mean() - metrics["pair_bias"]) > 1e-10
            ):
                raise ValueError("Source score mismatch")
    return result, record


def paired(p, key):
    if key not in p:
        return [p["delta"][0]]
    return [p["delta"][0], p[key]["lower"][0], p[key]["upper"][0]]


def summary(base, root, long_range):
    data, record = rows(base, root)
    lr = read(long_range / "evaluation/A-results.json", DISSOCIATION)
    if (
        lr["section"] != "A"
        or lr["reference_force_valid"]
        or lr["main"] != 666
        or lr["pol_pairs"] != 1
        or lr["versions"] != record["versions"]
    ):
        raise ValueError("Changed dissociation panel")
    ranges = {}
    for part, metrics in lr["results"]["primary"].items():
        ranges[part] = {
            key: dict(
                n=g["pairs"],
                samples=g["rows"],
                values={m: r["pair_mae"] for m, r in g["metrics"].items()},
                change=paired(g["paired"]["p27-s27"], "monomers"),
            )
            for key, g in metrics.items()
            if key in ("energy", "slope")
        }
    contrasts = {}
    for name in ("all", "common"):
        comp = record["results"][name]["energy"]["paired"]
        contrasts[name] = {
            m: {k: paired(p, k) for k in ("fragments", "pairs")} for m, p in comp.items()
        }
    return dict(
        rows=data,
        lr=ranges,
        contrasts=contrasts,
        versions=record["versions"],
        sources=dict(shef=panel.SCORES, lr=DISSOCIATION, plan=PLAN),
        native=None,
    )


def csv_bytes(rows):
    out = io.StringIO(newline="")
    sheet = csv.writer(out)
    fields = (*SUMMARY, *FIELDS)
    sheet.writerow(fields)
    for row in rows:
        sheet.writerow([row[k] for k in fields])
    return out.getvalue().encode("utf-8-sig")


def render(obj, output):
    page = (LOCAL / "story.html.in").read_text()
    data = json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    for token, txt in [
        ("%%CSS%%", (LOCAL / "story.css").read_text()),
        ("%%JS%%", (LOCAL / "story.js").read_text()),
        ("%%DATA%%", data),
    ]:
        if page.count(token) != 1:
            raise ValueError("Invalid template")
        page = page.replace(token, txt)
    output.mkdir(parents=True, exist_ok=True)
    dest = output / "general-ff-27.html"
    dest.write_text(page)
    (output / "general-ff-27-shef.csv").write_bytes(csv_bytes(obj["rows"]))
    print(dest.name, len(obj["rows"]), dest.stat().st_size, digest(dest))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "root", "long_range", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--audit", type=Path)
    p.add_argument("--sha")
    a = p.parse_args()
    obj = summary(a.base, a.root, a.long_range)
    if a.audit:
        if not a.sha:
            raise ValueError("Missing digest")
        native = read(a.audit, a.sha)
        if native["plan"] != PLAN or native["release"] != panel.RELEASE:
            raise ValueError("Wrong native comparison")
        obj["native"] = native
    render(obj, a.output)
