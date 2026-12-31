"""Paired comparisons for same-conformation prediction and frozen-table transfer."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch

import qm_provenance
from conditioned.molecular_tables import ALTERNATIVES, alternatives, inputs
from conditioned.train_adapter import PANEL
from medium.assess import verified_scores
from medium.qm_metrics import COLUMNS, direct_interval
from medium.validate_reference import SCALES, checked, digest, frames, inspect_case, read
from report import paired, summarize
from train import load_weights, save_json

OLD_QM = "b431a3210703e0915b0773a9fbdfa04e07966b743fd133eba8d7817a8b54ca9a"
OLD_SCORES = "09c4265f0c051aea35cf98ea1c52aa83c482e669cc55342319e34028f8b2df5c"
EXPECTED = {
    "old_primary": 576,
    "old_stress": 160,
    "legacy": 288,
    "alternate": 96,
    "challenge": 160,
    "primary": 432,
    "small": 48,
    "large": 48,
}
SCOPES = {"historical": list(EXPECTED)[:5], "primary": ["primary"], "all": list(EXPECTED)}
BASE = ("b7s", "b7e", "b8m")
PROFILES = ("matched", "noise01", "noise05", "generated")


def inspect_new(r, ref, grids):
    qm_provenance.calculator(ref)
    x = np.asarray(r["x"])
    delta = abs(float(ref["electrons"]) - (sum(r["z"]) - r["net"]))
    if (
        x.shape != (len(r["z"]), 3)
        or not np.isfinite(x).all()
        or abs(x.mean(0)).max() > 1e-9
        or str(ref["version"]) != "2.15.1"
        or str(ref["panel_hash"]) != PANEL
        or bool(ref["iodine"]) != (53 in r["z"])
        or not delta < 1e-6
        or ref["dipole"].shape != (3,)
        or not np.isfinite([float(ref["energy"]), *ref["dipole"], float(ref["homo"])]).all()
        or int(ref["nao"]) <= 0
        or not float(ref["seconds"]) > 0
    ):
        raise ValueError("Unexpected QM metadata")
    for s in SCALES:
        p, y = grids[s], ref[s]
        if (
            p.shape != (len(y), 3)
            or y.shape != (len(y),)
            or not len(y)
            or not np.isfinite(p).all()
            or not np.isfinite(y).all()
        ):
            raise ValueError("Invalid ESP grid")
    return dict(
        positive_homo=bool(ref["homo"] > 0),
        homo=float(ref["homo"]),
        electron_error=delta,
        seconds=float(ref["seconds"]),
        newton=bool(ref["newton"]),
        points=sum(len(y) for y in grids.values()),
    )


def partition(name, group, r):
    if name == "fresh":
        return {"medium": "primary", "small": "small", "large": "large"}[r["band"].split("_")[0]]
    if name == "primary":
        return "old_" + group
    return group


def concentrations(block, methods):
    if not block:
        raise ValueError("Empty study group")
    ids = [r["group"] for r in block]
    if len(set(ids)) != len(ids):
        raise ValueError("Each group needs independent scaffolds")
    values = {m: np.array([r["scores"][m] for r in block]) for m in methods}
    if any(
        t.shape != (len(block), len(COLUMNS)) or not (np.isfinite(t).all() and (t >= 0).all())
        for t in values.values()
    ):
        raise ValueError("Invalid score")
    contrasts = {}
    for m in methods:
        if m not in PROFILES:
            continue
        for control in (
            ("b8m", "b7s", "b7e") if m in ("matched", "generated") else ("b8m", "matched")
        ):
            diff = (values[m] - values[control])[:, :2]
            interval = paired(diff, ids, replicates=4096)
            np.testing.assert_allclose(
                [interval["lower"], interval["upper"]],
                direct_interval(diff, ids),
                atol=1e-12,
                rtol=0,
            )
            interval["both"] = bool(max(interval["upper"]) < 0)
            interval["both_better"] = float(np.mean((diff < 0).all(axis=1)))
            contrasts[m + "-minus-" + control] = interval
    delta = {
        m: summarize(np.array([r["changes"][m] for r in block])) for m in methods if m in PROFILES
    }
    return dict(
        count=len(block),
        metrics={m: summarize(v) for m, v in values.items()},
        paired=contrasts,
        changes=delta,
    )


def summarize_frames(records, scope):
    if Counter(r["subset"] for r in records) != {k: EXPECTED[k] for k in SCOPES[scope]}:
        raise ValueError("Missing registered observations")
    groups = {}
    for k in SCOPES[scope]:
        selected = [r for r in records if r["subset"] == k]
        methods = (*BASE, "matched")
        if k in ("small", "large", "primary"):
            methods += ("noise01", "noise05")
            good = [r for r in selected if "generated" in r["scores"]]
            if good:
                groups[k + "/generated"] = concentrations(good, (*methods, "generated"))
            for charge in (-1, 0, 1):
                group = [r for r in selected if r["net"] == charge]
                groups[f"{k}/q={charge}"] = concentrations(group, methods)
            safe = [r for r in selected if not r["positive_homo"]]
            if safe:
                groups[k + "/homo_nonpositive"] = concentrations(safe, methods)
        if k == "legacy":
            common = {r["uid"] for r in records if r["subset"] == "alternate"}
            cohort = [r for r in selected if r["uid"] in common]
            if len(cohort) != 96:
                raise ValueError("Missing source conformers")
            groups["paired_source"] = concentrations(cohort, methods)
        groups[k] = concentrations(selected, methods)
    return groups


def verdict(groups):
    comparisons = dict(
        matched=("primary", "matched"),
        generated=("primary/generated", "generated"),
        transfer=("alternate", "matched"),
    )
    out = {}
    for name, (key, method) in comparisons.items():
        if key in groups:
            out[name] = groups[key]["paired"][method + "-minus-b8m"]["both"]
    return out


def rms(a, b):
    return float((a - b).square().mean().sqrt())


def one_frame(name, folder, r, key, x, store, charges, old, prior):
    path = folder / (key + ".npz")
    grids = {s: store[key + "_" + s] for s in SCALES}
    marker = digest(path)
    with np.load(path) as obj:
        ref = dict(obj)
    if name == "fresh":
        info = inspect_new(r, ref, grids)
    else:
        if marker != prior[key]["sha256"]:
            raise ValueError("Archived QM record changed")
        info = inspect_case(name, r, x, grids, ref)
    methods = {k: (q, None) for k, q in charges.items()}
    if any(
        (
            q.shape != (len(r["z"]),)
            or not torch.isfinite(q).all()
            or abs(float(q.sum()) - r["net"]) > 1e-10
        )
        for q in charges.values()
    ):
        raise ValueError("Invalid static table")
    # The alternate frame deliberately consumes the original matched tensor.
    scores, delta = verified_scores(x, methods, grids, ref, None)
    previous = 0.0
    if name != "fresh":
        previous = max(float(np.max(np.abs(np.subtract(scores[m], old[key][m])))) for m in BASE)
        if previous > 1e-9:
            raise ValueError("Control scores changed")
    changes = {
        k: [
            rms(q, charges["b8m"]),
            rms(q, charges["matched"]),
            float(abs(q - charges["b8m"]).max()),
        ]
        for k, q in charges.items()
        if k in PROFILES
    }
    return dict(
        key=key,
        uid=r["uid"],
        group=r["group"],
        net=r["net"],
        n=len(x),
        band=r["band"],
        scores=scores,
        changes=changes,
        numpy_error=delta,
        prior_error=previous,
        positive_homo=info.get("positive_homo"),
    ), dict(sha256=marker, **info)


@torch.inference_mode()
def run(root, route, challenge, scope):
    books = inputs(root, route, challenge)
    alternatives(root)
    folder = root / "analysis"
    ref = root / "prior/analysis"
    info = read(folder / "tables.json")
    frozen = read(folder / "frozen.json")
    if (
        info["model"] != frozen["source"]
        or info["alternative"] != ALTERNATIVES
        or info["panel"] != PANEL
        or info["records"] != 1712
        or max(info["errors"].values()) > 1e-10
    ):
        raise ValueError("Unverified static table")
    tables = load_weights(checked(folder / "tables.pt", info["tables"]), "cpu")
    original = read(checked(ref / "references.json", OLD_QM))["references"]
    previous = {
        r["key"]: r["scores"] for r in read(checked(ref / "molecular-records.json", OLD_SCORES))
    }
    cases = []
    references = {}
    for name, (location, rows) in books.items():
        with np.load(location / "points.npz") as grid:
            for subset, r, key, x in frames(name, rows):
                group = partition(name, subset, r)
                if group not in SCOPES[scope]:
                    continue
                if key in references:
                    raise ValueError("Duplicate frame")
                row, summary = one_frame(
                    name, location, r, key, x, grid, tables[r["uid"]], previous, original
                )
                row["subset"] = group
                cases.append(row)
                references[key] = summary
                if len(cases) % 100 == 0:
                    print("verified", len(cases), flush=True)
    if scope == "all":
        for earlier in ("historical", "primary"):
            file = folder / (earlier + "-records.json")
            if file.exists():
                old = {v["key"]: v for v in read(file)}
                if old != {r["key"]: r for r in cases if r["subset"] in SCOPES[earlier]}:
                    raise ValueError("Prior observation drift")
    groups = summarize_frames(cases, scope)
    prefix = "independent" if scope == "all" else scope
    single = folder / (prefix + "-records.json")
    ledger = folder / (prefix + "-references.json")
    save_json(cases, single)
    save_json(references, ledger)
    report = dict(
        scope=scope,
        model=info["model"],
        results=digest(single),
        references=digest(ledger),
        tables=info["tables"],
        methods=[*BASE, *PROFILES],
        columns=COLUMNS,
        frames=len(cases),
        uids=len({v["uid"] for v in cases}),
        correction_columns=("rms_to_graph_e", "rms_to_matched_e", "max_abs_to_graph_e"),
        groups=groups,
        verdict=verdict(groups),
        numpy_error=max(v["numpy_error"] for v in cases),
        prior_error=max(v["prior_error"] for v in cases),
        points=sum(v["points"] for v in references.values()),
        scores=sum(len(v["scores"]) * len(COLUMNS) for v in cases),
    )
    save_json(report, folder / (prefix + ".json"))
    for key in (
        "paired_source",
        "alternate",
        "primary",
        "primary/generated",
        "old_primary",
        "old_stress",
        "small",
        "large",
    ):
        if key not in groups:
            continue
        print(
            key, {k: np.round(v["mean"][:2], 5).tolist() for k, v in groups[key]["metrics"].items()}
        )
    print(
        report["verdict"],
        report["frames"],
        report["points"],
        report["numpy_error"],
        report["prior_error"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "route", "challenge"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--scope", choices=tuple(SCOPES), default="all")
    a = parser.parse_args()
    torch.set_num_threads(1)
    run(a.root, a.route, a.challenge, a.scope)
