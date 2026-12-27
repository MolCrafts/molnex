"""Publish an offline explorer, complete signed contrasts and pointwise errors."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import molpy as mp
import numpy as np

from nonbonded.identity import digest, explicit, read, save
from rank_validation import comparison, metrics, panel

ROOT = Path(__file__).resolve().parent
NAMES = {
    "p60r2": "60A P2",
    "s60r2": "60A S2",
    "p30r0": "30A P0",
    "s30r0": "30A S0",
    "p30r2": "30A P2",
    "s30r2": "30A S2",
    "ff": "ByteFF-26",
    "pol": "ByteFF-Pol-25",
}
GROUPS = {
    "all": "全部分子对",
    "seen_0": "两端均未见",
    "seen_1": "一端已见",
    "seen_2": "两端均已见",
    "species_P": "含 P",
    "species_S": "含 S · 无 P",
    "species_halogen": "含卤素 · 无 P/S",
    "species_light": "其余轻元素",
}
LAYERS = {"all": "三档合计", "near": "近层", "mid": "中层", "far": "远层"}


def smiles(s):
    mol = explicit(s)
    mol.clear_atom_property("atom_map")
    return mp.io.smiles.write_smiles(
        mp.perceive.remove_hydrogens(mol),
        canonical=True,
        hydrogens="organic_subset",
        include_stereo=True,
    )


def frames(folder, v, rows):
    errors = metrics.errors(v)
    details = []
    path = folder / "frames.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "pair",
                "key",
                "left",
                "right",
                "smiles_a",
                "smiles_b",
                "seen",
                "category",
                "layer",
                "nearest_A",
                "E_ref",
                "Fx_ref",
                "Fy_ref",
                "Fz_ref",
                *[
                    f"{NAMES[k]}_{m}"
                    for k in NAMES
                    for m in ("E", "Fx", "Fy", "Fz", "abs_E_error", "norm_F_error")
                ],
            ]
        )
        for i, r in enumerate(rows):
            a, b = map(smiles, r["molecules"])
            details.append(
                dict(
                    key=r["key"],
                    a=a,
                    b=b,
                    seen=r["seen"],
                    category=r["category"],
                    expected=v["energy"][i].tolist(),
                    nearest=r["nearest"].tolist(),
                    errors={k: errors[k][i].tolist() for k in NAMES},
                )
            )
            for j, layer in enumerate(("near", "mid", "far")):
                writer.writerow(
                    [
                        r["pair"],
                        r["key"],
                        r["left"],
                        r["right"],
                        a,
                        b,
                        r["seen"],
                        r["category"],
                        layer,
                        r["nearest"][j],
                        v["energy"][i, j],
                        *v["force"][i, j],
                        *[
                            x
                            for k in NAMES
                            for x in (v[k][i, j], *v["f_" + k][i, j], *errors[k][i, j])
                        ],
                    ]
                )
    return details


def summary(folder, scores):
    with (
        (folder / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as a,
        (folder / "contrasts.csv").open("w", encoding="utf-8-sig", newline="") as b,
    ):
        out, ci = csv.writer(a), csv.writer(b)
        out.writerow(
            [
                "group",
                "layer",
                "pairs",
                "frames",
                "unique_monomers",
                "model",
                "metric",
                "mean",
                "pair_rmse",
                "median",
                "p95",
                "max",
            ]
        )
        ci.writerow(
            [
                "group",
                "layer",
                "pairs",
                "candidate",
                "reference",
                "metric",
                "delta",
                "better_fraction",
                "bootstrap",
                "lower95",
                "upper95",
            ]
        )
        for g in GROUPS:
            for layer in LAYERS:
                t = scores["tables"][g][layer]
                for j, m in enumerate(scores["order"]):
                    for k, name in NAMES.items():
                        v = t["metrics"][k]
                        out.writerow(
                            [
                                g,
                                layer,
                                t["pairs"],
                                t["frames"],
                                t["unique"],
                                name,
                                m,
                                *[
                                    v[s][j]
                                    for s in ("mean", "pair_rmse", "median", "p95", "maximum")
                                ],
                            ]
                        )
                    for c in t["contrasts"].values():
                        for method in ("pairs", "endpoints"):
                            if method in c:
                                ci.writerow(
                                    [
                                        g,
                                        layer,
                                        t["pairs"],
                                        NAMES[c["left"]],
                                        NAMES[c["right"]],
                                        m,
                                        c["mean"][j],
                                        c["better"][j],
                                        method,
                                        c[method]["lower"][j],
                                        c[method]["upper"][j],
                                    ]
                                )


def output(dest, v, rows, scores, source, *, mock=False):
    dest.mkdir()
    info = dict(
        title="静电与短程表的独立对照",
        names=NAMES,
        groups=GROUPS,
        layers=LAYERS,
        tables=scores["tables"],
        preferred=scores["preferred"],
        source=source,
        fixture=mock,
        frames=frames(dest, v, rows),
    )
    summary(dest, scores)
    raw = json.dumps(info, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    html = (
        (ROOT / "dashboard.html.in")
        .read_text()
        .replace("__SCRIPT__", (ROOT / "dashboard.js").read_text())
        .replace("__DATA__", raw)
    )
    stem = "general-ff-59"
    (dest / (stem + ".html")).write_text(html)
    if not mock:
        save(dest / "results.json", scores)
        save(dest / "sources.json", source)
        (dest / "README.md").write_text((ROOT / "READER.md").read_text())
        files = sorted(p.name for p in dest.iterdir() if p.is_file())
        (dest / "SHA256SUMS").write_text("".join(f"{digest(dest / k)}  {k}\n" for k in files))
        with ZipFile(dest / (stem + ".zip"), "x", ZIP_DEFLATED) as z:
            for k in (*files, "SHA256SUMS"):
                z.write(dest / k, k)
    print(digest(dest / (stem + ".html")))


def build(root, dest, *, stamp=None, mock=False):
    rows = panel.pairs(root)
    if mock:
        if stamp:
            raise ValueError("Mock mode takes no score input")
        rng = np.random.default_rng(137)
        v = {"energy": rng.normal(size=(512, 3)), "force": rng.normal(size=(512, 3, 3))}
        for j, k in enumerate(NAMES):
            scale = (j + 1) * np.asarray([12.0, 1.0, 0.1]) * (30.0 if k == "ff" else 1.0)
            v[k] = v["energy"] + rng.normal(size=(512, 3)) * scale
            v["f_" + k] = v["force"] + rng.normal(size=(512, 3, 3)) * scale[None, :, None]
        return output(dest, v, rows, metrics.score(v, rows), {}, mock=True)
    if not stamp or len(stamp) != 64:
        raise ValueError("An audited score digest is required")
    scores = read(root / "evaluation/results.json", stamp)
    lock = read(root / "evidence/locked.json", scores["lock"])
    path = root / "evaluation/all.npz"
    if digest(path) != scores["arrays"] or lock["program"] != comparison.signature():
        raise ValueError("Changed results or protocol")
    with np.load(path, allow_pickle=False) as z:
        v = dict(z)
    np.testing.assert_array_equal(v["keys"], [r["key"] for r in rows])
    expected = metrics.score(v, rows)
    if any(scores[k] != x for k, x in expected.items()):
        raise ValueError("Analytical or sampling discrepancy")
    output(dest, v, rows, scores, dict(**lock, results=stamp))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    x = p.add_mutually_exclusive_group(required=True)
    x.add_argument("--stamp")
    x.add_argument("--mock", action="store_true")
    build(**vars(p.parse_args()))
