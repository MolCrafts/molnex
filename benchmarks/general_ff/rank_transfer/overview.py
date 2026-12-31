"""Compare aggregate records only. The resulting HTML and CSV need no network or weights."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

HERE = Path(__file__).resolve().parent
STEM = "general-ff-68"
SIGNED = {
    "confirm": (
        "validation",
        "evaluation/results.json",
        "a4f59b0982219821ed182d88836c87260547a1b102af33f8e9e89ae424d484c8",
    ),
    "fig": (
        "public",
        "records/fig-results.json",
        "63934c604fa1e2458cf23a0c6d34eefeccc5e9eeb9b4d7922883aaeb2d38602d",
    ),
    "trimer": (
        "three",
        "records/results-60A.json",
        "485e7240e847e4319be8d5721881a0ac61791556f9fea8fd44bcf9fd0ba253e9",
    ),
    "des": (
        "transfer",
        "records/des-60A.json",
        "f444d831bdcfc108ca4db57c442cb7d320dde86f7f10a40ee8ee9fa4a3917e0a",
    ),
    "splinter": (
        "transfer",
        "records/splinter-60A.json",
        "3950eec54dbe9130dd816cbe5bd19a195976a75dbc7bfc7a86c64b27d78615bf",
    ),
    "atlas": (
        "transfer",
        "records/atlas-60A.json",
        "8fdd7bfdb1e1614626460abd579be95e6dd30934abe385dea10652197edc95d1",
    ),
    "heavy": (
        "transfer",
        "records/coverage-60A.json",
        "8877991fd36725b3c9a4e44f54cf6c9ce8ee7ee2eee381279bba03e55d342a55",
    ),
    "shell": (
        "diagnosis",
        "records/summary.json",
        "e2b6db50073157cd42b3fc58d0b794150c4aaea8a76f8f1f091ab472af317132",
    ),
}
DIMS = {
    "fig": (3771, 75512),
    "des": (211, 18927),
    "splinter": (8764, 1605726),
    "atlas": (1250, 9292),
    "heavy": (407, 2927),
}
NAMES = {
    "p60r2": "60A P2",
    "s60r2": "60A S2",
    "p30r0": "30A P0",
    "s30r0": "30A S0",
    "p30r2": "30A P2",
    "s30r2": "30A S2",
    "p30": "30A P0",
    "s30": "30A S0",
    "ff_total": "ByteFF-26",
    "pol_total": "ByteFF-Pol-25",
    "ff": "ByteFF-26",
    "pol": "ByteFF-Pol-25",
    "p27": "27A P0",
    "s27": "27A S0",
    "P60": "60A P2",
    "S60": "60A S2",
    "P0": "R1 P0",
    "P1": "R1 P1",
    "P2": "R1 P2",
    "zero": "零三体项",
    "s25": "25 S0",
    "p25": "25 P0",
    "s26": "26A S0",
    "p26": "26A P0",
    "se": "能量对照 S0",
    "pe": "能量对照 P0",
    "cp": "R1 单极穿透",
    "dipole": "R1 至偶极",
    "quad": "R1 至四极",
    "mono": "R1 单极穿透",
    "point": "有效点电荷",
    "mono_q": "物理单极点电荷",
    "cloud": "31B",
    "dipole_cloud": "至偶极并校正",
    "quad_mu": "四极 · 只校正偶极项",
    "quad_theta": "四极 · 只校正四极项",
    "quad_cloud": "四极 · 校正两项",
    "quad_continuous": "四极 · 连续外壳",
    "mono_continuous": "单极 · 连续外壳",
    "quad_full": "四极 · 全壳",
    "mono_full": "单极 · 全壳",
}
PRIMARY = {
    "fig": "p60r2-pol",
    "confirm": "p60r2-pol",
    "total": "p60r2-pol_total",
    "electrostatic": "quad-pol",
    "trimer": "P60-pol",
    "nonadditive": "P2-pol",
    "shell": "quad_cloud-quad",
}
LABELS = {
    "all": "全部",
    "common": "共同覆盖",
    "primary": "主组",
    "excluded": "缺失组 · 全部",
    "original": "仅原坐标",
    "attractive": "总能 ≤ 0",
    "weak": "0 < 总能 ≤ 10",
    "repulsive": "10 < 总能 ≤ 100",
    "above": "总能 > 100",
    "familiar": "两端熟悉",
    "novel": "至少一端新",
    "both_novel": "两端均新",
    "one_novel": "一端新",
    "mono": "单原子附加组",
    "lt2": "最近距离 < 2 Å",
    "ge2": "最近距离 ≥ 2 Å",
    "ion": "包含带电片段",
    "neutral": "中性",
    "opposite": "异号离子",
    "like": "同号离子",
    "phosphorus": "含 P",
    "sulfur": "含 S 且无 P",
    "no_ps": "无 P/S",
    "chon": "仅 H/C/N/O",
    "overlap": "重叠组",
    "unique": "剔除重复几何",
    "random": "随机构象",
    "opt_raw": "优化构象",
    "opt_perturb": "优化后扰动",
    "matched": "matched 子组",
    "bromine": "含 Br 无 I",
    "iodine": "含 I 无 Br",
    "both": "同时含 Br 和 I",
    "seen_0": "两端均未见",
    "seen_1": "一端已见",
    "seen_2": "两端均已见",
    "species_P": "含 P",
    "species_S": "含 S 且无 P",
    "species_halogen": "含卤素且无 P/S",
    "species_light": "其余轻元素",
    "near": "近层",
    "mid": "中层",
    "middle": "中层",
    "far": "远层",
    "halogen": "卤素组",
    "P": "含 P 组",
    "S": "含 S 组",
    "light": "轻元素组",
}
DIMER = "每对等权"
TRIMER = "三聚体等权"
ENERGY = "kcal/mol"
FORCE = "kcal/(mol·Å)"


def expect(ok, message):
    if not ok:
        raise ValueError(message)


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def load(a):
    docs = {}
    for k, (root, path, stamp) in SIGNED.items():
        raw = (getattr(a, root) / path).read_bytes()
        expect(digest(raw) == stamp, "Unexpected source " + k)
        docs[k] = json.loads(raw)
    expect(docs["heavy"]["prior"] == SIGNED["atlas"][2], "Unmatched coverage")
    return docs


def label(k):
    if k.startswith("common_"):
        return "共同 · " + label(k[7:])
    if k == "D1200" or ("x" in k and k[-1].isdigit()):
        return k.replace("x", "×")
    return LABELS[k]


def band(row, j):
    return [row["lower"][j], row["upper"][j]]


def contrast(raw, field, j):
    res = dict(d=raw[field][j], better=raw["better"][j], ci={})
    for n, lbl in (
        ("pairs", "分子对"),
        ("endpoints", "单体"),
        ("monomers", "单体"),
        ("fragments", "片段"),
    ):
        if n in raw:
            res["ci"][lbl] = band(raw[n], j)
    return res


def entry(text, units, frames, metrics, pairs, kind):
    if not pairs and kind in ("total", "electrostatic"):
        # For strata without resampling report only simple differences.
        left, right = (
            ("p60r2", ("pol_total", "p30r2", "p30", "s60r2", "ff_total"))
            if kind == "total"
            else ("quad", ("pol", "cp", "dipole", "cloud", "ff", "point", "mono_q"))
        )
        pairs = {
            left + "-" + k: dict(d=metrics[left]["v"] - metrics[k]["v"], better=None, ci={})
            for k in right
            if k in metrics
        }
    expect(0 < units <= frames and bool(pairs), "Missing coverage")
    expect(
        all(k in NAMES for k in metrics) and len({NAMES[k] for k in metrics}) == len(metrics),
        "Unknown or repeated model",
    )
    for m in metrics.values():
        expect(
            m["v"] >= 0
            and m["max"] + 1e-10 >= m["v"]
            and (m.get("b") is None or abs(m["b"]) <= m["v"] + 1e-9),
            "Invalid MAE, maximum or bias",
        )
    for key, value in pairs.items():
        left, right = key.split("-")
        diff = metrics[left]["v"] - metrics[right]["v"]
        expect(
            (value["better"] is None or 0 <= value["better"] <= 1)
            and math.isclose(diff, value["d"], abs_tol=1e-9),
            "Broken comparison " + key,
        )
        for lo, hi in value["ci"].values():
            expect(lo <= hi and math.isfinite(lo + hi), "Invalid uncertainty")
    default = PRIMARY[kind]
    if default not in pairs:
        default = next(k for k in pairs if k in ("p60r2-p30r2", "quad-cp"))
    return dict(name=text, n=units, rows=frames, metrics=metrics, contrasts=pairs, default=default)


def frame(title, status, kind, groups, first, *, unit=ENERGY, weight=DIMER):
    expect(first in groups and all(g["contrasts"] for g in groups.values()), "Missing initial view")
    return dict(
        title=title, status=status, kind=kind, groups=groups, first=first, unit=unit, weight=weight
    )


def validation(s, j):
    out = {}
    for g, table in s["tables"].items():
        for layer, r in table.items():
            title = label(g) + (" · " + label(layer) if layer != "all" else " · 三层")
            metrics = {
                k: dict(v=m["mean"][j], b=None if j else m["bias"], max=m["maximum"][j])
                for k, m in r["metrics"].items()
            }
            pairs = {k: contrast(v, "mean", j) for k, v in r["contrasts"].items()}
            out[g + "_" + layer] = entry(title, r["pairs"], r["frames"], metrics, pairs, "confirm")
    main = out["all_all"]
    expect(
        (main["n"], main["rows"]) == (512, 1536)
        and len(out) == 32
        and s["order"] == ["energy", "force"],
        "Wrong validation",
    )
    return frame(
        "独立分子对 · " + ("合力" if j else "总能"),
        "59 独立确认",
        "confirm",
        out,
        "all_all",
        unit=FORCE if j else ENERGY,
    )


def historical(name, data, kind):
    first = "excluded" if name == "heavy" else "common"
    out = {}
    for g, r in data.items():
        metrics = {
            k: dict(v=m["pair_mae"], b=m["pair_bias"], max=m["maximum"])
            for k, m in r["metrics"].items()
        }
        pairs = {k: contrast(v, "delta", 0) for k, v in r["paired"].items()}
        out[g] = entry(label(g), r["pairs"], r["rows"], metrics, pairs, kind)
    expect((out[first]["n"], out[first]["rows"]) == DIMS[name], "Wrong common panel")
    title = {
        "fig": "FIG",
        "des": "DES",
        "splinter": "SPLINTER",
        "atlas": "NCIAtlas",
        "heavy": "NCIAtlas 缺失组",
    }[name]
    tail = "静电" if kind == "electrostatic" else "总能"
    status = "62 公开回顾" if name == "fig" else "68 迁移回顾"
    return frame(title + " · " + tail, status, kind, out, first)


def trimers(groups, key):
    title = {"nonadditive": "三体项", "total": "总能", "two_body_sum": "二体和"}[key]
    kind = "nonadditive" if key == "nonadditive" else "trimer"
    out = {}
    for g, r in groups.items():
        expect(
            r["n"] == (69 if g == "all" else 67) and r["crystals"] == 23, "Invalid crystal roster"
        )
        metrics = {
            k: dict(v=m["mae"], b=m["bias"], max=m["maximum"]) for k, m in r["scores"].items()
        }
        pairs = {
            k: dict(d=v["mean"][0], better=v["better"] / r["n"], ci={"晶体": band(v, 0)})
            for k, v in r["contrasts"].items()
        }
        out[g] = entry(label(g), r["n"], r["n"], metrics, pairs, kind)
    return frame("3B-69 · " + title, "67 固定构型回顾", kind, out, "all", weight=TRIMER)


def shell(groups, key):
    title = {"medium": "中型分子", "organic": "原有机组", "des": "DES"}[key]
    out = {}
    for g, r in groups.items():
        metrics = {
            k: dict(v=m["mae"], b=m["bias"], max=m["maximum"]) for k, m in r["scores"].items()
        }
        pairs = {
            k: dict(d=v["delta"], better=v["better"], ci={"分子对": v["ci"]})
            for k, v in r["contrasts"].items()
        }
        out[g] = entry(label(g), r["pairs"], r["frames"], metrics, pairs, "shell")
    return frame("电荷穿透 · " + title, "73 仅开发诊断", "shell", out, "all")


def normalize(docs):
    out = {"fig": historical("fig", {"common": docs["fig"]}, "fig")}
    out["energy"] = validation(docs["confirm"], 0)
    out["force"] = validation(docs["confirm"], 1)
    for name in ("des", "splinter", "atlas"):
        out[name] = historical(name, docs[name]["total"], "total")
    out["heavy"] = historical("heavy", docs["heavy"]["results"], "total")
    for name in ("des", "splinter"):
        out[name + "_es"] = historical(name, docs[name]["electrostatic"], "electrostatic")
    for k in ("nonadditive", "two_body_sum", "total"):
        out["tri_" + k] = trimers(docs["trimer"]["scores"][k], k)
    for k in ("medium", "organic", "des"):
        out["shell_" + k] = shell(docs["shell"]["panels"][k], k)
    full = out["atlas"]["groups"]
    missing = out["heavy"]["groups"]
    for field in ("n", "rows"):
        expect(
            full["primary"][field]
            == full["common"][field] + missing["excluded"][field]
            == sum(missing[g][field] for g in ("bromine", "iodine", "both"))
            + full["common"][field],
            "Incomplete missing coverage",
        )
    for m, s in full["primary"]["metrics"].items():
        expected = (
            sum(v["n"] * v["metrics"][m]["v"] for v in (full["common"], missing["excluded"]))
            / full["primary"]["n"]
        )
        expect(math.isclose(s["v"], expected, abs_tol=1e-10), "Wrong partition weights")
    paper = docs["fig"]["paper"]
    expect(
        docs["fig"]["paper_rows"] == 74902
        and math.isclose(
            paper["p60r2"]["pooled_mae"] - paper["pol"]["pooled_mae"],
            paper["p60r2"]["vs_pol"]["delta"],
            abs_tol=1e-9,
        ),
        "FIG definition",
    )
    return dict(panels=out, names=NAMES, paper=paper, limit=docs["fig"]["paper_rows"])


def dumps(x):
    return json.dumps(x, allow_nan=False, ensure_ascii=False, separators=(",", ":"))


def tables(dest, data):
    group = ["panel", "group", "title", "selection", "weighting", "unit", "count", "frames"]
    m_header = ["model", "name", "error", "signed_bias", "maximum"]
    p_header = ["left", "right", "delta", "fraction_better", "resampling", "lower", "upper"]
    count = rows = tests = 0
    with (
        (dest / "errors.csv").open("x", encoding="utf-8-sig", newline="") as a,
        (dest / "comparisons.csv").open("x", encoding="utf-8-sig", newline="") as b,
    ):
        w, z = csv.writer(a), csv.writer(b)
        w.writerow(group + m_header)
        z.writerow(group + p_header)
        for name, section in data["panels"].items():
            for key, r in section["groups"].items():
                count += 1
                head = [
                    name,
                    key,
                    section["title"],
                    r["name"],
                    section["weight"],
                    section["unit"],
                    r["n"],
                    r["rows"],
                ]
                for m, values in r["metrics"].items():
                    w.writerow(
                        [*head, m, data["names"][m], values["v"], values.get("b"), values["max"]]
                    )
                    rows += 1
                for contrast, v in r["contrasts"].items():
                    tests += 1
                    for c, (lo, hi) in (v["ci"] or {"": (None, None)}).items():
                        z.writerow([*head, *contrast.split("-"), v["d"], v["better"], c, lo, hi])
    return dict(slices=count, estimates=rows, comparisons=tests)


def build(a):
    data = normalize(load(a))
    dest = a.dest
    dest.mkdir()
    counts = tables(dest, data)
    docs = ("overview.py", "overview.js", "overview.html.in", "GUIDE.md")
    info = dict(
        inputs=SIGNED,
        counts=counts,
        readout="60A",
        source={k: digest((HERE / k).read_bytes()) for k in docs},
    )
    (dest / "sources.json").write_text(dumps(info) + "\n", encoding="utf-8")
    data["counts"] = counts
    text = dumps(data)
    (dest / "scores.json").write_text(text + "\n", encoding="utf-8")
    markup = (HERE / "overview.html.in").read_text(encoding="utf-8")
    script = (HERE / "overview.js").read_text(encoding="utf-8")
    expect(
        markup.count("__DATA__") == 1
        and markup.count("__SCRIPT__") == 1
        and "</script" not in script,
        "Unsafe template",
    )
    html = markup.replace("__SCRIPT__", script).replace("__DATA__", text.replace("<", "\\u003c"))
    (dest / (STEM + ".html")).write_text(html, encoding="utf-8")
    (dest / "README.md").write_bytes((HERE / "GUIDE.md").read_bytes())
    hashes = "".join(f"{digest(p.read_bytes())}  {p.name}\n" for p in sorted(dest.iterdir()))
    (dest / "SHA256SUMS").write_text(hashes)
    out = dest.parent / (STEM + ".zip")
    with ZipFile(out, "x") as z:
        for p in sorted(dest.iterdir()):
            z.writestr(
                ZipInfo(p.name, (2026, 12, 14, 19, 0, 0)),
                p.read_bytes(),
                compress_type=ZIP_DEFLATED,
                compresslevel=9,
            )
    with ZipFile(out, "r") as z:
        expect(
            z.testzip() is None and all(z.read(p.name) == p.read_bytes() for p in dest.iterdir()),
            "Archive verification failed",
        )
    print(counts, digest(out.read_bytes()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in "validation public three transfer diagnosis dest".split():
        p.add_argument(k, type=Path)
    build(p.parse_args())
