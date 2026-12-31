"""Assemble auditable, offline comparisons without reselecting test cases or models."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import statistics
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXPECTED = {
    "RC/evaluation/organic-results.json": (
        "19209c4fd1c9843bba3bb521ffdaf935b3137a4dacd21b01bc296b375aa41ae9"
    ),
    "RC/evaluation/shef-results.json": (
        "ca4691d3b391e809eb17314f25c969e92ea3475fc16eaa15ab23b4882743aec8"
    ),
    "RC/retrospective/fig-results.json": (
        "ef8c31cad9aefcd8c5d8beb697867c1cefa4573fd431c76b88922a79ba141d5b"
    ),
    "RC/retrospective/des-results.json": (
        "faf6e7ec801f2cc1ffc84218bc0dc29f5966c66c5928a0b403c2d70da8d0a774"
    ),
    "RC/retrospective/splinter-results.json": (
        "fe61457fd62542c82fd85a85b0216ba0375515e6a12312b7b2c8d9b99707407c"
    ),
    "RC/retrospective/atlas-results.json": (
        "0293ddd76ba68c5b67e38821c56abd8de55c1cf9bdd9fc147e9e222d54561d1c"
    ),
    "R9/evaluation/A-results.json": (
        "46a302cf8b976497e4987f9bbc78495d77b83ff7d37574ba4989cd93f14bb3f0"
    ),
    "R9/evaluation/B-results.json": (
        "c1de995f5e7416e5e937eb3a4f21dfc5409119010068f677df329512c9505e57"
    ),
    "R9/evaluation/X-results.json": (
        "905efe672a3206eec005cc232dd2108b7443dcc241e9cb46d6a1128e4e7c46bf"
    ),
    "R35/evaluation/three.json": (
        "e35f352ae29a1e23bb0846072a0ad18e1c7478201d6808e0820d87e63c0936e3"
    ),
    "R35/evaluation/reconstructed.json": (
        "dc2a198f014c944246239e154f2d4b9b731e95122d685042e557d7f8659a212e"
    ),
    "R46/records/full1.csv": ("00286c3a7b9684329946da0968250ead78209ed7b7b241da6d8634df56e9a863"),
}
ENERGY = "二体总能"
FORCE = "片段合力"
ES = "永久静电"
MULTI = "三体"
LR = "解离曲线"
TRANSFER = "afae607219addfe8bc8f69e8436555b1e03e302f0b5d2253598b20a2903564a9"
RANKS = {
    f"{mode}{readout}r{rank}": f"{readout}A {mode.upper()}{rank}"
    for readout in ("27", "30")
    for mode in ("s", "p")
    for rank in range(3)
}
MODELS = {
    **RANKS,
    "s25": "25 S",
    "p25": "25 P",
    "s26": "26A S",
    "p26": "26A P",
    "s27": "27A S",
    "p27": "27A P",
    "s30": "30A S",
    "p30": "30A P",
    "pe": "30A P · 只拟合能量",
    "se": "30A S · 只拟合能量",
    "ff": "ByteFF-26",
    "pol": "ByteFF-Pol-25",
    "point": "R1 有效点电荷",
    "mono": "R1 物理单极",
    "cp": "R1 单极与穿透",
    "cloud": "31B 单极与穿透",
    "p1": "27A P · 至偶极",
    "p2": "27A P · 至四极",
    "s1": "27A S · 至偶极",
    "s2": "27A S · 至四极",
    "zero": "纯二体基线",
    "direct": "直接诱导",
    "p": "互诱导",
}
ALIASES = {"ff_q": "ff", "ELEC": "pol", "pol_total": "pol", "ff_total": "ff", "mono_q": "mono"}


def checked(folders):
    sources = {}
    for key, expected in EXPECTED.items():
        tag, rel = key.split("/", 1)
        raw = (folders[tag] / rel).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"Version mismatch for {key}")
        sources[Path(rel).stem.removesuffix("-results")] = (
            list(csv.DictReader(io.StringIO(raw.decode())))
            if rel.endswith(".csv")
            else json.loads(raw)
        )
    if folders.get("transfer") is not None:
        raw = folders["transfer"].read_bytes()
        if hashlib.sha256(raw).hexdigest() != TRANSFER:
            raise ValueError("Changed native rank results")
        rec = json.loads(raw)
        if rec["replicates"] != 4096 or rec["repeat"]["n"] != 926 or rec["seed"] != 137:
            raise ValueError("Incomplete transfer audit")
        sources["transfer"] = rec["results"]
    return sources


def series(item, *, trimer=False):
    models = {}
    for key, m in item["metrics"].items():
        alias = ALIASES.get(key, key)
        if alias not in MODELS:
            continue
        if alias in models:
            raise ValueError(f"Repeated name {alias}")
        fields = ("mae", "rmse") if trimer else ("pair_mae", "mean_pair_rmse")
        scores = [m[f] for f in fields]
        if not all(math.isfinite(x) and x >= 0 for x in scores):
            raise ValueError("Missing or invalid score")
        models[alias] = scores
    intervals = []
    for name, c in item["comparisons" if trimer else "paired"].items():
        a, b = (ALIASES.get(v, v) for v in name.split("_minus_" if trimer else "-"))
        if a not in models or b not in models:
            continue
        change = c["change" if trimer else "delta"]
        if not all(
            math.isclose(x - y, z, rel_tol=1e-8, abs_tol=1e-8)
            for x, y, z in zip(models[a], models[b], change, strict=True)
        ):
            raise ValueError(f"Point estimate does not match {name}")
        ranges = (
            {"晶体": c["intervals"]}
            if trimer
            else {
                label: list(zip(c[k]["lower"], c[k]["upper"], strict=True))
                for k, label in (
                    ("pairs", "分子对"),
                    ("fragments", "两端片段"),
                    ("monomers", "单体"),
                )
                if k in c
            }
        )
        for limits in ranges.values():
            if len(limits) != 2 or any(
                not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi) for lo, hi in limits
            ):
                raise ValueError("Invalid confidence interval")
        intervals.append(dict(a=a, b=b, ci=ranges))
    if trimer:
        return dict(models=models, intervals=intervals, n=item["n"], frames=item["n"])
    return dict(models=models, intervals=intervals, n=item["pairs"], frames=item["rows"])


def verify_rank(values, rows, common):
    pts = [r for r in rows if not common or r["pol"]]
    if len(pts) != values["n"] or values["n"] != values["frames"]:
        raise ValueError("SHEF identity count mismatch")
    for name, key in [
        ("p27", "p0"),
        ("s27", "s0"),
        ("ff", "ff"),
        ("pol", "pol"),
        *[(k, k) for k in ("p1", "p2", "s1", "s2")],
    ]:
        if common or name != "pol":
            mae = statistics.mean(abs(float(r[key]) - float(r["total"])) for r in pts)
            # With one structure per pair the mean over pair RMSEs is also the MAE.
            if name in values["models"]:
                if abs(mae - values["models"][name][0]) > 2e-5:
                    raise ValueError(f"Inconsistent native/reference alignment for {key}")
            else:
                values["models"][name] = [mae, mae]


def assemble(src):
    studies = []

    def add(group, title, scope, role, note, item, choose, *, trimer=False, rank=False):
        values = series(item, trimer=trimer)
        if rank:
            verify_rank(values, src["full1"], scope == "共同域")
        a, b = choose.split("-")
        if not {a, b} <= values["models"].keys():
            raise ValueError(f"Missing primary comparison {title} {scope} {choose}")
        studies.append(
            dict(
                group=group,
                title=title,
                scope=scope,
                role=role,
                note=note,
                unit="kcal/(mol·Å)" if group == FORCE else "kcal/mol",
                default=[a, b],
                **values,
            )
        )

    organic = src["organic"]
    if organic["seen"] != {"0": 17, "1": 239, "2": 256}:
        raise ValueError("Unrecognized split")
    for group, field, choose, note in [
        (
            FORCE,
            "force",
            "p30-p27",
            "取两端原子合力之差的一半。误差按三维向量模计，不能推断逐原子力。",
        ),
        (
            ENERGY,
            "energy",
            "p27-pol",
            "固定构象的复合体能量扣除两个单体能量。压缩帧对排斥项非常敏感。",
        ),
        (
            ES,
            "electrostatic",
            "cloud-cp",
            "参考为孤立片段密度的库仑相互作用能。31B 单独评估，未与 30A 短程项混用。",
        ),
    ]:
        for k, scope in [
            ("all", "全部"),
            ("inner", "近层"),
            ("middle", "中层"),
            ("outer", "外层"),
            ("seen_0", "两端均未见"),
            ("seen_1", "一端已见"),
            ("seen_2", "两端已见"),
            ("category_P", "含 P"),
            ("category_S", "其余含 S"),
            ("category_halogen", "其余含卤素"),
            ("category_light", "其余"),
        ]:
            extra = (
                "三档的最小跨分子距离与范德华半径和之比分别在 "
                "[0.59, 0.74)、[0.80, 0.96)、[1.00, 1.24)。"
                if k in ("inner", "middle", "outer")
                else "拟合时未见这些无序组合。按实际单体重合分层，只有 17 对的两端均未见。"
            )
            add(
                group,
                "自建有机小分子",
                scope,
                "独立确认" if k == "all" else "确认分层",
                note + extra,
                organic["results"][k][field],
                choose,
            )
            if "transfer" in src and field in ("energy", "force"):
                native = src["transfer"][field][k]
                previous = organic["results"][k][field]
                if (
                    set(native["metrics"]) != set(RANKS) | {"ff", "pol"}
                    or any(native[z] != previous[z] for z in ("pairs", "rows"))
                    or any(
                        not math.isclose(
                            native["metrics"][key][metric],
                            previous["metrics"][key][metric],
                            abs_tol=1e-8,
                        )
                        for key in ("ff", "pol")
                        for metric in ("pair_mae", "mean_pair_rmse")
                    )
                ):
                    raise ValueError(("Unmatched native panel", k, field))
                add(
                    group,
                    "原生开关 · 12 档",
                    scope,
                    "事后复核",
                    "同一批分子对，12 套原生 LAMMPS 参数。0 只含单极，1 加偶极，2 再加四极。"
                    "每套都保留穿透及配套短程项。未对各阶重拟合。" + note + extra,
                    native,
                    "p30r2-p30r0",
                )
    fig = src["fig"]
    sections = [
        ("primary", "全部"),
        ("paper", "E ≤ 100"),
        ("attractive", "E ≤ 0"),
        ("weak", "0 < E ≤ 10"),
        ("repulsive", "10 < E ≤ 100"),
        ("above", "E > 100"),
    ]
    for k, label in sections:
        add(
            ENERGY,
            "公开验证组",
            label,
            "回顾",
            "E 是参考相互作用能，单位 kcal/mol。"
            "每个分层中重新对分子对等权，不能把这些 MAE 直接相加。",
            fig["total"][k],
            "p27-pol",
        )
    for dataset, title in [("des", "DES"), ("atlas", "NCIAtlas"), ("splinter", "SPLINTER")]:
        for kind, field in [(ENERGY, "total"), (ES, "electrostatic")]:
            if not src[dataset][field]:
                continue
            for key, scope in [("common", "共同域"), ("primary", "主组")]:
                note = (
                    "保留各模型都支持的分子对。"
                    if key == "common"
                    else "保留主组。ByteFF-Pol-25 无法覆盖全部分子对。"
                )
                note += (
                    "同一组 SAPT 静电参考。分量定义存在差别，不能用这项误差替代总能。"
                    if kind == ES
                    else "此处沿用 26 的测试分组。对 27A、30A 仅作回顾。"
                )
                add(
                    kind,
                    title,
                    scope,
                    "回顾",
                    note,
                    src[dataset][field][key],
                    ("cloud-cp" if kind == ES else ("p27-pol" if key == "common" else "p27-p26")),
                )
    for key, scope in [("all", "全部"), ("common", "共同域")]:
        add(
            ENERGY,
            "SHEF1552",
            scope,
            "确认及后续诊断",
            "反平衡校正的耦合簇参考，每对一个构型。"
            "27A 电荷阶与 25 P 是原确认比较，偶极和四极为后续原生单点。共同域不含 Br、I。",
            src["shef"]["results"][key]["energy"],
            "p27-p25" if key == "all" else "p2-pol",
            rank=True,
        )
    for key in "ABX":
        if src[key]["reference_force_valid"] or src[key]["pol_pairs"] != 1:
            raise ValueError("Check MolLR coverage and force provenance")
        add(
            LR,
            "MolLR25",
            key,
            "预留分组" if key != "X" else "交叉组",
            "最近跨分子原子距在 [2, 6) Å。"
            "以各自解离曲线最远帧为零点。原始力未通过检查，已剔除力结论。每组极化版仅覆盖一对。",
            src[key]["results"]["primary"]["main"]["energy"],
            "p27-ff" if key == "A" else "p30-p27",
        )
    add(
        MULTI,
        "3B-69",
        "三体非加性",
        "独立对照",
        "每个三聚体等权。三体非加性能在纯二体模型中为零。区间按 23 个晶体配对重采样。",
        src["three"]["all"],
        "p-pol",
        trimer=True,
    )
    for field, title in [("total", "总相互作用能"), ("two_body_sum", "二体能之和")]:
        add(
            MULTI,
            "3B-69",
            title,
            "回顾",
            "从二体和与非加性参考重建。"
            "69 个三聚体按 23 个晶体重采样，整体得分和非加性改善需分开看。",
            src["reconstructed"]["scores"][field]["all"],
            "p30-p27",
            trimer=True,
        )
    parts = []
    for k, desc in sections[2:]:
        a = fig["components"]["p27"][k]
        parts.append(dict(name=desc, n=a["rows"], value=a["contribution"]))
    models = fig["total"]["primary"]["metrics"]
    if not math.isclose(
        sum(p["value"] for p in parts),
        models["p27"]["pair_mae"] - models["pol_total"]["pair_mae"],
        abs_tol=1e-10,
    ):
        raise ValueError("Decomposition did not close")
    hashes = dict(EXPECTED)
    if "transfer" in src:
        hashes["R56/evidence/results.json"] = TRANSFER
    return dict(
        studies=studies, parts=parts, names=MODELS, sha256=hashes, versions=organic["versions"]
    )


def write_csv(path, header, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def package(data, out):
    out.mkdir(parents=True, exist_ok=False)
    prefix = "general-ff-comparison"
    raw = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    (out / (prefix + ".json")).write_text(raw + "\n", encoding="utf8")
    page = (ROOT / "comparison.html.in").read_text()
    for field, value in [
        ("style", (ROOT / "comparison.css").read_text()),
        ("script", (ROOT / "comparison.js").read_text()),
        ("data", raw.replace("<", "\\u003c")),
    ]:
        if page.count("@@" + field + "@@") != 1:
            raise ValueError("Invalid page template")
        page = page.replace("@@" + field + "@@", value)
    (out / (prefix + ".html")).write_text(page)
    metrics = []
    intervals = []
    for s in data["studies"]:
        base = [s[k] for k in ["group", "title", "scope", "role", "n", "frames", "unit"]]
        metrics.extend([*base, k, data["names"][k], *m, s["note"]] for k, m in s["models"].items())
        for comparison in s["intervals"]:
            a, b = comparison["a"], comparison["b"]
            for method, limits in comparison["ci"].items():
                for j, (lo, hi) in enumerate(limits):
                    intervals.append(
                        [
                            *base,
                            a,
                            b,
                            method,
                            "RMSE" if j else "MAE",
                            s["models"][a][j] - s["models"][b][j],
                            lo,
                            hi,
                        ]
                    )
    header = ["目标", "面板", "范围", "用途", "体系数", "构型数", "单位"]
    write_csv(out / (prefix + ".csv"), [*header, "分支", "模型", "MAE", "RMSE", "说明"], metrics)
    write_csv(
        out / "intervals.csv",
        [*header, "A", "B", "重采样单位", "指标", "A−B", "95%下界", "95%上界"],
        intervals,
    )
    write_csv(
        out / "components.csv",
        ["参考能量带", "构型数", "27A P 减 ByteFF-Pol-25 的 MAE 贡献"],
        (list(p.values()) for p in data["parts"]),
    )
    files = sorted(out.iterdir())
    manifest = out / "SHA256SUMS"
    manifest.write_text(
        "".join(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.name}\n" for f in files)
    )
    with zipfile.ZipFile(out / (prefix + ".zip"), "x", zipfile.ZIP_DEFLATED) as z:
        for f in [*files, manifest]:
            z.write(f, f.name)
    print(len(data["studies"]), len(metrics), len(intervals))


def main():
    p = argparse.ArgumentParser()
    for name in ["RC", "R9", "R35", "R46", "output"]:
        p.add_argument(name, type=Path)
    p.add_argument("--transfer", type=Path)
    args = vars(p.parse_args())
    package(assemble(checked(args)), args["output"])


if __name__ == "__main__":
    main()
