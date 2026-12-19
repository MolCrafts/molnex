"""Generate Chinese Markdown, JSON and a self-contained local results page."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from production.review_data import DISTANCES, GROUPS, PAIRS, PHASES, results
from production.verify_contract import require

NAMES = {
    "r1": "R1 有效点",
    "b8m": "B8-M 有效点",
    "b7s": "B7-S",
    "r1_full": "R1 完整物理",
    "b8m_full": "B8-M 完整物理",
    "b5all_full": "B5-all 完整物理",
}
PHYSICAL = {"effective": "有效点", "point": "物理点", "cloud": "球形穿透", "compact": "紧凑穿透"}


def table(cols, rows):
    def line(values):
        return "| " + " | ".join(str(v) for v in values) + " |"

    return "\n".join([line(cols), line(["---"] * len(cols)), *(line(row) for row in rows)])


def interval(d, j):
    return f"{d['mean'][j]:+.5f} [{d['lower'][j]:+.5f}, {d['upper'][j]:+.5f}]"


def decision(entry):
    def effect(index):
        if entry["upper"][index] < 0:
            return "下降"
        if entry["lower"][index] > 0:
            return "上升"
        return "未定"

    esp, dipole = effect(0), effect(1)
    if esp == dipole:
        return "两项均" + esp
    return f"电势{esp}，偶极{dipole}"


def metrics_row(tag, info):
    return [tag, *(f"{v:.5f}" for t in ("mean", "p90") for v in info[t])]


def pair_row(group, item):
    return [
        group,
        interval(item, 0),
        interval(item, 1),
        decision(item),
        f"{item['both_better']:.1%}",
    ]


def title(name):
    return " − ".join(NAMES[m] for m in name.split("-minus-"))


def comparison(samples):
    rows = []
    for group, meta, keys in samples:
        for name in keys:
            tag = (group + " · " if group else "") + title(name)
            rows.append(pair_row(tag, meta["paired"][name]))
    return table(
        ["样本与对照", "ΔESP [95% 区间]", "Δ偶极 [95% 区间]", "判定", "逐例两项均下降"], rows
    )


def note(info):
    t = info["training"]
    p = info["panels"]
    primary = p["independent"]
    history = info["history"]
    h = info["hardware"]
    run = h["records"]["r1fit"]
    best = min(history[1:], key=lambda row: row["score"])
    frames = info["frames"]
    groups = info["independent"]
    model = info["model"]
    native = info["native"]
    mass = native["scale"][-1]
    hcno = model["hcno"]
    timing = mass["timing"]
    signed = info["signed"]
    contacts = info["contacts"]
    native_rows = []
    for label in PHASES:
        row = native["dynamics"][label]
        lo, hi = row["nve_temperature_range_K"]
        native_rows.append(
            [
                PHYSICAL[label],
                f"{lo:.1f}–{hi:.1f}",
                f"{row['max_abs_drift_kcal_per_atom']:.3g}",
                f"{row['max_charge_change']:.3g}",
            ]
        )
    monitor = []
    for i, label in [
        (0, "有效点电势"),
        (1, "有效点偶极"),
        (2, "有效电荷"),
        (3, "物理电势"),
        (4, "物理偶极"),
        (5, "物理电荷"),
        (6, "原子偶极"),
        (7, "原子四极"),
        (8, "价层指数对数"),
    ]:
        monitor.append(
            [
                label,
                *(
                    f"{r[i]:.6f}"
                    for r in [
                        t["initial"],
                        info["pilot"]["val"],
                        t["final"],
                        info["replay"]["train"]["val"],
                    ]
                ),
            ]
        )
    source = []
    for key, desc in (("held", "全部留出"), ("clean", "排除已用骨架")):
        meta = info["coverage"][key]
        for arm, name in (("b8m", "有效点"), ("b8m_full", "完整物理")):
            for w, label in (("molecule", "分子"), ("scaffold", "骨架")):
                item = meta["comparison"][arm][w]
                source.append(
                    [
                        desc + " · " + name,
                        label,
                        *(f"{v:.5f}" for v in item["candidate"]),
                        *(f"{v:+.5f}" for v in item["mean_delta"]),
                    ]
                )
    pieces = []
    for k in ("r1", "r1_full", "b8m", "b8m_full"):
        for endpoint, name in (("esp", "电势"), ("dipole", "偶极")):
            row = signed[k][endpoint]
            pieces.append(
                [
                    NAMES[k],
                    name,
                    *(
                        f"{row[v]:.6f}"
                        for v in (
                            "prediction_vs_source_sq",
                            "source_vs_qm_sq",
                            "cross",
                            "prediction_vs_qm_sq",
                        )
                    ),
                ]
            )
    bounds = []
    for group, description in (("independent", "1,152 个原构象"), ("shared", "288 对共用表")):
        for ep, label in (("esp", "电势"), ("dipole", "偶极")):
            b = info["bounds"][group][ep]
            bounds.append(
                [
                    description,
                    label,
                    *(f"{b['mean_root'][k]:.5f}" for k in ("free", "tied", "static", "r1")),
                    f"{b['mean_squared']['static'] / b['mean_squared']['r1']:.1%}",
                    f"{b['peak_abs_e_p50_p90_max'][2]:.4g}",
                ]
            )
    rows = []
    for version, data in [("B8-M", contacts["pilot"]), ("R1", contacts)]:
        for name, k, arm in (
            ("有效点", "effective", "b8m"),
            ("物理单极", "direct", "b8m_direct"),
            ("球形穿透", "cloud", "b8m_cloud"),
        ):
            values = data["matched"][arm]
            rows.append(
                [
                    version + " " + name,
                    f"{data['scan']['mae'][k]:.5f}",
                    f"{data['external']['mae'][k]:.5f}",
                    f"{values['electrostatic']:.5f}",
                    f"{values['mae']:.5f}",
                    f"{values['median']:.5f}",
                    f"{values['maximum'] / (440 * values['mae']):.1%}",
                ]
            )
    pairs = table(
        [
            "模型与形式",
            "扫描静电",
            "SPLINTER 静电",
            "匹配静电",
            "匹配总能",
            "总能绝对误差中位数",
            "最大一例占比",
        ],
        rows,
    )
    gaps = []
    for k, label in zip(DISTANCES, ["< 2", "[2, 3)", "[3, 4)", "≥ 4"], strict=True):
        part = contacts["distances"][k]
        gaps.append(
            [
                label,
                f"{part['n']:,}",
                f"{part['pairs']:,}",
                *(f"{part['mae'][s]:.5f}" for s in ("effective", "direct", "cloud")),
                f"{part['better_cloud_pairs'] / part['pairs']:.1%}",
            ]
        )
    bins = table(
        [
            "最近原子距离 Å",
            "构型",
            "分子对",
            "有效点",
            "物理单极",
            "球形穿透",
            "穿透优于单极的分子对",
        ],
        gaps,
    )
    full = contacts["external"]["mae"]
    earlier = contacts["pilot"]["external"]["mae"]
    jobs = []
    for name, j in h["records"].items():
        jobs.append(
            [
                name,
                "`" + j["id"] + "`",
                j["state"],
                j["requested_gpu"],
                j["requested_cpu"],
                f"{j['reservation_s'] / 60:.2f}",
                f"{j['retained_seconds']:.2f}" if j["retained_seconds"] is not None else "手动取消",
            ]
        )
    short_delta = history[-1]["score"] - info["pilot"]["score"]
    other = [n for n in GROUPS if n[0].isdigit()]
    strata = [(f"净电荷 {q:+d}", p[f"independent/q={q}"], PAIRS[:2]) for q in (-1, 0, 1)]
    template = Path(__file__).with_name("results.md.in").read_text(encoding="utf-8")
    return template.format(
        effective_reduction=1
        - primary["values"]["r1"]["mean"][0] / primary["values"]["b8m"]["mean"][0],
        second_dipole=interval(p["second"]["paired"][PAIRS[0]], 1),
        negative_dipole=interval(p["independent/q=-1"]["paired"][PAIRS[0]], 1),
        without_flags=interval(p["second/homo=nonpositive"]["paired"][PAIRS[0]], 1),
        transfer_table=table(
            [
                "相对 8 轮版的误差变化",
                "ΔΔESP [95% 区间]",
                "ΔΔ偶极 [95% 区间]",
                "电势差值增大的比例",
                "偶极差值增大的比例",
            ],
            [
                [
                    title(k),
                    interval(r, 0),
                    interval(r, 1),
                    *(f"{v:.1%}" for v in r["fraction_positive"]),
                ]
                for k, r in info["transfer"].items()
            ],
        ),
        signed_dipole=signed["r1"]["dipole"]["mean_source_vs_qm"],
        esp_single=1 - info["bounds"]["independent"]["esp"]["fraction"]["unexplained"],
        esp_shared=1 - info["bounds"]["shared"]["esp"]["fraction"]["unexplained"],
        esp_reuse=info["bounds"]["shared"]["esp"]["fraction"]["reuse"],
        hcno_parameters=hcno["retained"],
        hcno_mib=hcno["bytes"] / 2**20,
        reduction=1 - hcno["retained"] / info["parameters"],
        main_stats=table(
            ["主组模型", "电势均值", "偶极均值", "电势 P90", "偶极 P90"],
            [metrics_row(label, primary["values"][key]) for key, label in NAMES.items()],
        ),
        main_comparison=comparison([("", primary, PAIRS)]),
        pose_comparison=comparison(
            [(GROUPS[k], p[k], PAIRS[:2]) for k in ("matched_source", "second", "two_frame_mean")]
        ),
        charge_comparison=comparison(strata),
        previous_comparison=comparison(
            [(GROUPS[k] + " · " + str(p[k]["count"]), p[k], PAIRS[:2]) for k in other]
        ),
        qm_frames=sum((r["completed"] for r in groups.values())),
        homo_primary=sum(groups["independent"]["positive_homo"].values()),
        homo_second=sum(groups["alternate"]["positive_homo"].values()),
        graphs=frames["unique_graphs"],
        frame_count=frames["frames"],
        field_points=frames["points"],
        numpy_error=frames["numpy_error"],
        history_error=frames["historical_error"],
        parameters=info["parameters"],
        trainable=info["trainable"],
        examples=t["examples"],
        first_score=history[0]["score"],
        last_score=history[-1]["score"],
        vs_eight=short_delta,
        best_epoch=best["epoch"],
        best_score=best["score"],
        schedule_table=table(
            ["轮次", "B8-M 监控值", "R1 监控值", "R1 − B8-M", "B8-M 轮末学习率", "R1 轮末学习率"],
            [
                [
                    v["epoch"],
                    format(v["score"], ".6f"),
                    format(w["score"], ".6f"),
                    format(w["score"] - v["score"], "+.6f"),
                    format(v["lr"], ".3e"),
                    format(w["lr"], ".3e"),
                ]
                for v, w in zip(info["previous"][1:], history[1:9], strict=False)
                if v["epoch"] in (1, 4, 8)
            ],
        ),
        monitor_table=table(
            ["监控分项", "R1 初始", "B8-M 第 8 轮", "R1 第 24 轮", "R1 训练集重放"], monitor
        ),
        old_tail=info["coverage"]["clean"]["comparison"]["b8m"]["scaffold"]["baseline_p99"][0],
        new_tail=info["coverage"]["clean"]["comparison"]["b8m"]["scaffold"]["candidate_p99"][0],
        old_tail_d=info["coverage"]["clean"]["comparison"]["b8m"]["scaffold"]["baseline_p99"][1],
        new_tail_d=info["coverage"]["clean"]["comparison"]["b8m"]["scaffold"]["candidate_p99"][1],
        primary_sensitivity=interval(p["independent/homo=nonpositive"]["paired"][PAIRS[1]], 1),
        coverage_table=table(["集合与分支", "等权单位", "电势", "偶极", "Δ电势", "Δ偶极"], source),
        decomposition_table=table(
            ["模型", "指标", "P−M 平方", "M−Q 平方", "交叉项", "P−Q 平方"], pieces
        ),
        limits_table=table(
            [
                "样本",
                "指标",
                "固定净荷",
                "加等价约束",
                "加共表约束",
                "R1 有效点",
                "下限占比",
                "拟合最大绝对电荷 e",
            ],
            bounds,
        ),
        pairs=pairs,
        gaps=bins,
        point_effect=full["effective"] - earlier["effective"],
        cloud_effect=full["cloud"] - earlier["cloud"],
        penetration_effect=full["cloud"] - full["direct"],
        winning=contacts["external"]["better_cloud_pairs"],
        old_train=info["pilot"]["train_score"],
        end_train=info["replay"]["train"]["score"],
        train_gain=1 - info["replay"]["train"]["score"] / info["pilot"]["train_score"],
        monitor_gain=1 - history[-1]["score"] / info["pilot"]["score"],
        end_gap=history[-1]["score"] / best["score"] - 1,
        native_timing=table(
            ["毫秒/步", "B7-S 点电荷", "R1 有效点", "R1 物理点", "R1 标准穿透", "R1 紧凑穿透"],
            [
                [
                    "中位数",
                    *(format(info["timing"]["median_ms"][k], ".3f") for k in ("b7s", *PHASES)),
                ],
                [
                    "最小到最大",
                    *(
                        "–".join(format(v, ".3f") for v in info["timing"]["ranges"][k])
                        for k in ("b7s", *PHASES)
                    ),
                ],
            ],
        ),
        fixed_span="–".join(
            format(v, ".3f") for v in info["timing"]["paired_ranges"]["effective_over_b7s"]
        ),
        fixed_ratio=info["timing"]["ratios"]["effective_over_b7s"],
        cloud_ratio=info["timing"]["ratios"]["cloud_over_point"],
        compact_ratio=info["timing"]["ratios"]["compact_over_cloud"],
        switches=table(
            ["支持的非周期路径", "输入组数", "帧或单点", "最大能量差", "最大力差"],
            [
                [
                    label,
                    info["switches"][k]["groups"],
                    info["switches"][k]["frames"],
                    format(info["switches"][k]["energy"], ".2e"),
                    format(info["switches"][k]["force"], ".2e"),
                ]
                for k, label in [
                    ("bent", "弯曲分子永久矩与水响应"),
                    ("response", "中性分子极化"),
                    ("penetration", "球形穿透与反序排列"),
                ]
            ],
        ),
        combinations=model["combinations"],
        checks=model["checks"],
        max_error=model["max_error"],
        charge_error=model["charge_error"],
        map_error=max(v["maximum"] for v in info["mapped"].values()),
        map_drift=max(v["net"] for v in info["mapped"].values()),
        dimer_frames=native["dimer"]["frames"],
        charge_delta=max((r["charges"] for r in native["table"].values())),
        energy_delta=max((r["energy"] for r in native["table"].values())),
        force_delta=max((r["forces"] for r in native["table"].values())),
        nve_table=table(
            ["原生形式", "NVE 温度范围 K", "最大 NVE 能量漂移 kcal/(mol·atom)", "最大电荷变化 e"],
            native_rows,
        ),
        atoms=mass["atoms"],
        molecules=mass["molecules"],
        charge_diff=mass["errors"]["charge"],
        force_diff=mass["errors"]["force"],
        energy_diff=mass["errors"]["energy"],
        export_seconds=timing["export"]["seconds"],
        bind_seconds=timing["bind"]["seconds"],
        samples=t["samples"],
        utilization=t["utilization"],
        per_second=t["throughput"],
        atoms_per_second=t["throughput_atoms"],
        peak_gib=t["peak_gib"],
        board_gib=info["gpu"]["process_peak_mib"] / 1024,
        max_gradient=t["max_gradient"],
        max_clip=t["max_clip"],
        fit_hours=run["process_interval_s"] / 3600,
        kwh=info["gpu"]["kwh"],
        gpu_hours=h["gpu_hours"],
        cpu_hours=h["verification_cpu_hours"],
        reservations=table(
            ["作业", "Lavas ID", "状态", "GPU", "CPU", "占用分钟", "结束后保留秒"], jobs
        ),
        architecture=info["architecture"],
        key=info["key"],
        weights=info["source"],
        manifest=info["manifest"],
    )


def documents(info):
    raw = json.dumps(
        info, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    template = Path(__file__).with_name("results.html.in").read_text(encoding="utf-8")
    require(template.count("__RUN_DATA__") == 1, "Missing payload slot")
    html = template.replace(
        "__RUN_DATA__", raw.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    )
    return {"RESULTS.md": note(info), "results.json": raw + "\n", "index.html": html}


def write(root):
    files = documents(results(root))
    delivery = root / "delivery"
    delivery.mkdir(exist_ok=True)
    for name, data in files.items():
        (delivery / name).write_text(data, encoding="utf-8")
        print(name, len(data.encode()))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    write(p.parse_args().root)
