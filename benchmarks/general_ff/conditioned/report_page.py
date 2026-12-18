"""Build the offline comparison and parameter estimator from the sealed results."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

PREVIOUS = "994d99e45b705b6952cdb15dac2d080bf5c881bb5bc23bb4015780561f24ef67"


def read(file):
    return json.loads(file.read_bytes())


def match(report, key, method="matched", baseline="b8m"):
    g = report["groups"][key]
    d = g["paired"][method + "-minus-" + baseline]
    m = g["metrics"]
    return dict(
        count=g["count"],
        baseline=m[baseline]["mean"][:2],
        candidate=m[method]["mean"][:2],
        change=d["mean"],
        lo=d["lower"],
        hi=d["upper"],
        passed=d["both"],
        fraction=d["both_better"],
    )


def graph(g, control):
    c = g["paired"][control]
    return dict(
        count=g["count"],
        baseline=g["mean"][control],
        candidate=g["mean"]["b8m"],
        change=c["mean"],
        lo=c["lower"],
        hi=c["upper"],
        passed=c["both"],
        fraction=c["both_better"],
    )


def load(a):
    src = a.study
    floor = a.ensemble / "analysis"
    check = a.distinct / "analysis"
    previous = a.base
    if hashlib.sha256(previous.read_bytes()).hexdigest() != PREVIOUS:
        raise ValueError("Expected published base report")
    parent = read(previous)
    slices = parent["slices"]
    frozen = read(src / "analysis/frozen.json")
    current = read(src / "analysis/primary.json")
    historical = read(src / "analysis/historical.json")
    native = read(src / "native/verification.json")
    binding = read(src / "results/binding.json")
    bench = read(src / "results/setup.json")
    old = read(src / "analysis/graph-only.json")["groups"]
    dual = read(floor / "dual.json")
    ensemble = read(floor / "primary.json")
    large = read(src / "scale/5/report.json")
    small = read(src / "scale/2/report.json")
    proof = read(src / "proof/reference-box.json")
    add = proof["subnetwork"]
    extras = add["bytes"] - sum(
        slices["files"][k[4:]]["bytes"] for k in add["selected"] if k.startswith("b8m/")
    )
    if add["adapter"] != frozen["source"] or extras != 1450163 or proof["inferences"] != 4:
        raise ValueError("Incorrect readout")
    partition = {k: slices[k] for k in ("elements", "files", "parameters", "bytes", "extra")}
    partition["reference"] = dict(bytes=extras, parameters=frozen["trainable"])
    base = parent["model"]["training"]
    training = [
        dict(
            name="B8-M",
            count=slices["parameters"],
            steps=base["steps"],
            epochs=8,
            seconds=base["epoch_seconds"],
            rate=base["throughput"],
            util=base["utilization"],
            gib=base["peak_gib"],
        ),
        dict(
            name="B8-M-G · 校正",
            count=frozen["trainable"],
            steps=frozen["step"],
            epochs=4,
            seconds=frozen["summary"]["seconds"],
            rate=frozen["summary"]["molecules_s"],
            util=frozen["device"]["training"]["mean_utilization"],
            gib=frozen["summary"]["peak_bytes"] / 2**30,
        ),
    ]
    cases = []

    def test(name, label, parent, candidate, note, variants):
        cases.append(
            dict(
                name=name,
                label=label,
                parent=parent,
                candidate=candidate,
                note=note,
                variants=variants,
            )
        )

    test(
        "给定参考",
        "同一构象导表和评分",
        "B8-M",
        "B8-M-G",
        "每个分子只输入一套展开后的参考坐标。比较同构象上的独立量化目标。"
        "中性和两种带电分子各占三分之一。",
        {
            "全部主组": match(current, "primary"),
            "阴离子": match(current, "primary/q=-1"),
            "中性": match(current, "primary/q=0"),
            "阳离子": match(current, "primary/q=1"),
            "扰动 0.01 Å": match(current, "primary", "noise01"),
            "扰动 0.05 Å": match(current, "primary", "noise05"),
        },
    )
    test(
        "自动生成",
        "只有拓扑时，生成一个参考构象",
        "B8-M",
        "B8-M-G",
        "ETKDGv3 与 MMFF94s 仅从分子图生成参考坐标，"
        "固定电荷后在原始构象上评分。"
        "432 个分子中有 423 个生成成功，比较限定在相同子集。",
        {"生成成功": match(current, "primary/generated", "generated")},
    )
    single = {
        "旧组第二构象": match(historical, "alternate"),
        "旧组源构象": match(historical, "paired_source"),
    }
    if not a.preview:
        target = read(check / "transfer.json")
        single = {
            "新组第二构象": match(target, "target", "single"),
            "新组源构象": match(target, "source", "single"),
            "新组两帧平均": match(target, "average", "single"),
            "新组对称性复核": match(target, "target/distinct", "single"),
            **single,
        }
    test(
        "跨构象",
        "固定源构象的电荷，再换构象",
        "B8-M",
        "B8-M-G",
        "电荷只在源构象上生成一次，第二构象不重新导表。"
        "每组的两帧来自同一批分子，分别对照不使用坐标的纯图模型。",
        single,
    )
    test(
        "八构象",
        "从八个构象联合求一张表",
        "B8-M",
        "C8",
        "固定图先验与八次几何校正，求一张满足电荷和等价约束的静态表。"
        "主组和旧双帧组分别判定，未达到全部要求。",
        {
            "新主组": match(ensemble, "primary", "c8"),
            "旧组第二构象": match(dual, "pooled/alt", "c8"),
            "旧组两帧平均": match(dual, "pooled/average", "c8"),
        },
    )
    if not a.preview:
        full = read(src / "analysis/independent.json")
        info = read(src / "analysis/usage.json")
        if not info["all_deleted"] or full["frames"] != 1808 or target["targets"] != 126:
            raise ValueError("Missing completed reports")
        test(
            "隔离目标",
            "与全部输入分开的第二构象",
            "B8-M",
            "C8-A",
            "用一个明确的源构象作先验，再加入八个辅助构象。"
            "独立第二构象只用于评分。126 个目标均满足映射距离要求，"
            "允许等价原子换位后有 101 个满足。其余 25 个相近构象仅作诊断。",
            {
                "第二构象": match(target, "target", "c8a"),
                "源构象": match(target, "source", "c8a"),
                "两帧平均": match(target, "average", "c8a"),
                "换位后仍相异": match(target, "target/distinct", "c8a"),
                "换位后相近": match(target, "target/near", "c8a"),
            },
        )
        test(
            "尺寸补充",
            "按分子大小检查同构象校正",
            "B8-M",
            "B8-M-G",
            "各组分别等权。小组 8–18 个原子，主组 19–34 个，"
            "较大组 35–50 个。不同尺寸之间不作配对。",
            {
                "8–18 原子": match(full, "small"),
                "19–34 原子": match(full, "primary"),
                "35–50 原子": match(full, "large"),
            },
        )
    for arm, display in (("b7s", "B7-S"), ("b7e", "B7-E")):
        test(
            "对照 " + display,
            "只看分子图时，Medium 的变化",
            display,
            "B8-M",
            "仅图模型之间的比较。原主组是预先登记的 576 个骨架。"
            "新主组、合并和尺寸对照是事后分析，不能替换原验收。",
            {
                "原主组": graph(old["old_primary"], arm),
                "新主组": graph(old["primary"], arm),
                "两批合并": graph(old["combined"], arm),
                "仅中等分子": graph(old["combined/medium"], arm),
            },
        )
    result = dict(
        preview=a.preview,
        training=training,
        partition=partition,
        cases=cases,
        adapter=frozen["source"],
        measurement=dict(
            table=proof["atoms"],
            molecules=proof["molecules"],
            templates=proof["inferences"],
            batches=proof["inference_batches"],
            calls=proof["neural_calls_per_step"],
            single=native["single"],
            nve=native["dynamics"]["max_abs_drift_kcal_per_atom"],
            scale=[dict(atoms=v["export"]["atoms"], errors=v["errors"]) for v in (small, large)],
            binding=binding["median"],
            setup=bench["median_s"],
        ),
    )
    if not a.preview:
        result["resource_hours"] = info["cumulative_gpu_hours"]
        result["independent"] = dict(
            frames=full["frames"],
            targets=target["targets"],
            points=full["points"] + target["target_points"],
        )
    return result


def build(a):
    result = load(a)
    payload = json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    template = Path(__file__).with_name("comparison.html").read_text()
    if template.count("__STUDY__") != 1 or "</script" in payload.lower():
        raise ValueError("Untrusted template")
    a.destination.mkdir(parents=True, exist_ok=True)
    for extension, text in (
        ("json", payload + "\n"),
        ("html", template.replace("__STUDY__", payload)),
    ):
        target = a.destination / ("general-ff-19." + extension)
        target.write_text(text, encoding="utf-8")
        print(target.name, target.stat().st_size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("study", "ensemble", "distinct", "base", "destination"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--preview", action="store_true")
    build(parser.parse_args())
