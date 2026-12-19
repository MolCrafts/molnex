"""Offline same-window comparison of measured water observables and field switches."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from fixed_fit.contract import require
from liquid_check import system as water
from polar_liquid import matched
from rank_water import results

HERE = Path(__file__).resolve().parent
NAMES = {
    "P": "60A P2",
    "S": "60A S2",
    "mutual": "26A P",
    "spline": "26A S",
    "lj": "ByteFF-26 水分支",
    "ewq": "只换 Ew 电荷",
    "ewlj": "只换 Ew LJ",
    "ew": "Ew 两项都换",
}
METRICS = {
    "pressure_atm": ("质心压力", "atm", 1),
    "hvap_kcal_mol": ("汽化焓估计", "kcal/mol", 3),
    "peak_A": ("O–O 第一峰", "Å", 2),
    "height": ("峰高", "", 3),
    "neighbors_3_3": ("配位数", "", 2),
    "temperature_K": ("温度", "K", 2),
    "potential_kcal_mol": ("势能", "kcal/mol", 3),
    "Smin": ("最小波矢结构因子", "", 4),
    "oxygen_msd_4ps_A2": ("4.096 ps 氧位移平方", "Å²", 3),
}


def payload(data, main, terms):
    require(set(METRICS) == set(results.OBS), "Unknown water observables")
    models = {}
    for mode, name in NAMES.items():
        if mode not in data["summary"]:
            continue
        samples = {}
        for seed in ("all", *water.SEEDS):
            key = mode if seed == "all" else f"{mode}-{seed}"
            row = data["summary"][mode] if seed == "all" else data["individual"][key]
            samples[str(seed)] = dict(
                stats={
                    k: [
                        row[w][k]
                        for w in ("all", "first", "last", *[f"block_{i:02d}" for i in range(1, 9)])
                    ]
                    for k in METRICS
                },
                rdf=data["rdf"][key].round(6).tolist(),
            )
        models[mode] = dict(name=name, samples=samples)
    speed = {k: v["step_ms"] for k, v in main["record"].items()}
    return dict(
        models=models,
        metrics=METRICS,
        refs=main["reference"],
        seeds=list(water.SEEDS),
        radial=data["radius"].round(6).tolist(),
        speed=speed,
        start=matched.BURN / 1000,
        end=matched.END / 1000,
        block=matched.BLOCK / 1000,
        results=terms["results"],
        worst=terms["worst"],
    )


def render(path, data, main, terms):
    require(
        set(NAMES) == set(data["summary"])
        and len(main["record"]) == 6
        and len(terms["results"]) == 2,
        "Need all native outputs",
    )
    doc = payload(data, main, terms)
    for m in "SP":
        for field in results.OBS:
            values = [doc["models"][m]["samples"][str(s)]["stats"][field][0] for s in water.SEEDS]
            require(abs(np.std(values, ddof=1) - main["seed_sd"][m][field]) < 1e-10, "Wrong spread")
    write(path, doc)


def write(path, doc):
    text = json.dumps(doc, allow_nan=False, separators=(",", ":"), ensure_ascii=False).replace(
        "<", "\\u003c"
    )
    page = (HERE / "viewer.html.in").read_text()
    for name, body in (("PAYLOAD", text), ("DRAW", (HERE / "viewer.js").read_text())):
        key = "{{" + name + "}}"
        require(page.count(key) == 1, "Missing viewer component")
        page = page.replace(key, body)
    path.write_text(page)
