"""对有限簇初始几何逐对检查最近跨分子接触的训练样本，仅读取文件。"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import molpy as mp
import numpy as np

if __package__:
    from . import distances
else:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import distances

REFERENCE = "83be158b9cce02fdda0d8b108c9545eb8d6c6c0088db7e21e59c9ca6f0e4d054"
FULL = "9cbe41566d53aee58d8fa43dae0f4d5a113ab57b55a62887dd120f3b42d31fec"
SYMBOLS = {z: mp.Element.by_number(z).symbol for z in (1, 6, 7, 8, 9, 15, 16, 17, 35, 53)}
STATUS = dict(
    absent="训练无此组合",
    shorter="距离短于训练最小值",
    one_to_three="仅 1–3 对达到该距离",
    four_or_more="至少 4 对达到该距离",
)


def read(path, sha=None):
    data = path.read_bytes()
    if sha and hashlib.sha256(data).hexdigest() != sha:
        raise ValueError("文件摘要不一致")
    return json.loads(data)


def load(path):
    root = path.parent
    key = (
        read(root / "deck.json")["parameters"]
        if (root / "deck.json").exists() and path.name == "parameters.json"
        else None
    )
    params = read(path, key)
    tables = params.get("molecules")
    if (
        not isinstance(tables, dict)
        or len(tables) < 2
        or "initial" not in params
        or params.get("units") != ["angstrom", "e", "kcal/mol"]
        or "box" in params
        or "templates" in params
    ):
        raise ValueError("输入须为有限簇的 parameters.json，至少两个分子，长度单位 Å")
    x = params["initial"]
    if not all(
        len(v) == 3 and all(type(t) in (int, float) and math.isfinite(t) for t in v) for v in x
    ):
        raise ValueError("坐标无效")
    names = list(tables)
    if names != ["left", "right"] and names != [f"m{i + 1:05d}" for i in range(len(tables))]:
        raise ValueError("无法确认分子和坐标顺序")
    classes = params.get("short_range_release") == FULL and all(
        "category" in t for t in tables.values()
    )
    output = {}
    start = 0
    for name, t in tables.items():
        if not t["z"] or any(type(z) is not int or z not in SYMBOLS for z in t["z"]):
            raise ValueError("含训练统计未定义的元素")
        labels = t["category"] if classes else [None] * len(t["z"])
        if len(labels) != len(t["z"]):
            raise ValueError("位点分类数量无效")
        if classes and any(type(c) is not int or not 0 <= c < 16 for c in labels):
            raise ValueError("位点分类无效")
        stop = start + len(t["z"])
        output[name] = list(zip(t["z"], labels, x[start:stop], strict=True))
        start = stop
    if start != len(x):
        raise ValueError("坐标数量和分子不一致")
    return output


def screen(book, bodies):
    space = mp.Box(mp.core.Cell.undefined())
    xyz = {
        name: np.asarray([p for _, _, p in rows], dtype=np.float64) for name, rows in bodies.items()
    }
    for a, b in itertools.combinations(bodies, 2):
        left, right = bodies[a], bodies[b]
        pairs = space.pairwise_distances(xyz[a], xyz[b])
        # C order gives the first left and then first right map on ties.
        i, j = divmod(int(pairs.argmin()), len(right))
        d = float(pairs[i, j])
        u = left[i][:2]
        v = right[j][:2]
        levels = distances.LEVELS if u[1] is not None and v[1] is not None else ("element",)
        result = {level: distances.lookup(book, u, v, d, level=level) for level in levels}
        yield dict(
            left=a,
            right=b,
            maps=[i + 1, j + 1],
            elements=[SYMBOLS[u[0]], SYMBOLS[v[0]]],
            distance_A=d,
            counts=result,
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path)
    p.add_argument("--reference", type=Path, default=Path(__file__).with_name("distances.json"))
    p.add_argument("--json", action="store_true", help="以 JSON 格式输出")
    a = p.parse_args()
    book = read(a.reference, REFERENCE)
    found = list(screen(book, load(a.input)))
    if a.json:
        print(json.dumps(found, indent=2, ensure_ascii=False, allow_nan=False))
        return
    for item in found:
        print(
            f"{item['left']} #{item['maps'][0]} {item['elements'][0]} · "
            f"{item['right']} #{item['maps'][1]} {item['elements'][1]}   "
            f"{item['distance_A']:.5f} Å"
        )
        for level, value in item["counts"].items():
            name = {"element": "元素", "class": "站点类别", "both": "元素和站点类别"}[level]
            minimum = "无" if value["closest"] is None else f"{value['closest']:.5f} Å"
            print(
                f"  {name}    {STATUS[value['region']]}    "
                f"达到该距离 {value['reach']}/{value['pairs']}    最短 {minimum}"
            )
    print("统计 27A 短程拟合数据的不同分子对。只看初始最近接触，不能推断误差界限。")


if __name__ == "__main__":
    main()
