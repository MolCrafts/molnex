"""Build one native example kit and one versioned offline compiler, without training data."""

from __future__ import annotations

import argparse
from pathlib import Path

from medium.bundle import Bundle
from native_release import weights
from native_release.parity import SPEC
from native_tables.package import NEW, R1
from nonbonded.identity import digest, read
from nonbonded.pair_export import MASS

LOCAL = Path(__file__).resolve().parent
NATIVE = ("water3-static", "water3-mutual", "ionic-static", "ionic-mutual", "mix", "mesh")
EXTRA = {"generalization": ("channels",), "native_release": ("weights", "export", "finite", "pins")}


def check(root, version, key):
    path = root / "cases" / version
    report = read(path / "report.json", key)
    h = read(path / "index.json", report["index"])
    verify = read(root / "evidence" / f"parity-{version}.json", report["parity"])
    if not (
        h["spec"] == SPEC == report["spec"] == verify["criteria"]
        and h["release"] == weights.SEALED[version] == verify["selection"]
        and report["passed"]
        and len(h["decks"]) == 13
        and set(report["cases"]) == set(h["decks"])
    ):
        raise ValueError("Unverified build")
    for name, c in report["cases"].items():
        folder = path / name
        info = read(folder / "inference.json", h["decks"][name])
        original = read(folder / "report.json")
        if (
            not c["passed"]
            or c != original
            or info["version"] != version
            or info["signed"] != weights.SEALED[version]
            or c["log"] != digest(folder / "engine.log")
            or c["trajectory"] != digest(folder / "audit.npz")
        ):
            raise ValueError(("Incomplete evidence", version, name))
    return report, verify


def notes(rows):
    lines = [
        "# 直接导表的验证范围",
        "",
        "所有版本固定使用 B8-M R1。S 和 P 是各自训练的静态和极化短程表。所有"
        "误差相对于导出前同一模型的独立数值实现。能量单位为 kcal/mol，力单位为 "
        "kcal/(mol·Å)。这里只检验引擎转译，不能从误差表推断模型相对于量化真值"
        "的准确性。",
        "",
        "|版本|S / P 权重步|S / P 类别数|图数|有限簇能量最大差|有限簇力"
        "最大差|Ewald 最大能量差|PPPM 最大能量差|",
        "|---|---|---|---|---|---|---|---|",
    ]
    for v, (r, proof) in rows.items():
        records = list(r["cases"].values())
        short = [x["errors"] for x in records if "errors" in x]
        cell = [x for x in records if "independent" in x]
        ewald = max(x["independent"]["total"] for x in cell if x["solver"] == "ewald")
        pppm = max(x["independent"]["total"] for x in cell if x["solver"] == "pppm")
        s, p = (proof[m] for m in weights.MODES)
        lines.append(
            f"|{v}|{s['step']} / {p['step']}|{s['categories']} / {p['categories']}|"
            f"{proof['tested']}|{max(x['total'] for x in short):.3g}|"
            f"{max(x['force'] for x in short):.3g}|{ewald:.3g}|{pppm:.3g}|"
        )
    lines.extend(
        [
            "",
            "每版检查 13 个算例。有限簇按采样帧分别核对永久、互诱导、短程表、总能、力和刚"
            "体形状，另核验平移与拷贝次序。周期静态表将原生结果与独立 Ewald 求和及短程"
            "导数比较。`proof` 内提供逐案数值、所选清单、参数量与程序摘要。",
            "",
            "每一版都是研究选项。26A 的极化分支在 NCIAtlas 新化学域的主检出现退"
            "化。后续版本也不能假定比先前版本更准确。未验证周期极化、柔性有键项和材料性质的通"
            "用精度。",
            "",
        ]
    )
    return "\n".join(lines).encode()


def bundle(root, r1, proofs, *, engine):
    if set(proofs) != set(weights.SEALED):
        raise ValueError("Evidence must cover all releases")
    studies = {v: check(root, v, key) for v, key in proofs.items()}
    b = Bundle()
    b.add("LICENSE", LOCAL.parents[2] / "LICENSE")
    b.add("README.md", LOCAL / ("NATIVE.md" if engine else "README.md"))
    b.add("RESULTS.md", notes(studies))
    b.add("proof/spec.md", root / "evidence/acceptance.md", SPEC)
    files = {}
    requests = {}
    for v, (r, _) in studies.items():
        folder = root / "cases" / v
        b.add("proof/" + v + "/engine.json", folder / "report.json", proofs[v])
        b.add("proof/" + v + "/parity.json", root / "evidence" / f"parity-{v}.json", r["parity"])
        for mode in weights.MODES:
            files.update(weights.plan(root / "weights", v, mode, sorted(MASS))["files"])
        for label, case in r["cases"].items():
            src = folder / label
            entry = read(src / "inference.json", case["inference"])
            deck = read(src / "deck.json", case["deck"])
            if deck["network_calls_per_step"] or entry["graph_calls_per_step"]:
                raise ValueError("Unexpected runtime dependency")
            if not engine:
                if label not in requests:
                    requests[label] = entry["request"]
                    b.add(f"requests/{label}.json", src / "request.json", entry["request"])
                elif requests[label] != entry["request"]:
                    raise ValueError("Different demonstrations")
                continue
            if label not in NATIVE:
                continue
            prefix = v + "/" + label + "/"
            for name, sha in deck["files"].items():
                b.add(prefix + name, src / name, sha)
            if "charges" in deck:
                b.add(prefix + "charges.tsv", src / "charges.tsv", deck["charges"])
            b.add(prefix + "deck.json", src / "deck.json", case["deck"])
            b.add(prefix + "parameters.json", src / "parameters.json", case["parameters"])
            b.add(prefix + "report.json", src / "report.json")
            b.add(prefix + "reference.log", src / "engine.log", case["log"])
    if engine:
        return b
    b.add("NATIVE.md", LOCAL / "NATIVE.md")
    b.add("tables.py", LOCAL / "standalone.py")
    manifest = {line[66:]: line[:64] for line in (r1 / "SHA256SUMS").read_text().splitlines()}
    for k in R1:
        path = "src/" + k + ".py"
        b.add(path, r1 / path, manifest[path])
    for package, names in (NEW | EXTRA).items():
        for item in names:
            rel = f"{package}/{item}.py"
            b.add("src/" + rel, LOCAL.parent / rel)
    for file, key in files.items():
        if file.startswith("b8m/") and key != manifest["weights/" + file]:
            raise ValueError("Different parent")
        b.add("weights/" + file, root / "weights" / file, key)
    return b


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "r1", "output"):
        p.add_argument(arg, type=Path)
    p.add_argument("proofs", nargs="+")
    a = p.parse_args()
    keys = dict(row.split("=", 1) for row in a.proofs)
    for flag, name in ((True, "native"), (False, "tables")):
        bundle(a.root, a.r1, keys, engine=flag).write(a.output / f"general-ff-36-{name}.zip")
