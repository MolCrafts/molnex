"""Join the sealed 46, 47 and 49 panels, keeping total and static references separate."""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
from collections import Counter
from pathlib import Path

from medium.bundle import Bundle
from nonbonded.identity import digest, read

HERE = Path(__file__).resolve().parent
SIGNED = (
    "191327f9f93aed23e37c39e26df9cfdce09db3ea461cd18aec7efc859463a19a",
    "b0c7e512c1a49b8aa1416040d78708d3b19656e9a497a7d44cf89a24bda59084",
    "bc9d6e0a1d354a134cfaa26f9b263835e2f63a0dbe4c3e45dcc715c1fcdfcca7",
)
REPLAY = "522884880e66648f3cb17d6726a49c70f35a2682c98d95068053a1572ca650f9"
TAGS = ("rank", "cloud", "coverage")


def table(file, stamp):
    if digest(file) != stamp:
        raise ValueError("Wrong data")
    with file.open(encoding="utf8", newline="") as f:
        records = list(csv.DictReader(f))
    out = {int(r["number"]): r for r in records}
    if len(out) != len(records) or len(out) != 514:
        raise ValueError("Incomplete join")
    return out


def number(value):
    if value == "":
        return None
    x = float(value)
    if not math.isfinite(x):
        raise ValueError("Nonfinite data")
    return x


def combine(rank, cloud, cover):
    results = []
    for k, r in rank.items():
        c, d = cloud[k], cover[k]
        for row in c, d:
            if any(
                r[key] != row[key]
                for key in ("donor", "acceptor", "number", "seen", "nearest", "label")
            ):
                raise ValueError("Different panel")
        if c["coulomb"] != r["coulomb"] or any(d[v] != r[v] for v in ("ff", "pol", "total")):
            raise ValueError("Wrong targets")
        a = {
            key: number(v)
            for key, v in r.items()
            if key not in ("donor", "acceptor", "label", "legacy")
        }
        a.update({key: r[key] for key in ("donor", "acceptor", "label")})
        a.update(legacy=r["legacy"] == "True", number=k)
        a.update({key: number(c[key]) for key in ("cloud", "point", "penetration", "ff_q", "ELEC")})
        for src in ("element", "class", "both"):
            for name in ("pairs", "reach", "closest", "near", "region"):
                v = d[f"{src}_all_{name}"]
                a[f"{src}_{name}"] = v if name == "region" else number(v)
        a.update({key: int(d[key]) for key in ("left_z", "right_z", "left_map", "right_map")})
        for i in range(3):
            if (
                abs(a[f"p{i}"] - number(d["p27"])) > 1e-6
                and i == 0
                or abs(a[f"b{i}"] - a["b0"] - (a[f"s{i}"] - a["s0"])) > 1e-7
                or abs(
                    a[f"p{i}"] - a["p0"] - (a[f"b{i}"] - a["b0"]) - (a[f"p{i}_pol"] - a["p0_pol"])
                )
                > 1e-5
                or a[f"p{i}_radial"] != a["p0_radial"]
            ):
                raise ValueError("Energy conventions or short-range parameters changed")
        if abs(a["b0"] - number(c["cp"])) > 1e-5 or abs(a["s0"] - number(d["s27"])) > 1e-6:
            raise ValueError("Inconsistent release")
        a["total_change"] = abs(a["p2"] - a["total"]) - abs(a["p0"] - a["total"])
        a["permanent_change"] = abs(a["b2"] - a["coulomb"]) - abs(a["b0"] - a["coulomb"])
        results.append(a)
    return results


def axes(rows):
    first = [r["total_change"] for r in rows]
    second = [r["permanent_change"] for r in rows]
    if min(map(abs, first + second)) < 1e-9:
        raise ValueError("Ambiguous tie")
    counts = Counter(
        ("gain" if x < 0 else "loss") + "_" + ("gain" if y < 0 else "loss")
        for x, y in zip(first, second, strict=True)
    )
    deltas = {
        k: math.fsum(r[a] - r[b] for r in rows) / len(rows)
        for k, a, b in (
            ("total", "p2", "p0"),
            ("static", "b2", "b0"),
            ("induced", "p2_pol", "p0_pol"),
        )
    }
    return dict(cross=dict(counts), mean_shift=deltas)


def build(root, cloud, coverage, destination):
    paths = [root, cloud, coverage]
    tables = []
    reports = []
    pack = Bundle()
    replay = read(coverage / "evidence/replay.json", REPLAY)
    for p, tag, sig in zip(paths, TAGS, SIGNED, strict=True):
        stem = "report" if tag == "coverage" else "full1"
        report = read(p / "evidence" / (stem + ".json"), sig)
        file = p / "records" / (("coverage" if tag == "coverage" else stem) + ".csv")
        sha = report["csv" if tag == "coverage" else "data"]
        tables.append(table(file, sha))
        reports.append(report)
        pack.add(tag + ".json", p / "evidence" / (stem + ".json"), sig)
        pack.add(tag + ".csv", file, sha)
    if replay["source"] != reports[0]["index"] or replay["coverage"] != reports[2]["index"]:
        raise ValueError("Lookup not validated")
    rows = combine(*tables)
    note = axes(rows)
    print(note)
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
    obj = dict(rows=rows, rank=reports[0]["groups"], cloud=reports[1]["groups"], audit=note)
    html = (HERE / "explorer.html").read_text()
    payload = json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    for marker, s in (
        ("STYLE", (HERE / "explorer.css").read_text()),
        ("PAYLOAD", payload),
        ("SCRIPT", (HERE / "explorer.js").read_text()),
    ):
        name = "@@" + marker + "@@"
        if html.count(name) != 1:
            raise ValueError(marker)
        html = html.replace(name, s)
    destination.mkdir(exist_ok=True, parents=True)
    page = destination / "general-ff-46.html"
    page.write_text(html, encoding="utf8")
    print(page, digest(page))
    pack.add("index.html", page)
    pack.add("joined.csv", output.getvalue().encode())
    pack.add("cross.json", json.dumps(note, indent=2).encode())
    pack.add("lookup-replay.json", coverage / "evidence/replay.json", REPLAY)
    pack.add("README.md", HERE / "RESULTS.md")
    pack.write(destination / "general-ff-46-results.zip")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "cloud", "coverage", "destination"):
        p.add_argument(k, type=Path)
    build(**vars(p.parse_args()))
