"""Distribute summary tables, provenance and checkpoints' metrics without training weights."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from zipfile import ZipFile

from native_rank import selection
from nonbonded.identity import digest, read, save
from rank_delivery import stage
from rank_public import replay
from rank_validation.dashboard import NAMES

HERE = Path(__file__).parent
STEM = "general-ff-60-study"
ARMS = ["energy", "quarter", "unit", "four"]


def table(dest, header, rows):
    with dest.open("x", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def curves(dest, model):
    pin = selection.READOUTS["60A"]
    release = read(model / "release/manifest.json", pin)
    if release["task"] != "60A" or release["origin"]["permanent_rank"] != 2:
        raise ValueError("Expected sealed rank-two run")
    scores = read(model / "results/replay.json", release["replay"])
    logs = read(model / "results/history.json", scores["sources"]["history"])["history"]
    if [x["step"] for x in logs] != list(range(256, 8193, 256)) or scores["choice"] != release[
        "choice"
    ]:
        raise ValueError("Incomplete training trace")
    traces = {}
    rows = []
    for kind, flag in (("static", "S2"), ("mutual", "P2")):
        for stem, coefficient in zip(ARMS, [0.0, 0.25, 1.0, 4.0], strict=True):
            key = stem + "_" + kind
            rec = scores["scores"][key]
            best = rec["step"]
            points = []
            for block in logs:
                v = block["validation"][key]
                n = block["step"]
                metrics = [v[k][0] for k in ("des", "organic", "energy", "force")]
                line = [n, v["score"], *metrics]
                points.append(line)
                rows.append(
                    [
                        key,
                        flag,
                        coefficient,
                        *line,
                        int(best == n),
                        int(release["choice"][kind] == key),
                    ]
                )
            if (
                best != min(points, key=lambda row: row[1])[0]
                or abs(min(x[1] for x in points) - rec["score"]) > 2e-7
            ):
                raise ValueError("Winner not reproducible")
            traces[key] = dict(
                series=points,
                step=best,
                label=flag,
                weight=coefficient,
                selected=release["choice"][kind] == key,
            )
    table(
        dest / "dev.csv",
        [
            "arm",
            "mode",
            "lambda",
            "step",
            "score",
            "des_mae",
            "organic_mae",
            "energy_mae",
            "force_mae",
            "best_in_arm",
            "selected_arm",
        ],
        rows,
    )
    return traces, dict(
        model=pin,
        protocol=release["protocol"],
        selection=release["selection"],
        verification=release["replay"],
        history=scores["sources"]["history"],
    )


def historical(dest, root, stamps):
    summaries = {}
    methods, intervals, bins = [], [], []
    for k in ("fig", "des"):
        s = read(root / "records" / (k + "-results.json"), stamps[k])
        if s["protocol"] != replay.SPEC or (s["pairs"], s["rows"]) != replay.SIZES[k]:
            raise ValueError("Inconsistent panel")
        summaries[k] = s
        for m, v in s["metrics"].items():
            methods.append(
                [
                    k,
                    m,
                    s["pairs"],
                    s["rows"],
                    v["pair_mae"],
                    v["mean_pair_rmse"],
                    v["pooled_mae"],
                    s["paper_rows"],
                    s["paper"][m]["pooled_mae"],
                ]
            )
            for label, u in s["contributions"][m].items():
                bins.append([k, m, label, u["rows"], u["ours"], u["official"], u["contribution"]])
        for pair, v in s["paired"].items():
            for i, metric in enumerate(("pair_mae", "mean_pair_rmse")):
                intervals.append(
                    [
                        k,
                        *pair.split("-"),
                        metric,
                        v["delta"][i],
                        v["better"][i],
                        *[v[c][b][i] for c in ("pairs", "monomers") for b in ("lower", "upper")],
                    ]
                )
    table(
        dest / "public.csv",
        [
            "panel",
            "model",
            "pairs",
            "frames",
            "pair_mae",
            "mean_pair_rmse",
            "pooled_mae",
            "frames_le100",
            "pooled_mae_le100",
        ],
        methods,
    )
    table(
        dest / "public-contrasts.csv",
        [
            "panel",
            "left",
            "right",
            "metric",
            "mean",
            "better_fraction",
            "pair_low",
            "pair_high",
            "monomer_low",
            "monomer_high",
        ],
        intervals,
    )
    table(
        dest / "public-bins.csv",
        [
            "panel",
            "model",
            "bin",
            "frames",
            "pooled_mae",
            "pol_pooled_mae",
            "contribution_to_gap_vs_pol",
        ],
        bins,
    )
    return summaries


def unpack(dest, source, token):
    if digest(source) != token:
        raise ValueError("Expected the verified confirmation report")
    dest.mkdir()
    with ZipFile(source) as z:
        for name in z.namelist():
            if Path(name).name != name or name in (".", ".."):
                raise ValueError("Unexpected archive path")
            (dest / name).write_bytes(z.read(name))
    names = {
        s: d
        for d, s in [line.split("  ", 1) for line in (dest / "SHA256SUMS").read_text().splitlines()]
    }
    if stage.hash_tree(dest) != dict(names, SHA256SUMS=digest(dest / "SHA256SUMS")):
        raise ValueError("Changed file in confirmation archive")
    return read(dest / "results.json")


def build(a):
    dest = a.dest
    dest.mkdir()
    traces, sign = curves(dest, a.model)
    stamps = dict(fig=a.fig, des=a.des)
    public = historical(dest, a.root, stamps)
    confirmation = unpack(dest / "confirmation", a.report, a.stamp)
    info = dict(
        traces=traces,
        public=public,
        names=NAMES,
        independent=confirmation["tables"]["all"],
        preferred=confirmation["preferred"],
        model=sign["model"],
    )
    sign.update(
        public=stamps, report=a.stamp, protocol_public=replay.SPEC, program=digest(Path(__file__))
    )
    save(dest / "sources.json", sign)
    payload = json.dumps(info, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    html = (
        (HERE / "study.html.in")
        .read_text()
        .replace("__JS__", (HERE / "study.js").read_text())
        .replace("__DATA__", payload)
    )
    (dest / (STEM + ".html")).write_text(html)
    (dest / "README.md").write_text((HERE / "READER.md").read_text())
    save(dest / "historical.json", public)
    print(stage.archive(dest, a.out)["archive"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "model", "report", "dest", "out"):
        p.add_argument(k, type=Path)
    for k in ("fig", "des", "stamp"):
        p.add_argument("--" + k, required=True)
    build(p.parse_args())
