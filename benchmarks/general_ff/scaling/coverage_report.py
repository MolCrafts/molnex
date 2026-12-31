"""Stratify the entire non-training side and compare with the balanced and historical sets."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from large_data import verified
from report import paired
from train import read_json, save_json

SYMBOLS = ("H", "B", "C", "N", "O", "F", "Si", "P", "S", "Cl", "Br", "I")


def read_all(root):
    folder = root / "analysis/coverage"
    meta = read_json(folder / "manifest.json")
    shards = []
    for i in range(8):
        with np.load(verified(folder, f"{i}.npz", meta["parts"][str(i)])) as raw:
            shards.append(raw["results"])
    data = np.concatenate(shards)
    if (
        len(data) != 643430
        or len(np.unique(data["uid"])) != 643430
        or len(np.unique(data["group"])) != 120830
        or not np.isfinite(data["scores"]).all()
        or not np.isfinite(data["q_rmse"]).all()
        or int(data["qm"].sum()) != 1010
        or meta["elements"] != [1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53]
    ):
        raise ValueError("Incomplete or invalid scores")
    order = hashlib.sha256()
    for uid in data["uid"]:
        order.update(bytes(uid) + b"\n")
    if meta["order"] != order.hexdigest():
        raise ValueError("Wrong coverage ordering")
    return meta, data


def compare_rows(root, meta, data):
    held = root / "analysis"
    info = read_json(held / "held_report.json")
    if info["models"] != meta["models"]:
        raise ValueError("Wrong held checkpoint")
    fields = meta["fields"]
    checks = {}
    index = {u.decode(): i for i, u in enumerate(data["uid"])}
    for tag, path, total in [
        ("balanced", verified(held, "held_records.jsonl.gz", info["records"]), 12552),
        ("historical", root / "projection-b5x-b5all.jsonl.gz", 14450),
    ]:
        matched = 0
        errors = []
        with gzip.open(path, "rt") as f:
            for line in f:
                row = json.loads(line)
                i = index[row["uid"]]
                if data["group"][i].decode() != row["group"] or data["net"][i] != row["net"]:
                    raise ValueError("Different graph")
                if tag == "historical" and int(data["tag"][i]) != meta["tags"].index("historic"):
                    raise ValueError("Wrong historical slice")
                labels = [k for k in fields if k in row["scores"]]
                if len(labels) != (7 if tag == "balanced" else 5):
                    raise ValueError(f"Columns disagree {labels}")
                expected = np.array([row["scores"][k] for k in labels])
                actual = data["scores"][i, [fields.index(k) for k in labels]]
                errors.append(float(np.abs(actual - expected).max()))
                matched += 1
        if matched != total or max(errors) > 1e-7:
            raise ValueError((tag, matched, max(errors)))
        checks[tag] = dict(molecules=matched, max_error=max(errors))
    return checks


def categories(data, tags):
    net = data["net"]
    n = data["n"]
    yield "all", np.ones(len(data), bool)
    yield "neutral", net == 0
    yield "positive", net > 0
    yield "negative", net < 0
    yield "single_positive", net == 1
    yield "single_negative", net == -1
    yield "multivalent", np.abs(net) > 1
    yield "small", n <= 18
    yield "medium", (n >= 19) & (n <= 34)
    yield "large", n > 34
    yield "qm_scaffolds", data["qm"]
    yield "outside_qm", ~data["qm"]
    for i, t in enumerate(tags):
        yield t, data["tag"] == i
    for i, k in enumerate(SYMBOLS):
        yield "with_" + k, data["elements"] & (1 << i) != 0
    for q in np.unique(net):
        yield f"net_{q}", net == q


def aggregate(meta, data):
    groups = {}
    fields = meta["fields"]
    scores = data["scores"]
    for name, mask in categories(data, meta["tags"]):
        if not mask.any():
            continue
        y = scores[mask]
        g = data["group"][mask]
        mean = y.mean(0)
        quant = np.quantile(y, [0.5, 0.9, 0.99], axis=0)
        maximum = y.max(0)
        stats = dict(
            molecules=int(mask.sum()),
            scaffolds=len(np.unique(g)),
            metrics={
                k: dict(
                    mean=mean[i].tolist(),
                    median=quant[0, i].tolist(),
                    p90=quant[1, i].tolist(),
                    p99=quant[2, i].tolist(),
                    maximum=maximum[i].tolist(),
                )
                for i, k in enumerate(fields)
            },
            average_q_rmse=data["q_rmse"][mask].mean(0).tolist(),
        )
        main = y[:, fields.index("b5all_body"), :2]
        delta = np.column_stack([main - y[:, fields.index(k), :2] for k in ("b5x_body", "mbis")])
        stats["fraction_better"] = (delta < 0).mean(0).tolist()
        if name in ("all", "neutral", "positive", "negative", "multivalent"):
            stats["paired"] = paired(delta, g)
        groups[name] = stats
        print(name, stats["molecules"], mean[[0, 1, 2], :2].round(5).tolist(), flush=True)
    return groups


def failures(meta, data):
    main = data["scores"][:, meta["fields"].index("b5all_body")]
    prior = data["scores"][:, meta["fields"].index("b5x_body")]
    out = {}
    for k, y in (
        ("esp", main[:, 0]),
        ("dipole", main[:, 1]),
        ("esp_regression", main[:, 0] - prior[:, 0]),
        ("dipole_regression", main[:, 1] - prior[:, 1]),
    ):
        ids = np.argsort(-y, kind="stable")[:25]
        out[k] = [
            dict(
                uid=data["uid"][i].decode(),
                group=data["group"][i].decode(),
                net=int(data["net"][i]),
                n=int(data["n"][i]),
                elements=[e for j, e in enumerate(SYMBOLS) if data["elements"][i] & (1 << j)],
                scores={
                    key: v.tolist()
                    for key, v in zip(meta["fields"], data["scores"][i], strict=True)
                },
            )
            for i in ids
        ]
    return out


def report(root):
    meta, data = read_all(root)
    out = dict(
        meta=meta,
        checks=compare_rows(root, meta, data),
        comparison_columns=["ESP vs B5x", "D vs B5x", "ESP vs MBIS", "D vs MBIS"],
        groups=aggregate(meta, data),
        tails=failures(meta, data),
    )
    save_json(out, root / "analysis/coverage_report.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    report(parser.parse_args().root)
