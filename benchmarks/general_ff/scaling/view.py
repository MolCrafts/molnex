"""Make an offline, read-only experiment viewer from the signed run and its diagnostics."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def summary(groups, pair="b5all_body-minus-b5x_body"):
    return {
        k: dict(
            n=v["molecules"],
            g=v.get("scaffolds"),
            stats=v["metrics"],
            effect=v.get("paired", {}).get(pair) if "scaffolds" not in v else v.get("paired"),
        )
        for k, v in groups.items()
        if isinstance(v, dict) and "metrics" in v
    }


def curves(path):
    logs = [json.loads(line) for line in path.read_text().splitlines()]
    return [dict(step=r["step"], epoch=r["epoch"], val=r["val"]) for r in logs if "epoch" in r]


def bulk(root, arm):
    r = read(root / f"analysis/bulk/{arm}/checks.json")
    d = r["dynamics"]
    n = r["atoms"]
    if n != 7800 or r["molecules"] != 1000 or d["max_charge_change"] > 1e-12:
        raise ValueError("Wrong bulk geometry")
    return dict(
        delta=r["static"]["delta_kcal_per_atom"],
        force=r["static"]["force_rms"],
        drift=d["max_abs_drift_kcal_per_atom"],
        q=d["max_charge_change"],
        nve=[
            [(p[0] - d["steps_each"]) * d["step_fs"], (p[4] - d["nve"][0][4]) / n] for p in d["nve"]
        ],
        temp=[[p[0] * d["step_fs"], p[1]] for p in d["nvt"] + d["nve"][1:]],
    )


def molecules(panel, rows):
    return {
        r["uid"]: dict(
            z=r["z"],
            x=r["x"],
            alt=r["alt"]["x"] if r["alt"] else None,
            bonds=r["graph"]["pairs"],
            q=rows["charges"][r["uid"]],
        )
        for r in panel["records"]
    }


def restart(root, arm):
    data = read(root / f"analysis/restart/{arm}/checks.json")
    minimum = data["relax"]
    fine, coarse = data["fine"], data["coarse"]
    if (
        data["data"] != digest(root / f"bulk/{arm}/system.data")
        or data["atoms"] != 7800
        or minimum["stopping"] != "force tolerance"
        or minimum["max_force"] > 0.2
        or data["duration_fs"] != 1000
        or fine["initial_sha256"] != coarse["initial_sha256"]
        or max(fine["max_drift"], coarse["max_drift"]) >= 0.002
    ):
        raise ValueError("Incomplete or mismatched restart test")
    return dict(
        fire=minimum["fire_iterations"],
        cg=minimum["cg_iterations"],
        polish=minimum.get("polish_iterations", 0),
        maxforce=minimum["max_force"],
        ratio=data["ratio"],
        **{
            key: dict(
                maximum=data[key]["max_drift"],
                series=list(enumerate(data[key]["drift_kcal_per_atom"])),
            )
            for key in ("fine", "coarse")
        },
    )


def collect(root, progress=False):
    dst = root / "analysis"
    training = read(root / "training.json")
    if digest(root / "training.json") != (root / "training.sha256").read_text().split()[0]:
        raise ValueError("Training manifest mismatch")
    histories = {k: curves(root / f"runs/{k}/metrics.jsonl") for k in ["b5x", "b5all"]}
    n = len(histories["b5all"])
    if len(histories["b5x"]) != 32 or not (1 <= n <= 32) or (not progress and n != 32):
        raise ValueError("Incomplete history")
    for curve in histories.values():
        if [r["epoch"] for r in curve] != list(range(1, len(curve) + 1)):
            raise ValueError("Duplicate or missing training epoch")
    audit = read(dst / "qm-audit.json")
    data = dict(
        progress=progress,
        count=training["count"],
        counts=training["counts"],
        curves=histories,
        sign=audit["source_mean"],
        probes=audit["probe_counts"],
        bulk={k: bulk(root, k) for k in ["original", "b5x"]},
        unique=read(dst / "unique-b5x.json"),
    )
    if progress:
        return data

    s = read(dst / "scale_report.json")
    if (
        s["references"] != audit["references"]
        or digest(dst / "scale_records.json") != s["records"]
        or digest(root / "external/panel.json") != s["panel"]
        or s["models"]["b5all"] != digest(root / "runs/b5all/model.pt")
        or s["models"]["b5x"] != training["b5x"]
    ):
        raise ValueError("Evaluation provenance mismatch")
    r = read(dst / "scale_records.json")
    panel = read(root / "external/panel.json")
    held = read(dst / "held_report.json")
    cover = read(dst / "coverage_report.json")
    data["bulk"]["b5all"] = bulk(root, "b5all")
    if (
        held["models"] != s["models"]
        or cover["meta"]["models"] != s["models"]
        or len(r["records"]["base"]) != 192
        or len(r["records"]["alt"]) != 48
        or held["all"]["molecules"] != 12552
        or cover["groups"]["all"]["molecules"] != 643430
    ):
        raise ValueError("Invalid matched reports")
    data.update(
        restart={k: restart(root, k) for k in data["bulk"]},
        decision=s["primary"],
        metrics=dict(
            base=summary(s["base"]),
            alt=summary(s["alt"]),
            balanced=summary(held),
            population=summary(cover["groups"]),
        ),
        checks=s["checks"],
        records=r["records"],
        molecules=molecules(panel, r),
        identifiers=s["models"],
        throughput=read(root / "specialized/b5all/performance.json"),
    )
    return data


def make(root, destination, progress=False):
    data = collect(root, progress)
    tpl = Path(__file__).with_name("view.html.in").read_text()
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    destination.write_text(tpl.replace("__REPORT_DATA__", payload.replace("<", r"\u003c")))
    print(destination, digest(destination))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--progress", action="store_true")
    args = p.parse_args()
    make(args.root, args.output, args.progress)
