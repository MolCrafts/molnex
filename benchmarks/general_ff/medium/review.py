"""Rebuild the offline Medium report from a verified run and the unpacked weight kit."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROUTES = ("b8m-minus-b7s", "b8m_full-minus-b5all_full")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path, expected=None):
    if expected is not None and digest(path) != expected:
        raise ValueError(path)
    return json.loads(path.read_bytes())


def training(root, frozen):
    base = root / "calibration" / frozen["trial"]
    telemetry = read(root / "analysis/telemetry.json")
    (process,) = (root / "telemetry").glob("b8m2-train-*/samples.csv")
    if (
        telemetry["source"] != digest(process)
        or telemetry["training"]["peak_mib"] != frozen["training"]["sampled_mib"]
        or telemetry["training"]["samples"] != frozen["training"]["samples"]
    ):
        raise ValueError("Changed device samples")
    history = root / "runs" / frozen["trial"] / "metrics.jsonl"
    if digest(history) != frozen["history"]:
        raise ValueError("Wrong training log")
    rows = [json.loads(line) for line in history.read_text().splitlines()]
    if [row["step"] for row in rows] != list(range(0, 36921, 4615)):
        raise ValueError("Missing epochs")
    cfg = read(base / "config.json")
    perf = read(base / "performance.json")
    capacity = [
        dict(atoms=p["capacity"], rate=p["molecules_per_second"], peak=p["peak_bytes"] / 2**30)
        for p in perf
        if p["group"] == "mixed"
    ]
    return dict(
        training=frozen["training"],
        telemetry=telemetry,
        accelerator=cfg["accelerator"],
        batch=cfg["batch"]["atom_cap"],
        cases=cfg["train_count"],
        validation=cfg["validation_count"],
        sizes=capacity,
        trainable=frozen["trainable"],
        stamp=frozen["manifest"],
        hash=frozen["source"],
        metrics=[
            dict(step=r["step"], val=r["val"], p90=r["val_p90"], score=r["score"]) for r in rows
        ],
    )


def sliced(root, kit, frozen):
    directory = kit / "weights/b8m"
    m = read(directory / "manifest.json", frozen["manifest"])
    for file, item in m["files"].items():
        if (
            digest(directory / file) != item["sha256"]
            or (directory / file).stat().st_size != item["bytes"]
        ):
            raise ValueError("Invalid file " + file)
    record = read(kit / "proof/response.json")
    extra = record["subnetwork"]
    selected = read(root / "analysis/selected.json")
    if (
        m["source"] != frozen["source"]
        or m["step"] != 36920
        or record["weight_manifest"] != frozen["manifest"]
        or selected["manifest"] != frozen["manifest"]
        or selected["source"] != frozen["source"]
        or selected["checks"] != 9472
        or selected["max_error"] > 1e-10
        or digest(kit / "weights/response.pt") != record["learned_response"]
    ):
        raise ValueError("Unexpected model release")
    files = {k: {f: v[f] for f in ("parameters", "bytes")} for k, v in m["files"].items()}
    response = dict(bytes=extra["response_bytes"], parameters=extra["response_parameters"])
    cpu = read(root / "analysis/cpu.json")
    cli = read(root / "analysis/cli-cost.json")
    change = read(root / "analysis/loader-cost.json")
    receipt = digest(kit / "proof/box-table-effective.json")
    if (
        cli["rounds"] != 5
        or len(change["pairs"]) != 6
        or change["optimized"] != digest(kit / "src/medium/shards.py")
        or any(row["proof"] != receipt for pair in change["pairs"] for row in pair.values())
        or any(cli["results"][k]["proof"] != receipt for k in ("table", "sliced"))
    ):
        raise ValueError("Different CLI protocols")
    if cpu["manifest"] != frozen["manifest"] or cpu["threads"] != 1:
        raise ValueError("Wrong export comparison")
    if sum(v["parameters"] for v in files.values()) != frozen["parameters"]:
        raise ValueError("Wrong parameter count")
    return dict(
        elements=m["elements"],
        files=files,
        parameters=frozen["parameters"],
        bytes=m["all_bytes"],
        extra=response,
        checks=selected["checks"],
        combinations=selected["combinations"],
        max_error=selected["max_error"],
        charge_error=selected["charge_error"],
        cpu=cpu,
        cli=cli["results"],
        loader=change["summary"],
    )


def independent(root, source):
    path = root / "analysis/molecular.json"
    m = read(path)
    bounds = read(root / "analysis/point_bounds.json")
    residuals = read(root / "analysis/residuals.json")
    if (
        bounds["report"] != digest(path)
        or residuals["report"] != digest(path)
        or source != m["source"]
        or m["count"] != 1280
        or m["individual"] != digest(root / "analysis/molecular-records.json")
        or m["references"] != digest(root / "analysis/references.json")
        or m["tables"]["selected"] != digest(root / "analysis/selected.pt")
        or m["numpy_error"] > 1e-9
    ):
        raise ValueError("Incomplete molecular validation")
    groups = {}
    for name, block in m["groups"].items():
        if name.startswith("challenge/"):
            continue
        groups[name] = dict(
            n=block["molecules"],
            metrics=block["metrics"],
            paired={k: block["paired"][k] for k in ROUTES},
        )
    for k in ROUTES:
        if m["decisions"][k]["both"] != (max(groups["primary"]["paired"][k]["upper"]) < 0):
            raise ValueError("Verdict inconsistent with registered decision")
    broad = read(root / "coverage/report.json")["groups"]["all"]
    if broad["n"] != 643430 or groups["primary"]["n"] != 576 or groups["stress"]["n"] != 160:
        raise ValueError("Wrong test panel size")
    return dict(
        groups=groups,
        columns=m["columns"],
        n=m["count"],
        points=m["points"],
        checks=m["scores"],
        decisions=m["decisions"],
        bounds=bounds["groups"],
        residuals=residuals["groups"],
        numpy=m["numpy_error"],
        broad=broad,
    )


def native(root, frozen):
    contacts = read(root / "contacts/report.json")
    matches = read(root / "matched/analysis/report.json")
    trace = read(root / "matched/analysis/trace.json")
    if (
        trace["source"] != digest(root / "matched/analysis/report.json")
        or len(trace["records"]) != 440
    ):
        raise ValueError("Wrong matched-geometry trace")
    dimer = read(root / "matched/native/verification.json")
    engines = read(root / "periodic/exports.json")
    time = read(root / "periodic/analysis/timing/report.json")
    runs = read(root / "periodic/analysis/dynamics/verification.json")["simulations"]
    table = read(root / "table/native-check/verification.json")
    if (
        dimer["report"] != digest(root / "matched/analysis/report.json")
        or dimer["frames"] != 1320
        or contacts["sites"] != digest(root / "contacts/sites.json")
        or read(root / "contacts/sites.json")["source"] != frozen["source"]
        or set(engines) != set(runs)
        or len(runs) != 4
    ):
        raise ValueError("Mismatched native inputs")
    for k, v in engines.items():
        if (
            v["subnetwork"]["manifest"] != frozen["manifest"]
            or v["export"] != time["cases"][k]["export"]
            or v["inferences"] != 4
            or v["inference_batches"] != 1
            or v["molecules"] != 1000
        ):
            raise ValueError("Export and timing differ")
    return dict(
        contacts={k: contacts[k]["main"] for k in ("scan", "external")},
        matched=matches["pair_means"],
        trace=trace,
        geometry=matches["groups"]["all"],
        dimer=dimer["maximum"],
        timing=time,
        runs=runs,
        compare=table["runs"],
        static=read(root / "periodic/analysis/static/verification.json")["spline_comparison"],
        bytes={k: e["native_bytes"] for k, e in engines.items()},
    )


def small_memory(folder):
    summary = read(folder / "summary.json")
    runs = {k: read(folder / (k + ".json"), summary["runs"][k]) for k in ("serial", "prefetch")}
    runs["grouped"] = read(folder / "grouped.json", summary["grouped"]["summary"])
    details = {}
    for k, v in runs.items():
        if v["steps"] != 256:
            raise ValueError("Expected 256 updates")
        details[k] = dict(
            peak=v["peak_bytes"] / 2**30,
            reserved=v["reserved_bytes"] / 2**30,
            rate=v["molecules_per_s"],
            ratio=v["throughput_ratio"],
            gap=v["maximum_deviation"],
        )
    return dict(summary=summary, tests=details)


def payload(root, kit, stream):
    frozen = read(root / "analysis/frozen.json")
    return dict(
        model=training(root, frozen),
        slices=sliced(root, kit, frozen),
        qm=independent(root, frozen["source"]),
        md=native(root, frozen),
        low=small_memory(root / "stream" / stream),
        jobs=read(root / "analysis/resources.json"),
    )


def save(report, dest):
    raw = json.dumps(report, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    safe = raw.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    template = Path(__file__).with_name("medium.html.in").read_text()
    if template.count("__MEDIUM_DATA__") != 1:
        raise ValueError("Missing dashboard payload")
    dest.write_text(template.replace("__MEDIUM_DATA__", safe))
    dest.with_suffix(".json").write_text(raw + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "kit", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--stream", default="mlow")
    a = p.parse_args()
    save(payload(a.root, a.kit, a.stream), a.output)
