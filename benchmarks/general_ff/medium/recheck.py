"""Audit exported Medium evidence using only Python and NumPy.

This re-aggregates per-conformer predictions, including paired confidence intervals.
It does not repeat training, quantum chemistry or MD integration.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

if __package__:
    from .telemetry import read as device_records
else:
    from telemetry import read as device_records

ROUTES = (("b8m", "b7s"), ("b8m_full", "b5all_full"))
PRIMARY = "4eb2ca275cc7622982178de1d0bf80885ccdcf1baea85c6df0108fce60c9e8a7"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(p, h=None):
    data = p.read_bytes()
    if h is not None:
        require(hashlib.sha256(data).hexdigest() == h, f"Wrong SHA-256 for {p}")
    return json.loads(data)


def check(p, h):
    with p.open("rb") as stream:
        require(hashlib.file_digest(stream, "sha256").hexdigest() == h, f"Wrong SHA-256 for {p}")


def model(root, scripts):
    a = root / "analysis"
    f = load(a / "frozen.json")
    exp = root / "runs" / f["trial"]
    cal = root / "calibration" / f["trial"]
    release = load(exp / "complete.json", f["header"])
    review = load(cal / "review.json", f["review"])
    sign = load(cal / "signoff.json", review["signoff"])
    for k, h in sign["evidence"].items():
        check(cal / k, h)
    cfg = load(cal / "config.json")
    for k, h in cfg["code"].items():
        check(scripts / k, h)
    config = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
    require(
        cfg["epochs"] == 8
        and cfg["train_count"] == 2_438_720
        and cfg["validation_count"] == 14_450
        and f["key"] == config == release["key"] == sign["key"] == review["key"]
        and f["parameters"] == 37_689_356 == cfg["parameters"]
        and release["weights_sha256"] == f["source"]
        and review["decision"] == sign["decision"] == "GO"
        and cfg["accelerator"] == "NVIDIA A100 80GB PCIe",
        "Mismatch in approved configuration",
    )
    manifest = load(root / "shards/b8m/manifest.json", f["manifest"])
    require(
        len(manifest["files"]) == 19 and manifest["source"] == f["source"], "Wrong model shards"
    )
    history = exp / "metrics.jsonl"
    check(history, f["history"])
    records = [json.loads(line) for line in history.read_text().splitlines()]
    require(
        [r["step"] for r in records] == list(range(0, 36921, 4615))
        and all(r["seen"] == cfg["train_count"] for r in records[1:]),
        "Missing updates or epochs",
    )
    stats = f["training"]
    np.testing.assert_allclose(
        [r["score"] for r in records],
        np.array([r["val"] for r in records]) @ [cfg["weights"][k] for k in stats["metric_names"]],
        rtol=0,
        atol=1e-10,
    )
    rows = records[1:]
    t = [r["device"] for r in rows]
    utilization = np.average(
        [v["metrics"]["utilization.gpu"]["mean"] for v in t], weights=[v["samples"] for v in t]
    )
    rate = np.average([r["molecules_per_second"] for r in rows], weights=[v["seconds"] for v in t])
    peak = max(r["peak_bytes"] for r in rows)
    np.testing.assert_allclose(
        [stats["utilization"], stats["throughput"], stats["peak_gib"]],
        [utilization, rate, peak / 2**30],
        atol=1e-9,
        rtol=0,
    )
    require(
        peak < 0.8 * cfg["device_bytes"] and stats["examples"] == 8 * cfg["train_count"],
        "Training envelope exceeded",
    )
    print("B8-M", f["source"], "epochs", len(rows), "steps", rows[-1]["step"])
    print(
        "averages",
        round(utilization, 2),
        "% GPU",
        round(rate, 1),
        "mol/s. Peak",
        round(peak / 2**30, 3),
        "GiB",
    )
    return f


def comparison(pair, primary, expected, decisions):
    # The selected primary panel has one observation per scaffold. Sort lexicographically
    # and draw indices in independent blocks. Paired means are unweighted by atom count.
    left, right = pair
    name = left + "-minus-" + right
    x = np.array(
        [[r["scores"][m][:2] for m in pair] for r in sorted(primary, key=lambda r: r["group"])]
    )
    diff = x[:, 0] - x[:, 1]
    rng = np.random.default_rng(137)
    boot = np.empty((4096, 2))
    for i in range(0, 4096, 128):
        take = rng.integers(0, len(x), size=(128, len(x)))
        boot[i : i + 128] = diff[take].mean(axis=1)
    ci = np.quantile(boot, [0.025, 0.975], axis=0)
    target = expected["paired"][name]
    require(target["replicates"] == len(boot), "Invalid resampling count")
    np.testing.assert_allclose(
        [diff.mean(axis=0), *ci],
        [target[k] for k in ("mean", "lower", "upper")],
        rtol=0,
        atol=1e-11,
    )
    verdict = dict(esp=bool(ci[1, 0] < 0), dipole=bool(ci[1, 1] < 0), both=bool(np.all(ci[1] < 0)))
    require(decisions[name] == verdict, "Different registered decision for " + name)
    print(
        name,
        "difference",
        diff.mean(axis=0).round(6).tolist(),
        "95%",
        ci.round(6).tolist(),
        verdict,
    )


def molecules(root, f):
    d = root / "analysis"
    path = d / "molecular.json"
    summary = load(path)
    refs = load(d / "references.json", summary["references"])["references"]
    first = load(d / "primary-references.json", PRIMARY)
    require(
        first == {k: r for k, r in refs.items() if r["subset"] == "primary"},
        "Primary references changed",
    )
    rows = load(d / "molecular-records.json", summary["individual"])
    sizes = {"primary": 576, "stress": 160, "legacy": 288, "alternate": 96, "challenge": 160}
    require(
        Counter(r["subset"] for r in rows) == sizes
        and len(set(r["key"] for r in rows)) == 1280
        and {r["key"] for r in rows} == set(refs)
        and len({r["group"] for r in rows}) == 1184
        and summary["source"] == f["source"]
        and sum(v["points"] for v in refs.values()) == summary["points"],
        "Panel mismatch",
    )
    for subset, n in sizes.items():
        block = [r for r in rows if r["subset"] == subset]
        g = summary["groups"][subset]
        require(g["molecules"] == n == len({r["group"] for r in block}), "Duplicate scaffold")
        for arm, result in g["metrics"].items():
            obs = np.array([v["scores"][arm] for v in block])
            require(
                obs.shape == (n, 5) and np.isfinite(obs).all() and (obs >= 0).all(),
                "Invalid scores",
            )
            np.testing.assert_allclose(
                [obs.mean(0), np.median(obs, axis=0), np.quantile(obs, 0.9, axis=0), obs.max(0)],
                [result[k] for k in ("mean", "median", "p90", "maximum")],
                atol=1e-10,
                rtol=0,
            )
        if subset == "primary":
            require(
                len(Counter(r["band"] for r in block)) == 6
                and set(Counter(r["band"] for r in block).values()) == {96},
                "Wrong strata",
            )
            for pair in ROUTES:
                comparison(pair, block, g, summary["decisions"])
    for name in ("point_bounds", "residuals"):
        analysis = load(d / (name + ".json"))
        check(path, analysis["report"])
        for group in analysis["groups"].values():
            if name == "point_bounds":
                for score in group.values():
                    fractions = score["fraction_b8m_squared"]
                    if fractions:
                        np.testing.assert_allclose(sum(fractions.values()), 1, atol=1e-9, rtol=0)
            else:
                for arm in group["arms"].values():
                    for r in arm.values():
                        np.testing.assert_allclose(
                            r["model_to_source"] + r["source_to_qm"] + r["interaction"],
                            r["model_to_qm"],
                            rtol=1e-11,
                            atol=1e-10,
                        )
    print("checked", len(rows), "frames", summary["points"], "ESP points")


def run(folder, kit):
    root = folder / "evidence"
    f = model(root, folder / "benchmarks/general_ff")
    observed = device_records(root)
    metrics = load(root / "analysis/telemetry.json")
    require(observed["source"] == metrics["source"], "Different telemetry")
    for scope in ("training", "process", "post_training"):
        for k, x in observed[scope].items():
            np.testing.assert_allclose(x, metrics[scope][k], rtol=1e-11, atol=1e-10)
    molecules(root, f)
    selected = load(root / "analysis/selected.json")
    require(
        selected["checks"] == 9472
        and selected["manifest"] == f["manifest"]
        and max(selected["max_error"], selected["charge_error"]) <= 1e-10,
        "Failed static equivalence",
    )
    jobs = load(root / "analysis/resources.json")
    require(
        jobs["released"]
        and jobs["peak_gpus"] == 1
        and all(
            v["released"] and v["retention_minutes"] == [1, 1] and v["pods"] == ["Deleted"]
            for v in jobs["jobs"]
        ),
        "Incomplete cleanup",
    )
    stream = load(root / "stream/mlow/summary.json")
    for k, h in stream["runs"].items():
        check(root / "stream/mlow" / (k + ".json"), h)
    check(root / "stream/mlow/grouped.json", stream["grouped"]["summary"])
    check(root / "coverage/manifest.json", load(root / "coverage/report.json")["manifest"])
    table = load(root / "table/native-check/verification.json")
    require(
        table["atoms"] == 7800
        and set(table["runs"]) == {"effective", "point"}
        and all(
            a["charges"] <= 1e-10 and max(a["energy"], a["forces"]) <= 1e-8
            for a in table["runs"].values()
        ),
        "Native table mismatch",
    )
    print("verified", selected["checks"], "subnet outputs and", len(jobs["jobs"]), "released jobs")
    if kit:
        m = kit / "weights/b8m"
        ledger = load(m / "manifest.json", f["manifest"])
        for k, r in ledger["files"].items():
            check(m / k, r["sha256"])
        check(
            kit / "weights/response.pt",
            "5456421a81d8f0c69233416baa1fcc0ddec6d727914b761970150256ca5252ad",
        )
        print("verified all 19 model files and the separate response head")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--kit", type=Path)
    a = p.parse_args()
    run(a.folder, a.kit)
