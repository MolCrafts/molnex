"""Use only NumPy and Python to verify the Medium reference-geometry evidence."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import statistics
from collections import Counter
from pathlib import Path

import numpy as np

if __package__:
    from conditioned.registry import RELEASE
    from medium.telemetry import derive
else:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from conditioned.registry import RELEASE
    from medium.telemetry import derive

BASE = "7d3c23ff063f3e698abfaafdf85b65029cdc57fcb1ec7af04050b9cb4ac9566c"
COUNTS = {
    "small": 48,
    "primary": 432,
    "large": 48,
    "old_primary": 576,
    "old_stress": 160,
    "legacy": 288,
    "alternate": 96,
    "challenge": 160,
}
DIAGNOSTICS = {"primary", "small", "large"}


def require(test, name):
    if not test:
        raise ValueError(name)


def check(p, h):
    with p.open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == h, "Wrong SHA-256 " + p.name)


def read(path, stamp=None):
    if stamp is not None:
        check(path, stamp)
    return json.loads(path.read_bytes())


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-11, equal_nan=False)


def training(root, scripts):
    f = read(root / "analysis/frozen.json")
    cal = root / "calibration/b8mg"
    exp = root / "runs/b8mg"
    review = read(cal / "review.json")
    signed = read(cal / "signoff.json", review["signoff"])
    for k, h in signed["evidence"].items():
        check(cal / k, h)
    cfg = read(cal / "config.json")
    for k, h in cfg["code"].items():
        check(scripts / k, h)
    key = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
    final = read(exp / "complete.json")
    require(
        f["key"] == key == review["key"] == signed["key"] == final["key"]
        and f["parents"] == final["parents"] == {"b8m2": BASE}
        and (f["source"], key, f["step"]) == RELEASE
        and cfg["accelerator"] == "NVIDIA A100 80GB PCIe"
        and review["gpu"] == 1
        and signed["decision"] == review["decision"] == "GO"
        and cfg["epochs"] == 4
        and cfg["train_count"] == 2438720
        and cfg["validation_count"] == 14450
        and f["parameters"] == cfg["parameters"] == 37404943
        and f["trainable"] == cfg["trainable"] == 180495
        and final["step"] == review["steps"] == 18460
        and final["weights_sha256"] == f["source"],
        "Inconsistent sign-off, model or training sizes",
    )
    check(root / "initial-spec.md", cfg["protocol"])
    history = exp / "metrics.jsonl"
    check(history, f["history"])
    rows = [json.loads(l) for l in history.read_text().splitlines()]
    require(
        [r["step"] for r in rows] == list(range(0, 18461, 4615))
        and all(r["seen"] == 2438720 and r["steps_in_window"] == 4615 for r in rows[1:]),
        "Epoch coverage",
    )
    for r in rows + [final["train"], final["validation"]]:
        require(0 <= max(r["tie"], r["drift"]) <= 1e-10, "Charge or equivalence violation")
        close(np.dot(r["val"], [0.5, 2.0, 0.0, 0.5]), r["score"])
    s = f["summary"]
    close(s["initial"], rows[0]["val"])
    close(s["final"], final["validation"]["val"])
    close(s["final"], rows[-1]["val"])
    t = sum(r["device"]["seconds"] for r in rows[1:])
    close([s["seconds"], s["molecules_s"], s["atoms_s"]], [t, 4 * 2438720 / t, 4 * 75527775 / t])
    require(s["peak_bytes"] == max(r["peak_bytes"] for r in rows[1:]), "Peak allocation changed")
    (file,) = (root / "telemetry").glob("b8mg-train-*/samples.csv")
    observed = derive(file, rows)
    for k, v in observed.items():
        if isinstance(v, dict):
            for key, number in v.items():
                close(number, f["device"][k][key])
        elif isinstance(v, str):
            require(f["device"][k] == v, "Training time series mismatch")
        else:
            close(v, f["device"][k])
    print(
        "A100",
        len(rows) - 1,
        "epochs",
        round(s["molecules_s"], 1),
        "mol/s",
        round(observed["training"]["mean_utilization"], 2),
        "%",
    )
    return f


def usage(root, f):
    summary = read(root / "analysis/usage.json")
    jobs = summary["jobs"]
    require(
        summary["all_deleted"]
        and set(jobs) == {"gfit", "gcal", "gqm"}
        and f["job"] == jobs["gfit"]["id"],
        "Resources not released",
    )
    durations = {}
    for tag, v in jobs.items():
        require(
            v["phase"] == ["Deleted"]
            and v["state"] == "FINISHED"
            and v["verified"]
            and v["ttl_minutes"] == [1, 1]
            and v["gpu"] == int(tag != "gqm"),
            "Job did not complete",
        )
        begin, end, stop = (dt.datetime.fromisoformat(v[k]) for k in ("start", "end", "finish"))
        require(begin < end <= stop, "Invalid job chronology")
        durations[tag] = (stop - begin).total_seconds()
        close(
            [(end - begin).total_seconds(), (stop - end).total_seconds()],
            [v["execution_seconds"], v["retained_seconds"]],
        )
    require(jobs["gcal"]["finish"] <= jobs["gfit"]["start"], "Concurrent accelerators")
    hours = (durations["gfit"] + durations["gcal"]) / 3600
    close(
        [hours, durations["gqm"] * 96 / 3600, hours + summary["base_gpu_hours"]],
        [summary["gpu_hours"], summary["cpu_job_core_hours"], summary["cumulative_gpu_hours"]],
    )
    print("Jobs released", round(hours, 5), "extra GPU hours")


def bootstrap(diff, groups):
    require(
        len(groups) > 0
        and len(groups) == len(set(groups)) == len(diff)
        and diff.shape == (len(diff), 2)
        and np.isfinite(diff).all(),
        "Expect one valid record per scaffold",
    )
    rng = np.random.default_rng(137)
    x = diff[np.argsort(groups)]
    values = np.empty((4096, 2))
    for offset in range(0, 4096, 128):
        draw = rng.integers(len(x), size=(128, len(x)))
        values[offset : offset + 128] = x[draw].mean(1)
    return np.quantile(values, [0.025, 0.975], axis=0)


def aggregate(block, expected):
    require(len(block) == expected["count"], "Group coverage")
    keys = {k for k in expected["metrics"]}
    items = {m: np.array([r["scores"][m] for r in block]) for m in keys}
    for name, rows in (
        ("metrics", items),
        (
            "changes",
            {key: np.array([r["changes"][key] for r in block]) for key in expected["changes"]},
        ),
    ):
        for key, x in rows.items():
            require(
                x.shape == (len(block), 5 if name == "metrics" else 3)
                and np.isfinite(x).all()
                and (x >= 0).all(),
                "Invalid observations",
            )
            close(
                [x.mean(0), np.median(x, axis=0), np.quantile(x, 0.9, axis=0), x.max(0)],
                [expected[name][key][k] for k in ("mean", "median", "p90", "maximum")],
            )
    groups = [r["group"] for r in block]
    results = {}
    for key, report in expected["paired"].items():
        first, control = key.split("-minus-")
        diff = (items[first] - items[control])[:, :2]
        interval = bootstrap(diff, groups)
        close(
            [diff.mean(0), *interval, (diff < 0).mean(0)],
            [report[k] for k in ("mean", "lower", "upper", "better")],
        )
        close(float((diff < 0).all(axis=1).mean()), report["both_better"])
        passed = bool((interval[1] < 0).all())
        require(
            report["replicates"] == 4096 and report["both"] is passed, "Changed paired conclusion"
        )
        results[key] = passed
    return results


def sets(rows):
    groups = {}
    alternate = {r["uid"]: r for r in rows if r["subset"] == "alternate"}
    for k, num in COUNTS.items():
        block = [r for r in rows if r["subset"] == k]
        require(len(block) == num, "Changed subset " + k)
        groups[k] = block
        if k == "legacy":
            groups["paired_source"] = [r for r in block if r["uid"] in alternate]
            require(len(groups["paired_source"]) == len(alternate) == 96, "Missing source")
            for r in groups["paired_source"]:
                other = alternate[r["uid"]]
                require(
                    all(r[c] == other[c] for c in ("group", "n", "net", "changes")),
                    "Changed charge correction in alternate frame",
                )
        if k in DIAGNOSTICS:
            groups[k + "/generated"] = [r for r in block if "generated" in r["scores"]]
            require(
                len(groups[k + "/generated"]) == {"primary": 423, "small": 47, "large": 48}[k],
                "Conformer count changed",
            )
            good = [r for r in block if not r["positive_homo"]]
            if good:
                groups[k + "/homo_nonpositive"] = good
            for net in (-1, 0, 1):
                selected = [r for r in block if r["net"] == net]
                require(len(selected) * 3 == len(block), "Incorrect charge balance")
                groups[f"{k}/q={net}"] = selected
    return groups


def independent(root, f):
    a = root / "analysis"
    tables = read(a / "tables.json")
    score = read(a / "independent.json")
    rows = read(a / "independent-records.json", score["results"])
    refs = read(a / "independent-references.json", score["references"])
    require(
        tables["model"] == score["model"] == f["source"]
        and tables["tables"] == score["tables"]
        and tables["conditions"] == 3286
        and max(tables["errors"].values()) < 1e-10
        and len(refs) == len(rows) == score["frames"] == 1808
        and Counter(r["subset"] for r in rows) == COUNTS
        and set(refs) == {r["key"] for r in rows}
        and len({r["uid"] for r in rows})
        == len({r["group"] for r in rows})
        == score["uids"]
        == tables["records"]
        == 1712
        and score["points"] == sum(v["points"] for v in refs.values())
        and max(r["prior_error"] for r in rows) == score["prior_error"] <= 1e-9
        and max(r["numpy_error"] for r in rows) == score["numpy_error"] < 1e-8
        and score["scores"] == sum(5 * len(r["scores"]) for r in rows),
        "Independent evaluation changed",
    )
    for r in rows:
        ref = refs[r["key"]]
        if r["subset"] in DIAGNOSTICS:
            require(
                (ref["homo"] > 0) == ref["positive_homo"] == r["positive_homo"]
                and 0 <= ref["electron_error"] < 1e-6
                and ref["seconds"] > 0,
                "Invalid new density",
            )
    blocks = sets(rows)
    require(set(blocks) == set(score["groups"]), "Changed diagnostic groups")
    results = {name: aggregate(block, score["groups"][name]) for name, block in blocks.items()}
    decisions = {
        "matched": results["primary"]["matched-minus-b8m"],
        "generated": results["primary/generated"]["generated-minus-b8m"],
        "transfer": results["alternate"]["matched-minus-b8m"],
    }
    require(decisions == score["verdict"], "Changed decision")
    print(
        "Independent frames",
        score["frames"],
        "points",
        score["points"],
        "metrics",
        score["scores"],
        "checks",
        decisions,
    )
    return decisions


def dimers(root, f):
    out = root / "dimers"
    data = read(out / "report.json")
    detail = read(out / "pairs.json", data["pairs"])
    sites = read(out / "sites.json", data["sites"])
    require(
        data["source"] == sites["source"] == f["source"]
        and data["methods"] == ["b8m", "b8mg", "cloud"]
        and sum(r["checks"] for r in data["checks"]) == 235
        and max(max(v["scalar_error"], v["parent_error"]) for v in data["checks"]) <= 1e-8,
        "Invalid dimer controls",
    )
    for name, count, n, unique in (("scan", 91, 1638, 13), ("external", 8793, 1608792, 319)):
        rows = detail[name]
        report = data["groups"][name + "/main"]
        require(
            len(rows) == count == report["pairs"]
            and [r["pair"] for r in rows] == list(range(count))
            and sum(r["n"] for r in rows) == n == report["n"]
            and unique == sites["groups"][name]["unique"],
            "Different dimer panel",
        )
        scores = np.array([v["mae"] for v in rows])
        require(
            scores.shape == (count, 3) and np.isfinite(scores).all() and (scores >= 0).all(),
            "Invalid dimer values",
        )
        close(scores.mean(0), report["pair_mae"])
        close(np.average(scores, axis=0, weights=[r["n"] for r in rows]), report["mae"])
        close((scores[:, 1] - scores[:, 0]).mean(), report["delta"])
        require(
            int((scores[:, 1] < scores[:, 0]).sum()) == report["improved"],
            "Changed dimer comparison",
        )
        print("Pair averages", name, count, np.round(scores.mean(0), 5))


def deployment(root, f, kit):
    table = read(root / "proof/reference-box.json")
    plan = table["subnetwork"]
    md = read(root / "native/verification.json")
    check(root / "proof/reference-box.json", md["table"])
    require(
        table["native"]["charges.in"] == md["include"]
        and table["atoms"] == md["count"] == 7800
        and table["molecules"] == 1000
        and table["inferences"] == 4
        and table["inference_batches"] == 1
        and table["neural_calls_per_step"] == 0
        and plan["retained"] == 20625679
        and len(plan["selected"]) == 7
        and plan["adapter"] == f["source"]
        and plan["parent"] == BASE
        and md["single"]["charge"] <= 1e-10
        and max(md["single"].values()) <= 1e-8
        and md["dynamics"]["max_charge_change"] <= 1e-10
        and md["dynamics"]["max_abs_drift_kcal_per_atom"] < 0.002,
        "Deployment verification failed",
    )
    for label, measurement in read(root / "analysis/export-cost.json")["results"].items():
        trials = measurement["trials"]
        file = "box-table-effective.json" if label == "graph" else "reference-box.json"
        require(len(trials) == 6, "Expected six repetitions")
        for run in trials:
            check(root / "proof" / file, run["receipt"])
        close(statistics.median(t["seconds"] for t in trials), measurement["median_s"])
        close(max(t["rss_mib"] for t in trials), measurement["max_rss_mib"])
    examples = read(root / "quality/replayed.json")
    zero_steps = {"cloud", "compact", "effective", "point"}
    require(
        examples["engine"] == md["engine"]
        and set(examples["results"])
        == zero_steps
        | {
            "neutral",
            "dipole",
            "quadrupole",
            "response",
            "water-point",
            "water-fixed",
            "water-cloud",
        },
        "Incomplete native replay",
    )
    for case, result in examples["results"].items():
        messages = result["warnings"]
        if case in zero_steps:
            require(
                len(result["thermo"]) == 1
                and result["thermo"][0][0] == 0
                and len(messages) == 1
                and "No fixes with time integration" in messages[0],
                "Unexpected static input",
            )
        else:
            require(not messages, "Native warning in an isolated input")
        values = np.array(result["thermo"], dtype=float)
        require(
            len(values) > 0
            and values.shape[1] == len(result["header"])
            and np.isfinite(values).all(),
            "Invalid native output",
        )
    if kit:
        check(kit / "weights/b8m/manifest.json", plan["manifest"])
        replay = kit / "proof/engine.json"
        if replay.exists():
            require(read(replay) == examples, "Native replay differs from model kit")
        for name, stamp in plan["selected"].items():
            check(kit / "weights" / name, stamp)
        check(kit / "proof/reference-box.json", md["table"])
    print(
        "Native verification",
        md["single"],
        "NVE maximum",
        md["dynamics"]["max_abs_drift_kcal_per_atom"],
    )


def compare_tree(observed, expected):
    if isinstance(expected, dict):
        require(
            isinstance(observed, dict) and observed.keys() == expected.keys(), "Report field drift"
        )
        for name, v in expected.items():
            compare_tree(observed[name], v)
    elif isinstance(expected, (float, list)):
        close(observed, expected)
    elif isinstance(expected, bool):
        require(observed is expected, "Decision mismatch")
    else:
        require(observed == expected, "Report mismatch")


def outliers(root, scripts, f):
    from conditioned.audit_coverage import MANIFEST

    grouping = read(root / "grouping/manifest.json", MANIFEST)
    check(scripts / "conditioned/index_coverage.py", grouping["code"])
    cases = read(root / "grouping/rejected.json", grouping["rejected"])
    shape = read(root / "geometry/report.json", grouping["geometry"])
    held = read(root / "coverage/report.json", grouping["coverage"])
    tail = read(root / "analysis/training-tail.json")
    check(scripts / "conditioned/outliers.py", tail["code"])
    check(scripts / "conditioned/held_geometry.py", shape["code"])
    check(root / "evidence/tails.md", tail["question"])
    require(
        tail["model"] == shape["model"] == f["source"]
        and tail["question"] == shape["question"]
        and shape["manifest"] == held["manifest"]
        and len(cases)
        == len(set(r["uid"] for r in cases))
        == shape["groups"]["rejected"]["count"]
        == 80
        and shape["groups"]["accepted"]["count"] == 643350
        and held["groups"]["excluding_panels/all"]["molecules"] == 222108,
        "Geometry evidence drift",
    )
    for k, count, flagged in (("train", 2438720, 400), ("held", 14450, 1)):
        v = tail["groups"][k]
        require(
            v["total"] == count
            and v["flagged"] == v["long"] == flagged
            and sum(a["flagged"] for a in v["by_charge"].values()) == flagged
            and all(m["reproduced"] for m in v["max_by_model"].values()),
            "Extreme training examples differ",
        )
        for name, m in v["max_by_model"].items():
            close(m["worst"][name]["dipole"], m["maximum"])
    data = np.array([r["scores"] for r in cases])
    lengths = np.array([r["distance"] for r in cases])
    require(data.shape == (80, 2, 2) and (lengths[:, 1] > 4).all(), "Changed flagged set")
    close(data.mean(0), shape["groups"]["rejected"]["mean"])
    close(data.max(0), shape["groups"]["rejected"]["maximum"])
    close(
        shape["groups"]["all"]["mean"],
        [held["groups"]["whole/all"]["molecule"][k] for k in ("baseline", "candidate")],
    )
    print("Anomalies", len(cases), "held geometries, independent records retained")


def binding(root, scripts):
    md = read(root / "native/verification.json")
    check(root / "native/in.dynamics", md["script"])
    setup = read(root / "results/setup.json")
    cold = read(root / "results/startup.json", setup["process"])
    bound = read(root / "results/bound.json")
    check(root / "results/in.setup", setup["script"])
    require(
        cold["table"] == md["table"] == bound["receipt"]
        and cold["bound"] == bound["output"] == md["direct"]["native"]["system.data"]
        and cold["engine"] == md["engine"]
        and cold["library"] == md["library"]
        and cold["include"] == md["include"]
        and cold["dump"] == setup["dump"]
        and cold["steps"] == 0
        and cold["atoms"] == 7800
        and bound["bonds"] == 6800
        and setup["order"]
        == ["direct", "include"] + [name for pair in cold["order"] for name in pair],
        "Unmatched native measurements",
    )
    close(cold["energy"], md["energy"])
    replay = read(root / "results/replay.json")
    dynamics = md["dynamics"]
    require(
        replay["trajectory"] == md["trajectory"]
        and replay["dump"] == cold["dump"]
        and replay["charge"] == dynamics["max_charge_change"] == 0
        and replay["drift"] == dynamics["max_abs_drift_kcal_per_atom"] < 0.002
        and set(replay["physics"]) == set(dynamics) - {"loop_seconds"}
        and len(replay["loop_seconds"]) == 2
        and min(replay["loop_seconds"]) > 0,
        "Packaged data failed native trajectory replay",
    )
    for item in (cold, setup):
        for mode in ("direct", "include"):
            x = item["times_s"][mode]
            require(len(x) == 6 and min(x) > 0, "Incomplete repeated measurement")
            close(statistics.median(x), item["median_s"][mode])
        close(item["median_s"]["include"] / item["median_s"]["direct"], item["ratio"])
    bench = read(root / "results/binding.json")
    small = read(root / "proof/reference-box.json")
    old = root / "evidence/old-loader/bind_charges.py"
    check(old, bench["methods"]["before"])
    check(scripts / "bind_charges.py", bench["methods"]["streaming"])
    check(scripts / "conditioned/measure_binding.py", bench["code"])
    require(bench["order"] == ["before", "streaming", "streaming", "before"] * 2, "Different order")
    for mode, samples in bench["trials"].items():
        require(len(samples) == 4, "Timing coverage")
        for k in ("seconds", "cpu_s", "rss_mib"):
            close(statistics.median(r[k] for r in samples), bench["median"][mode][k])
    for size in (2, 5):
        path = root / "scale" / str(size)
        r = read(path / "report.json", bench["scale"] if size == 5 else None)
        check(root / "evidence/scaling.md", r["protocol"])
        check(scripts.parents[1] / "interface/tests/general_ff/native_large_charge.py", r["code"])
        for k, stamp in r["decks"].items():
            check(path / k, stamp)
        export = r["export"]
        edge = r["bound"]
        require(
            r["repeat"] == size
            and r["engine"] == md["engine"]
            and r["library"] == md["library"]
            and export["atoms"] == edge["atoms"] == 7800 * size**3
            and export["molecules"] == 1000 * size**3
            and edge["bonds"] == 6800 * size**3
            and export["inferences"] == 4
            and export["inference_batches"] == 1
            and export["neural_calls_per_step"] == 0
            and export["subnetwork"]
            == dict(small["subnetwork"], request=export["records"]["request.json"])
            and edge["output"] == r["direct"]["data"]
            and (size != 5 or edge == bench["receipt"])
            and max(r[m]["charge_error"] for m in ("direct", "precharged")) <= 1e-10
            and r["errors"]["energy"] <= 1e-6
            and r["errors"]["force"] <= 1e-8
            and r["errors"]["charge"] <= 1e-10,
            "Large native run changed",
        )
        check(old, r["timing"]["bind"]["code"])
        check(scripts / "export_reference.py", r["timing"]["export"]["code"])
        close(
            max(abs(np.subtract(r["direct"]["energy"], r["precharged"]["energy"]))),
            r["errors"]["energy"],
        )
        print("Single point", edge["atoms"], r["errors"])


def frameset(rows, keys, report):
    frames = [r[k] for r in rows for k in keys if k in r]
    require(
        len({r["uid"] for r in rows}) == len(rows) == report["molecules"]
        and len(frames) == report["frames"]
        and sum(f["points"] for f in frames) == report["points"]
        and max(f.get("numpy_error", f.get("max_error")) for f in frames)
        == report["numpy_error"]
        < 1e-9,
        "Frame ledger discrepancy",
    )


def verify_molecular_tables(root, scripts, f):
    from consensus.statistics_c8 import tabulate

    base = root / "20/analysis"
    reports = read(base / "all.json")
    seal = read(base / "frozen.json", reports["frozen"])
    check(base.parent / "initial-spec.md", seal["protocol"])
    generation = read(base / "generation.json", seal["source"])
    full = read(root / "runs/b8mg/complete.json", seal["training"])
    close(seal["parameters"], [full["train"]["val"][i] for i in (3, 1)])
    tables = read(root / "analysis/tables.json")
    for name, h in seal["code"].items():
        check(scripts / "consensus" / name, h)
    checks = read(base / "checks.json", seal["checks"])
    charges = read(base / "charges.json", seal["charges"])
    rows = read(base / "all-records.json", reports["records"])
    require(
        seal["model"] == f["source"]
        and tables["tables"] == seal["baseline"]
        and seal["teachers"] == sum(v["views"] for v in checks.values()) == 5296
        and seal["fallback"] == sum(v["fallback"] for v in checks.values()) == 10
        and seal["records"] == len(rows) == 672
        and max(seal["errors"].values()) < 1e-10
        and generation["seeds"] == list(range(1103, 1111))
        and reports["previous_error"] < 1e-9
        and reports["frames"] == 816
        and checks.keys() == charges.keys() == {r["uid"] for r in rows},
        "Inconsistent C8 records",
    )
    frameset(rows, ("base", "alt"), reports)
    control = read(root / "analysis/independent.json")
    old = read(root / "analysis/independent-records.json", control["results"])
    old = {r["key"]: r for r in old}
    ledger = read(root / "analysis/independent-references.json", control["references"])
    for r in rows:
        uid = r["uid"]
        detail = checks[uid]
        require(
            detail["fallback"] == r["fallback"] == (detail["views"] < 2)
            and max(detail[k] for k in ("drift", "tied", "feature_error", "kkt_error")) < 1e-10,
            "Invalid C8 solver residuals",
        )
        for value in charges[uid].values():
            require(
                0 < len(value) <= 70 and abs(sum(value) - r["net"]) < 1e-10, "C8 charge mismatch"
            )
        if r["fallback"]:
            close(charges[uid]["b8m"], charges[uid]["c8"])
        else:
            require(
                detail["costs"]["c8"] <= min(detail["costs"].values()) + 1e-9, "Invalid C8 solve"
            )
        if r["subset"] == "09":
            continue
        for k in ("base", "alt"):
            if k not in r:
                continue
            key = uid + "_" + k
            info = old[key]
            require(
                r["group"] == info["group"] and r[k]["reference"] == ledger[key]["sha256"],
                "Reference mismatch",
            )
            control = info["scores"]
            close(r[k]["scores"]["b7s"], control["b7s"])
            close(r[k]["scores"]["b8m"], control["b8m"])
            close(
                r[k]["scores"]["single"],
                control["matched"]
                if r["subset"] == "10"
                else control.get("generated", control["b8m"]),
            )
    rebuilt = tabulate(rows, "all")
    for k, v in rebuilt.items():
        compare_tree(reports[k], v)
    print("C8", reports["frames"], "frames", reports["gates"], reports["passed"])
    return reports, rows, charges


def verify_transfer(root, scripts, f, baseline):
    from consensus.statistics_transfer import tabulate

    parent, previous, other = baseline
    folder = root / "21"
    out = folder / "analysis"
    probes = folder / "probes"
    report = read(out / "transfer.json")
    seal = read(out / "frozen.json", report["frozen"])
    check(folder / "initial-spec.md", seal["protocol"])
    charges = read(out / "static.json", seal["charges"])
    check(scripts / "consensus/anchored.py", seal["code"])
    picked = read(probes / "selection.json", report["selection"])
    check(scripts / "consensus/distinct.py", picked["code"])
    ready = read(probes / "complete.json")
    check(scripts / "consensus/target_qm.py", ready["code"])
    check(scripts / "transfer/challenge_qm.py", ready["calculator"])
    rows = read(out / "transfer-records.json", report["records"])
    frameset(rows, ("source", "target"), report)
    selected = {r["uid"]: r for r in picked["records"]}
    full = {r["uid"]: r for r in picked["all_valid"]}
    require(
        picked["protocol"] == seal["protocol"]
        and report["frozen"] == picked["seal"]
        and seal["prior"] == parent["frozen"]
        and seal["model"] == f["source"]
        and report["panel"] == ready["panel"]
        and ready["selection"] == report["selection"]
        and ready["threads"] == 4
        and ready["workers"] <= 16
        and report["targets"] == len(selected) == 126
        and report["frames"] == 549
        and len(full) == len(charges) == seal["records"] == 423
        and charges.keys() == full.keys() == {r["uid"] for r in rows}
        and ready["files"].keys() == selected.keys()
        and max(seal["errors"].values()) < 1e-10
        and report["charge_error"] < 1e-10
        and report["source_error"] < 1e-9
        and report["electron_error"] < 1e-6
        and sum(r["target"]["points"] for r in rows if "target" in r) == report["target_points"],
        "Distinct-pose experiment changed",
    )
    graph = {v["uid"]: v for v in previous}
    prior = read(root / "analysis/independent.json")
    control = {
        r["uid"]: r
        for r in read(root / "analysis/independent-records.json", prior["results"])
        if r["subset"] == "primary"
    }
    for r in rows:
        uid = r["uid"]
        source = graph[uid]
        require(
            r["group"] == source["group"]
            and source["subset"] == "primary"
            and r["source"]["reference"] == source["base"]["reference"]
            and r["net"] == full[uid]["net"] == source["net"]
            and ("target" in r) == (uid in selected) == full[uid]["selected"],
            "Changed identification or reference",
        )
        for k in ("source", "generated"):
            close(r["distance"][k], full[uid][k])
        if uid in selected:
            require(
                r["target"]["reference"] == ready["files"][uid]
                and r["target"]["reference"] != r["source"]["reference"]
                and selected[uid]["group"] == r["group"],
                "Changed target",
            )
            close(r["distance"]["symmetry"], selected[uid]["symmetry"])
        for k in ("c8", "mean8", "b8m"):
            close(charges[uid][k], other[uid][k])
        for v in charges[uid].values():
            require(abs(sum(v) - r["net"]) < 1e-10, "Unbalanced charge")
        for k in ("c8", "mean8", "b8m", "b7s"):
            close(r["source"]["scores"][k], source["base"]["scores"][k])
        close(r["source"]["scores"]["single"], control[uid]["scores"]["matched"])
    for k, v in tabulate(rows).items():
        compare_tree(report[k], v)
    print("C8-A", len(selected), "targets", report["gates"], report["passed"])
    compare_tree(read(root / "quality/graph-transfer.json"), graph_transfer(rows))


def graph_transfer(records):
    """Post hoc B8-M versus B7-S using only the 126 already paired records."""
    from consensus.statistics_c8 import difference

    pairs = sorted((r for r in records if "target" in r), key=lambda r: r["group"])
    require(len({r["group"] for r in pairs}) == len(pairs) == 126, "Unexpected graph controls")
    result = {}
    for phase in ("source", "target", "average"):
        frames = ("source", "target") if phase == "average" else (phase,)
        scores = {
            model: np.mean([[r[k]["scores"][model][:2] for r in pairs] for k in frames], axis=0)
            for model in ("b8m", "b7s")
        }
        result[phase] = dict(
            count=len(pairs),
            mean={k: v.mean(0).tolist() for k, v in scores.items()},
            paired=difference(scores["b8m"], scores["b7s"]),
        )
    return result


def diagnostic_checks(root, scripts):
    from conditioned.graph_comparison import tabulate
    from consensus.error_budget import aggregate

    main = root / "analysis"
    report = read(main / "independent.json")
    rows = read(main / "independent-records.json", report["results"])
    controls = {r["uid"]: r for r in rows if r["subset"] == "primary"}
    graph = read(main / "graph-only.json")
    require(
        graph["exploratory"] is True
        and all(read(main / (k + ".json"))["results"] == h for k, h in graph["source"].items()),
        "Changed graph records",
    )
    compare_tree(tabulate(rows), graph["groups"])
    directory = root / "21/analysis"
    orig = read(directory / "transfer.json")
    poses = read(directory / "transfer-records.json", orig["records"])
    pairs = {r["uid"]: r for r in poses if "target" in r}
    for name in ("primary", "paired"):
        summary = read(directory / f"budget-{name}.json")
        check(directory.parent / "diagnostics.md", summary["protocol"])
        check(scripts / "consensus/diagnose.py", summary["code"])
        require(
            orig["frozen"] == summary["seal"] and summary["mode"] == name,
            "Different diagnostic summary",
        )
        cases = read(directory / f"budget-{name}-records.json", summary["records"])
        targets = name == "paired"
        require(
            {r["uid"] for r in cases} == set(pairs if targets else controls), "Missing error budget"
        )
        for row in cases:
            uid = row["uid"]
            for phase in ("source", "target") if targets else ("source",):
                if targets:
                    measured = pairs[uid][phase]["scores"]
                    for method in ("single", "c8a", "mean8", "c8", "b8m"):
                        close(
                            [row["bounds"][metric][method] for metric in ("esp", "dipole")],
                            np.mean(
                                [
                                    np.square(pairs[uid][k]["scores"][method][:2])
                                    for k in ("source", "target")
                                ],
                                axis=0,
                            ),
                        )
                else:
                    source = controls[uid]["scores"]
                    measured = dict(b8m=source["b8m"], single=source["matched"])
                    if "generated" in source:
                        measured["generated"] = source["generated"]
                for k, v in row[phase].items():
                    require(not targets or k != "generated", "Leaked target prediction")
                    close(np.array(v)[:, 0], np.square(measured["b8m"][:2]))
                    if k in measured:
                        close(np.array(v)[:, 3], np.square(measured[k][:2]))
        for k, v in aggregate(cases, targets).items():
            compare_tree(summary[k], v)
    print("Graph controls and squared-error identities verified")


def presentation(folder):
    from conditioned.report_page import load

    root = folder / "evidence"
    sizes = read(root / "quality/sizes.json")
    browser = read(root / "quality/browser-sizes.json")
    require(
        sizes["plans"] == browser["plans"] == 28665
        and sizes["sets"] == 4095
        and sizes["width_profiles"] == 72
        and sizes["sets"] * len(set(sizes["modes"])) == sizes["plans"]
        and browser["sha256"] == sizes["sha256"]
        and set(browser["checked"]) == {"files", "parameters", "MiB"},
        "Browser size checks are inconsistent",
    )
    report = load(
        argparse.Namespace(
            study=root,
            ensemble=root / "20",
            distinct=root / "21",
            base=folder / "general-ff-18.json",
            preview=False,
        )
    )
    raw = json.dumps(report, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    template = folder / "benchmarks/general_ff/conditioned/comparison.html"
    require(
        not report["preview"]
        and len(report["cases"]) == 8
        and raw + "\n" == (folder / "general-ff-19.json").read_text(encoding="utf-8")
        and template.read_text(encoding="utf-8").replace("__STUDY__", raw)
        == (folder / "general-ff-19.html").read_text(encoding="utf-8"),
        "Rendered page differs from the frozen evidence",
    )
    print("Offline report", len(report["cases"]), "comparisons,", sizes["plans"], "file plans")


def run(folder, kit):
    root = folder / "evidence"
    scripts = folder / "benchmarks/general_ff"
    f = training(root, scripts)
    usage(root, f)
    independent(root, f)
    dimers(root, f)
    coverage = read(root / "coverage/report.json")
    manifest = read(root / "coverage/manifest.json", coverage["manifest"])
    require(
        manifest["source"] == f["source"]
        and coverage["groups"]["whole/all"]["molecules"] == 643430
        and len(coverage["controls"]) == 8
        and max(coverage["controls"]) < 1e-8,
        "Invalid coverage report",
    )
    deployment(root, f, kit)
    outliers(root, scripts, f)
    binding(root, scripts)
    baseline = verify_molecular_tables(root, scripts, f)
    verify_transfer(root, scripts, f, baseline)
    diagnostic_checks(root, scripts)
    presentation(folder)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, default=Path(__file__).resolve().parents[3], nargs="?")
    p.add_argument("--kit", type=Path)
    a = p.parse_args()
    run(a.folder, a.kit)
