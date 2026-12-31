"""Read portable result summaries without access to PyTorch, MD or training data."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from statistics import median

from production.statistics_r1 import REGISTERED, SECONDARY, transfer_shift
from production.verify_contract import KEY, STRUCTURE, checked, read, require

PROFILES = ("effective", "point", "cloud", "dipole", "quadrupole", "response", "physical", "joint")
PHASES = ("effective", "point", "cloud", "compact")
ELEMENTS = dict(
    zip(
        [1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53],
        "H B C N O F Si P S Cl Br I".split(),
        strict=True,
    )
)
GROUPS = {
    "independent": "独立主组",
    "matched_source": "配对原构象",
    "second": "配对第二构象",
    "two_frame_mean": "配对两帧均值",
    "18_primary": "18 主组",
    "18_stress": "18 压力组",
    "19_primary": "19 主组",
    "19_small": "19 小分子",
    "19_large": "19 大分子",
    "13_challenge": "13 挑战组",
    "10_legacy": "10 初始组",
    "10_alternate": "10 第二构象",
}
PAIRS = [a + "-minus-" + b for a, b in REGISTERED + SECONDARY]
ENGINE = "e7f9f0675b63d0ec9014ce93f8ae90f3794df40c8c9ffac26bae06601f9e69af"
LIBRARY = "561f7f126f3d059ac83d395a9a1f9bcb5e86fdb9bca05fd911295aa67dfed4da"


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def compact(d, keys):
    return {k: d[k] for k in keys.split()}


def slices(weights, selection):
    files = weights["files"]
    require(
        len(files) == 19
        and weights["elements"] == list(ELEMENTS)
        and sum(v["parameters"] for v in files.values()) == weights["parameters"] == 37689356
        and sum(v["bytes"] for v in files.values()) == weights["all_bytes"],
        "Malformed weight inventory",
    )
    layout = {}
    errors = []
    for group, entry in selection["by_set"].items():
        elements = [int(n) for n in group.split(",")]
        require(
            elements == sorted(set(elements))
            and set(elements) <= ELEMENTS.keys()
            and set(entry["profiles"]) == set(PROFILES)
            and entry["examples"] > 0,
            "Unknown element combination or profile",
        )
        needed = {"shared.pt", *(f"z{z}.pt" for z in elements)}
        for key, d in entry["profiles"].items():
            names = set(d["loaded"])
            head = sorted(names - needed)
            errors.append(d["maximum"])
            require(
                needed <= names
                and len(names) == len(d["loaded"])
                and head == layout.setdefault(key, head)
                and not any(x.startswith("z") for x in head)
                and sum(files[x]["parameters"] for x in names) == d["retained"]
                and sum(files[x]["bytes"] for x in names) == d["bytes"]
                and 0 <= d["maximum"] <= 1e-10,
                "Inconsistent pruned weights",
            )
    require(
        selection["count"] == sum(d["examples"] for d in selection["by_set"].values()) == 2864
        and len(selection["by_set"]) == selection["combinations"] == 115
        and selection["checks"] == 2864 * 8
        and max(errors) == selection["max_error"]
        and 0 <= selection["charge_error"] <= 1e-10
        and layout["effective"] == ["effective.pt"]
        and layout["response"] == layout["point"] == ["charge.pt"]
        and len(layout["joint"]) == 6
        and selection["source"] == weights["source"],
        "Wrong equivalence coverage",
    )
    return dict(
        files={k: compact(v, "bytes parameters") for k, v in files.items()},
        profiles=layout,
        elements={str(k): v for k, v in ELEMENTS.items()},
        tested={g: v["examples"] for g, v in selection["by_set"].items()},
        hcno=selection["by_set"]["1,6,7,8"]["profiles"]["effective"],
        **compact(selection, "checks combinations count charge_error max_error"),
    )


ADVANCED = {
    "bent": ("results", "cases", 75, "frames", 450, "total"),
    "response": ("cases", "inputs", 80, "frames", 480, "total"),
    "penetration": ("records", "decks", 364, "calls", 6552, "energy"),
}


def switches(root, source):
    report = {}
    for name, (block, field, count, calls, total, measurement) in ADVANCED.items():
        info = read(root / f"profiles/{name}.json")
        layout = read(checked(root / "profiles" / name / "catalogue.json", info["catalogue"]))
        expected = info["checks"] if name == "bent" else info["maxima"]
        identifiers = {case["label"] for case in layout["cases"]}
        require(
            info["engine"] == ENGINE
            and info[field] == count == len(identifiers)
            and info[calls] == total
            and info[block].keys() == identifiers
            and layout["weights" if name == "bent" else "parent"] == source,
            "Unexpected static profile",
        )
        if name == "bent":
            require(
                info["weights"] == source and 0 <= layout["head_error"] <= 1e-11,
                "Incorrect multipoles",
            )
        if name == "response":
            require(
                layout["response"]
                == "5456421a81d8f0c69233416baa1fcc0ddec6d727914b761970150256ca5252ad"
                and 0 <= layout["spread"] <= 1e-11,
                "Invalid response context",
            )
        for key in (measurement, "force"):
            numbers = [row["errors"][key] for row in info[block].values()]
            require(
                all(0 <= x <= (1e-5 if key == measurement else 1e-4) for x in numbers)
                and max(numbers) == expected[key],
                "Replayed profile error outside bounds",
            )
        report[name] = dict(
            groups=count, frames=total, energy=expected[measurement], force=expected["force"]
        )
    return report


def timing(root):
    base = root / "periodic/analysis/timing"
    report = read(base / "report.json")
    exports = read(root / "periodic/exports.json")
    start = "68c6ff96b316a28b1d31e3351ca3e212340d05911458f6d676bbc814653f1e53"
    legacy = "227a5bcae5ead133e4effeb7736605a34eb59b661990c86bdc49d8a15ddc3bc4"
    require(
        report["engine"] == ENGINE
        and report["library"] == LIBRARY
        and report["xyz"] == start
        and report["fixed_decks_identical_except_charge"]
        == "4810e9a3c0e06b42bb80271a026e45a0307b873363d80a786eb50c73355aaa7a"
        and report["threads"] == 1
        and report["atoms"] == 7800
        and report["warmup_steps"] == 32
        and report["timed_steps"] == 128
        and report["dt_fs"] == 0.25
        and len(report["orders"]) == 5,
        "Changed timing protocol",
    )
    for key in ("b7s", *PHASES):
        case = report["cases"][key]
        stamp = legacy if key == "b7s" else exports[key]["export"]
        require(
            case["export"] == stamp
            and len(case["ms"]) == 5
            and median(case["ms"]) == case["median_ms"]
            and [min(case["ms"]), max(case["ms"])] == case["range_ms"]
            and {order.index(key) for order in report["orders"]} == set(range(5)),
            "Changed timing input",
        )
        for i, ms in enumerate(case["ms"]):
            obs = read(base / str(i) / key / "observation.json")
            require(
                ms == obs["ms"] > 0
                and obs["start"] == start
                and obs["source"] == stamp
                and 0 <= obs["drift"] < 0.002,
                "Native timing run failed",
            )
    for key, ratio in report["ratios"].items():
        a, b = key.split("_over_")
        expected = [
            x / y for x, y in zip(report["cases"][a]["ms"], report["cases"][b]["ms"], strict=True)
        ]
        require(
            expected == ratio["values"] and median(expected) == ratio["median"],
            "Timing ratio mismatch",
        )
    return dict(
        median_ms={k: c["median_ms"] for k, c in report["cases"].items()},
        ranges={k: c["range_ms"] for k, c in report["cases"].items()},
        ratios={k: c["median"] for k, c in report["ratios"].items()},
        paired_ranges={
            k: [min(c["values"]), max(c["values"])] for k, c in report["ratios"].items()
        },
    )


def check_trajectory(samples):
    require(
        samples["columns"] == ["step", "T_K", "PE", "KE", "total", "pressure_atm", "rho_g_cm3"],
        "Unrecognized thermodynamics columns",
    )
    for key, first in (("nvt", 0), ("nve", 4000)):
        rows = samples[key]
        require(
            [r[0] for r in rows] == list(range(first, first + 4001, 10))
            and all(
                len(r) == 7
                and all(math.isfinite(x) for x in r)
                and r[1] > 0
                and abs(r[4] - r[2] - r[3]) < 1e-7
                and abs(r[6] - samples["density_g_cm3"]) < 1e-9
                for r in rows
            ),
            "Missing or inconsistent thermodynamics records",
        )
    rows = samples["nve"]
    shifts = [(r[4] - rows[0][4]) / 7800 for r in rows]
    temperatures = [r[1] for r in rows]
    require(
        max(map(abs, shifts)) == samples["max_abs_drift_kcal_per_atom"]
        and shifts[-1] == samples["final_drift_kcal_per_atom"]
        and [min(temperatures), max(temperatures)] == samples["nve_temperature_range_K"],
        "NVE drift or temperature range differs from logged samples",
    )


def periodic_check(root, phase, report, name, export):
    location = root / f"periodic/analysis/{phase}" / name / "checks.json"
    receipt = read(checked(location, report["checks"][name]))
    detail = receipt[phase]
    require(
        receipt["engine"] == ENGINE
        and report["simulations"][name]
        == {k: v for k, v in detail.items() if k not in ("nve", "nvt")}
        and receipt["files"] == export["records"]["manifest.json"],
        "MD result does not match the exported profile",
    )
    if phase == "dynamics":
        check_trajectory(detail)
    return receipt["script"]


def native(root, stamp, source):
    def engine(relative):
        row = read(root / relative)
        require(row["engine"] == ENGINE and row["library"] == LIBRARY, "Engine build changed")
        return row

    table = engine("table/native-check/verification.json")
    dimer = engine("matched/native/verification.json")
    static = engine("periodic/analysis/static/verification.json")
    dynamics = engine("periodic/analysis/dynamics/verification.json")
    exports = read(root / "periodic/exports.json")
    for phase, value in (("static", static), ("dynamics", dynamics)):
        require(
            set(value["simulations"]) == set(value["checks"]) == set(PHASES),
            "Missing native profile",
        )
        for name in value["checks"]:
            record = root / "proof" / f"{name}.json"
            if not record.exists():
                record = root / "periodic/exports" / name / "export.json"
            export = read(checked(record, exports[name]["export"]))
            require(
                export["weight_manifest"] == stamp
                and export["subnetwork"]["source"] == source
                and export["native"] == exports[name]["native"],
                "Changed MD export",
            )
            script = periodic_check(root, phase, value, name, export)
            if phase == "dynamics":
                require(script == exports[name]["dynamics"], "Incorrect dynamics script")
    require(
        table["atoms"] == 7800
        and set(table["runs"]) == {"point", "effective"}
        and dimer["frames"] == 1320
        and dimer["geometries"] == 440,
        "Incomplete native verification",
    )
    for result in table["runs"].values():
        require(
            0 <= result["charges"] <= 1e-10
            and 0 <= result["forces"] <= 1e-8
            and 0 <= result["energy"] <= 1e-8,
            "Native table mismatch",
        )
    for run in dynamics["simulations"].values():
        require(
            run["steps_each"] == 4000
            and run["step_fs"] == 0.25
            and run["timesteps"][-1] == 8000
            and 0 <= run["max_charge_change"] <= 1e-10
            and 0 <= run["max_abs_drift_kcal_per_atom"] < 0.002,
            "Invalid NVE check",
        )
    scale = []
    for size in (2, 5):
        test = engine(f"scale/{size}/report.json")
        export = test["export"]
        require(
            test["repeat"] == size
            and test["atoms"] == test["bound"]["atoms"] == 7800 * size**3
            and export["molecules"] == 1000 * size**3
            and export["inferences"] == 4
            and export["inference_batches"] == 1
            and export["weight_manifest"] == stamp
            and export["subnetwork"]["source"] == source
            and export["subnetwork"]["retained"] == 20445184
            and len(export["subnetwork"]["used"]) == 6
            and all(
                0 <= test["errors"][k] <= tol
                for k, tol in (("charge", 1e-10), ("force", 1e-8), ("energy", 1e-6))
            ),
            "Invalid native scale test",
        )
        scale.append(
            dict(
                **compact(test, "atoms errors timing"),
                molecules=export["molecules"],
                inferences=export["inferences"],
            )
        )
    return dict(
        table=table["runs"],
        dynamics=dynamics["simulations"],
        spline=static["spline_comparison"],
        scale=scale,
        dimer=compact(dimer, "geometries frames maximum"),
    )


def coverage(root, source):
    data = read(root / "coverage/pilot-comparison.json")
    info = read(checked(root / "coverage/manifest.json", data["manifest"]))
    audit = read(checked(root / "analysis/held-audit.json", data["audit"]))
    report = read(root / "coverage/report.json")
    combined = report["groups"]["all"]
    require(
        info["model"] == source
        and report["manifest"] == data["manifest"]
        and len(info["parts"]) == 8
        and combined["n"] == audit["held"] == 643430
        and audit["clean"] == 212496
        and 0 <= combined["tie"] <= 1e-10
        and 0 <= combined["drift"] <= 1e-10
        and 0 <= report["control_error"] <= 1e-9
        and 0 <= data["max_reference_error"] <= 1e-9
        and audit["prior_overlap"] == audit["monitor_overlap"] == 0
        and audit["new_flagged"] == 0
        and audit["new_scaffolds"] == 1152
        and audit["flagged"] == 80,
        "Changed source diagnostics",
    )
    groups = {}
    for name, tag in (("all/all", "held"), ("excluding_panels/all", "clean")):
        row = data["groups"][name]
        require(
            row["count"] == audit[tag]
            and row["scaffolds"] == audit["scaffolds" if tag == "held" else "clean_scaffolds"],
            "Changed coverage",
        )
        for kind, values in row["comparison"].items():
            for item in values.values():
                require(
                    all(
                        abs(x - y - d) <= 1e-10
                        for x, y, d in zip(
                            item["candidate"], item["baseline"], item["mean_delta"], strict=True
                        )
                    ),
                    "Wrong held-set differences",
                )
            if tag == "held":
                means = combined["statistics"][kind]["mean"][:2]
                require(
                    all(
                        abs(x - y) < 1e-10
                        for x, y in zip(means, values["molecule"]["candidate"], strict=True)
                    ),
                    "Changed source scores",
                )
        groups[tag] = row
    return groups


DISTANCES = ("lt2", "2to3", "3to4", "ge4")


def contact_means(record):
    return dict(
        **compact(record, "pairs n better_cloud_pairs"),
        mae={k: v["pair_mae"] for k, v in record["stats"].items()},
    )


def matched_summary(pairs, matched):
    groups = matched["groups"]["all"]
    require(
        groups["n"] == 440
        and sum(v["frames"] for v in matched["blocks"].values()) == 440
        and pairs["sites"] == matched["contacts"]
        and all(item["sites"] == pairs["sites"] for item in pairs["manifests"].values()),
        "Changed dimer inventory or charge tables",
    )
    output = {
        "matched": {
            k: compact(r, "mae electrostatic maximum median") for k, r in groups["models"].items()
        }
    }
    for name, n, m in (("scan", 1638, 91), ("external", 1608792, 8793)):
        rows = pairs[name]["main"]
        require(rows["n"] == n and rows["pairs"] == m, "Unexpected pair inventory")
        output[name] = contact_means(rows)
    bins = {k: contact_means(pairs["external"][k]) for k in DISTANCES}
    require(
        sum(b["n"] for b in bins.values()) == output["external"]["n"]
        and all(0 <= b["better_cloud_pairs"] <= b["pairs"] <= 8793 for b in bins.values()),
        "Incomplete contact intervals",
    )
    return dict(output, distances=bins)


def contacts(root):
    pairs = read(root / "contacts/report.json")
    receipt = read(root / "matched/native/verification.json")
    matched = read(checked(root / "matched/analysis/report.json", receipt["report"]))
    old = read(
        checked(
            root / "analysis/pilot-contacts.json",
            "9fdfcc640ecbf4dfe8bf747519a402b3877c573f1e13a779d5524cbe5856fb3c",
        )
    )
    reference = read(
        checked(
            root / "analysis/pilot-matched.json",
            "92cf0d0b6679947f954d7bf9d21305026303022dd525fdaa0d0d5845cee08441",
        )
    )

    def sources(rows):
        return {k: compact(v, "parent rows script columns") for k, v in rows["manifests"].items()}

    def blocks(rows):
        return {k: compact(v, "labels control frames") for k, v in rows["blocks"].items()}

    require(
        sources(pairs) == sources(old)
        and pairs["control"] == old["control"]
        and compact(matched, "control control_report")
        == compact(reference, "control control_report")
        and blocks(matched) == blocks(reference)
        and pairs["sites"] != old["sites"],
        "Dimer inputs or reference methods changed",
    )
    return dict(matched_summary(pairs, matched), pilot=matched_summary(old, reference))


def exported_charges(root, selected, weights):
    audit = read(root / "analysis/roundtrip.json")
    require(
        audit["tables"] == selected["tables"]
        and audit["panel"] == selected["panels"]["independent"]
        and set(audit["records"]) == {"effective", "point"},
        "Wrong shuffled-ID evaluation source",
    )
    overall = {}
    requests = set()
    for mode, row in audit["records"].items():
        result = row["export"]
        requests.add(result["request"])
        model = result["subnetwork"]
        head = "effective.pt" if mode == "effective" else "charge.pt"
        needed = {"shared.pt", head, *(f"z{z}.pt" for z in ELEMENTS)}
        require(
            model["profile"] == mode
            and model["elements"] == list(ELEMENTS)
            and model["source"] == selected["source"]
            and model["used"] == {k: weights["files"][k]["sha256"] for k in needed}
            and result["weight_manifest"] == selected["manifest"]
            and result["inferences"] == result["molecules"] == 1152
            and result["inference_batches"] == 63
            and row["atoms"] == 30949
            and 0 <= row["maximum"] <= 1e-10
            and 0 <= row["net"] <= 1e-10,
            "Inconsistent shuffled atom ID audit",
        )
        overall[mode] = dict(
            **compact(row, "atoms maximum net"),
            **compact(result, "inferences inference_batches"),
        )
    require(len(requests) == 1, "Different atom mappings for the two exports")
    return overall


def series(events):
    out = []
    for idx, r in enumerate(events):
        row = dict(epoch=idx, **compact(r, "step score val"))
        if idx:
            row.update(
                lr=r["lr"],
                throughput=r["molecules_per_second"],
                peak=r["peak_bytes"] / 2**30,
                utilization=r["device"]["metrics"]["utilization.gpu"]["mean"],
                power=r["device"]["metrics"]["power.draw"]["mean"],
                duration=r["device"]["seconds"],
            )
        out.append(row)
    return out


def previous_epochs(root, events):
    stamp = "e1055bb088f45f412ac1abd8ecc79657b80e3cd695a71a0300cdffd60407a5b8"
    path = checked(root / "analysis/pilot-history.jsonl", stamp)
    prior = series([json.loads(line) for line in path.read_text().splitlines()])
    parent = read(root / "evidence/parent-complete.json")
    require(
        [r["step"] for r in prior] == list(range(0, 36921, 4615))
        and prior[-1]["score"] == parent["validation"]["score"]
        and read(root / "evidence/parent-config.json")["weights"]
        == read(root / "calibration/b8mr1/config.json")["weights"]
        and max(abs(x - y) for x, y in zip(prior[0]["val"], events[0]["val"], strict=True))
        <= 1e-12,
        "Different pilot baseline or starting point",
    )
    return prior


def panels(report):
    data = {}
    for name, group in report["groups"].items():
        if name not in GROUPS and not name.startswith(("independent/", "second/")):
            continue
        data[name] = dict(
            count=group["count"],
            values={m: {k: v[k][:2] for k in ("mean", "p90")} for m, v in group["metrics"].items()},
            paired={k: group["paired"][k] for k in PAIRS},
        )
    require(
        GROUPS.keys() <= data.keys()
        and data["independent"]["count"] == 1152
        and data["second"]["count"] == 288,
        "Lost QM subgroup",
    )
    return data


def results(root):
    output = root / "analysis"
    info = read(output / "frozen.json")
    selected = read(output / "selected.json")
    stats = read(output / "molecular.json")
    diag = read(output / "diagnostics.json")
    usage = read(output / "resources.json")
    weights = read(checked(root / "shards/b8m/manifest.json", info["manifest"]))
    parent = read(root / "evidence/parent-complete.json")
    qm = read(checked(root / "cpu/references.json", stats["references"]))
    require(
        info["step"] == weights["step"] == 110760
        and info["key"] == weights["key"] == KEY
        and info["architecture"] == STRUCTURE
        and info["training"]["epochs"] == 24
        and info["replay"]["terminal_verified"]
        and weights["source"] == info["source"] == stats["source"] == diag["source"]
        and diag["frames"] == stats["individual"]
        and info["manifest"] == selected["manifest"]
        and parent["weights_sha256"] != info["source"]
        and stats["frames"] == 3248
        and stats["unique_graphs"] == selected["count"]
        and usage["released"] == len(usage["records"]),
        "Incomplete R1 evidence",
    )
    trace = checked(root / "runs/b8mr1/metrics.jsonl", info["history"])
    events = [json.loads(line) for line in trace.read_text().splitlines()]
    history = series(events)
    require(
        len(history) == 25 and [r["score"] for r in history] == info["training"]["validation"],
        "Incomplete epoch trace",
    )
    shift = transfer_shift(read(checked(output / "records.json", stats["individual"])))
    for key, group in shift.items():
        second = stats["groups"]["second"]["paired"][key]["mean"]
        first = stats["groups"]["matched_source"]["paired"][key]["mean"]
        require(
            group["count"] == 288
            and all(
                abs(x - y - z) < 1e-12 for x, y, z in zip(second, first, group["mean"], strict=True)
            ),
            "Mismatched paired transfer contrasts",
        )
    telemetry = info["telemetry"].values()
    return dict(
        version="B8-M-R1",
        **compact(info, "manifest architecture key source parameters trainable step"),
        history=history,
        previous=previous_epochs(root, events),
        training=info["training"],
        replay=info["stages"],
        pilot=dict(
            compact(parent["validation"], "val score"), train_score=parent["train"]["score"]
        ),
        gpu=dict(
            kwh=sum(t["sampled_board_kwh"] for t in telemetry),
            process_peak_mib=max(t["process"]["peak_mib"] for t in telemetry),
        ),
        hardware=usage,
        independent=qm["stats"],
        panels=panels(stats),
        transfer=shift,
        group_names=GROUPS,
        frames=compact(stats, "frames points unique_graphs numpy_error historical_error"),
        bounds=diag["bounds"],
        signed=diag["signed"]["independent"]["methods"],
        model=slices(weights, selected),
        mapped=exported_charges(root, selected, weights),
        native=native(root, info["manifest"], info["source"]),
        switches=switches(root, info["source"]),
        timing=timing(root),
        coverage=coverage(root, info["source"]),
        contacts=contacts(root),
    )
