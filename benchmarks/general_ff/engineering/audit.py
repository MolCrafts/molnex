"""Cross-check standalone and benchmark receipts and build the offline results page.

Run from this checkout. All validation and HTML generation use the standard
library. The deployed tree and input receipts are read-only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

import harness as h
import quality
import quickcheck
import training_bench

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
NATIVE = REPO / "interface/tests/general_ff/engineering_native.py"
PROGRAMS = {
    "benchmark": HERE / "benchmark.py",
    "projection": HERE / "projection_bench.py",
    "long-series": HERE / "projection_bench.py",
    "training": HERE / "training_bench.py",
    "training-pages-off": HERE / "training_bench.py",
    "native": NATIVE,
    "quality": HERE / "quality.py",
}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def load(root, name):
    def unique(pairs):
        result = dict(pairs)
        check(len(result) == len(pairs), f"Duplicate JSON key in {name}")
        return result

    path = root / f"{name}.json"
    data = json.loads(path.read_bytes(), object_pairs_hook=unique)
    json.dumps(data, allow_nan=False)
    return data


def authenticate(root, release, standalone):
    manifest = root / "SHA256SUMS"
    check(h.sha(manifest) == release["sha256"] == standalone["sha256"], "Release digest")
    check(standalone["assets"] == release["assets"], "Changed asset counts")
    expected = {manifest}
    for line in manifest.read_text().splitlines():
        stamp, name = line.split("  ", 1)
        path = root / name
        check(
            path not in expected
            and path.resolve().is_relative_to(root)
            and path.is_file()
            and not path.is_symlink()
            and h.sha(path) == stamp,
            f"Changed file {name}",
        )
        expected.add(path)
    check(len(expected) == release["files"] == standalone["files"], "Release file count")
    check(sum(p.stat().st_size for p in expected) == release["bytes"], "Release size")
    for path in root.rglob("*"):
        check(not path.is_symlink() and (path.is_dir() or path in expected), str(path))
    check(standalone["cases"].keys() == quickcheck.REFERENCE.keys(), "Standalone coverage")
    for name, (digest, energy) in quickcheck.REFERENCE.items():
        case = standalone["cases"][name]
        check(
            case["table_sha256"] == digest
            and math.isclose(case["energy_kcal_mol"], energy, rel_tol=0, abs_tol=1e-9),
            f"Standalone mismatch in {name}",
        )
    integration = standalone["integration"]
    check(
        integration["classical_tables"] == 6
        and integration["electrostatic_tables"] == 12
        and integration["electrostatic_inputs"] == 20
        and integration["sdf_atoms"] == 9
        and integration["contact_pairs"] == 540
        and integration["synthetic_steps"] == 5
        and integration["resume_exact"]
        and integration["experimental_candidate"]
        and integration["frozen_unchanged"],
        "Incomplete CLI integration",
    )
    package = root / "src/molzoo/general_ff"
    files = {str(p.relative_to(package)): h.sha(p) for p in sorted(package.rglob("*.py"))}
    stamp = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    checkout = REPO / "src/molzoo/general_ff"
    check(
        stamp == release["engineering_sha256"]
        and files == {str(p.relative_to(checkout)): h.sha(p) for p in checkout.rglob("*.py")},
        "Different source in deployment and checkout",
    )
    runtime = root / h.RUNTIME
    check(h.sha(runtime / "SHA256SUMS") == release["runtime_sha256"], "MolPy manifest")
    for name in ("ff.py", "quickcheck.py", "requirements.txt", "README.md"):
        source = HERE / ("USAGE.md" if name == "README.md" else name)
        check(h.sha(root / name) == h.sha(source), f"Changed deployment file {name}")
    check(
        h.sha(root / "src/molzoo/__init__.py") == h.sha(checkout.parent / "__init__.py"),
        "Changed package entry point",
    )
    return dict(
        engineering_sha256=stamp,
        runtime_manifest_sha256=release["runtime_sha256"],
        molpy_binary_sha256=h.sha(runtime / "molpy/_core.abi3.so"),
        ordinary_sha256=h.sha(HERE / "ordinary.json"),
        harness_sha256=h.sha(HERE / "harness.py"),
        launcher_sha256=h.sha(HERE / "ff.py"),
        research_manifests=h.PINS,
        threads=h.THREADS,
        torch_threads=1,
        torch_interop=1,
    )


def native_totals(data):
    results = {}
    for schedule in ("default", "batched"):
        classical = [
            row[schedule]
            for group in ("example", "ordinary", "calibrated")
            for row in data[group].values()
        ]
        singles = sum(item["singles"] for item in classical)
        nve = [r for item in classical for r in item["nve"].values()]
        compact = list(data["compact"][schedule].values())
        check(len(classical) == 24 and singles == 696, "Classical coverage")
        check(len(nve) == 18 and all(r["steps"] == 512 for r in nve), "NVE coverage")
        check(
            len(compact) == 20
            and sum(r["files"] for r in compact) == 76
            and all(r["run"] for r in compact),
            "Multipole coverage",
        )
        if schedule == "default":
            check(all(r["input_match"] and r["table_match"] for r in compact), "Static inputs")
        energy = max(r["max_energy_component_kcal_mol"] for r in classical)
        force = max(r["max_force_component_kcal_mol_A"] for r in classical)
        check(
            max(r["max_table_delta"] for r in classical) < (1e-9 if schedule == "default" else 1e-3)
            and energy < (1e-8 if schedule == "default" else 1e-3)
            and force < (2e-7 if schedule == "default" else 1e-3),
            "Classical mismatch",
        )
        check(
            all(
                r["relative_to_peak_ke"] < 0.005 and r["max_K"] < 2000 and r["dt_fs"] == 0.1
                for r in nve
            ),
            "Short trajectory smoke test",
        )
        check(
            all(
                max(
                    r["energy_error_kcal_mol"],
                    r["force_error_kcal_mol_A"],
                    r["net_force_kcal_mol_A"],
                )
                < 1e-7
                for r in compact
            ),
            "Multipole mismatch",
        )
        results[schedule] = dict(
            singles=singles,
            trajectories=len(nve),
            table_max=max(r["max_table_delta"] for r in classical),
            energy_max=energy,
            force_max=force,
            drift_max=max(r["relative_to_peak_ke"] for r in nve),
            compact_singles=len(compact),
            compact_identical=sum(r["input_match"] for r in compact),
            compact_energy_max=max(r["energy_error_kcal_mol"] for r in compact),
            compact_force_max=max(r["force_error_kcal_mol_A"] for r in compact),
        )
    return results


def check_samples(row, repeats):
    samples = row["samples_ms"]
    check(len(samples) == repeats and min(samples) > 0, "Missing or invalid timing samples")
    actual = statistics.quantiles(samples, n=4, method="inclusive")
    check(
        all(
            math.isclose(value, row[key])
            for value, key in zip(actual, ("p25_ms", "median_ms", "p75_ms"), strict=True)
        ),
        "Incorrect timing quartiles",
    )
    return samples


def timings(run):
    def check_row(item):
        methods = item["timings"]
        baseline = methods["research" if "research" in methods else "compatibility"]
        for name, row in methods.items():
            samples = check_samples(row, run["repeats"])
            ratios = [a / b for a, b in zip(baseline["samples_ms"], samples, strict=True)]
            check(
                math.isclose(baseline["median_ms"] / row["median_ms"], row["speedup"])
                and math.isclose(statistics.median(ratios), row["paired_speedup"]),
                f"Inconsistent speedup in {name}",
            )

    sections = run["results"]
    check(run["warmup"] == 2 and run["repeats"] == 11, "Changed timing protocol")
    for part in ("build", "reuse", "electrostatics", "proximity"):
        check(
            len(sections[part])
            == {"build": 5, "reuse": 15, "electrostatics": 2, "proximity": 8}[part],
            f"Incomplete {part} benchmark",
        )
        for item in sections[part].values():
            check_row(item)
    check_row(sections["process"])
    check(sections["process"]["case"]["standalone"], "Missing standalone process timing")
    return sections


def fitting(data):
    sample, numerical = data["sample"], data["numerical"]
    check(
        sample["molecules"] == 64
        and sample["frames"] == 3200
        and sample["atoms"] == 2479
        and sample["split"] == "fit",
        "Training panel",
    )
    check(
        numerical["gradient_size"] == 142219
        and numerical["batch_exact"]
        and all(v == 0 for v in numerical["max_abs"].values())
        and all(v == 0 for v in numerical["statistics_max_abs"].values()),
        "Unexpected FP32 regression",
    )
    check(data["timing"]["repeats"] == 11 and data["timing"]["warmup"] == 3, "Training repeats")
    for timing in (data["timing"], data["public"]["timing"]):
        for kind in ("pack", "forward_backward"):
            row = timing[kind]
            for key in ("before", "after"):
                check_samples(row[key], data["timing"]["repeats"])
            check(
                math.isclose(
                    row["speedup"], row["before"]["median_ms"] / row["after"]["median_ms"]
                ),
                "Training speedup",
            )
    state = data["public"]["restart"]
    check(
        all(
            state[k]
            for k in (
                "resumed_model_exact",
                "resumed_optimizer_exact",
                "resumed_metrics_exact",
                "frozen_table_exact",
            )
        ),
        "Restart mismatch",
    )
    check(max(data["public"]["direct_max_abs"]["fp64"].values()) < 1e-8, "Public statistics drift")
    traces = data["public"]["training_only"]
    for key, rate in (("default", 0.0018), ("small_step", 0.0001)):
        trace = traces[key]
        check(
            trace["learning_rate"] == rate
            and trace["completed_updates"] == list(range(6))
            and all(
                len(trace[k]) == 6
                and min(trace[k]) >= 0
                and math.isclose(trace[k][0], state["first"][k])
                and (key != "default" or math.isclose(trace[k][1], state["second"][k]))
                for k in ("energy_rmse", "force_rmse", "loss")
            ),
            "Inconsistent five-step training trace",
        )


def check_projection_time(row):
    for key in ("before_ms", "after_ms", "paired_speedup"):
        lo, mid, hi = row[key]
        check(0 < lo <= mid <= hi, "Invalid projection quartiles")
    check(
        math.isclose(row["speedup"], row["before_ms"][1] / row["after_ms"][1]),
        "Invalid projection speedup",
    )


def check_scoring(data, data_root):
    """Cross-check panel coverage, reported extrema, and optionally the R157 originals."""
    check(
        data["panel_sha256"] == quality.PANEL_SHA
        and tuple(data["fields"]) == quality.FIELDS
        and data["datasets"].keys() == quality.SOURCES.keys()
        and data["default_absolute_tolerance"] == quality.TOLERANCE
        and data["atom_limit"] == quality.ATOM_LIMIT
        and data["projection"] == "standard, no calibration",
        "Scoring protocol",
    )
    if data_root:
        path = data_root / quality.PANEL
        check(h.sha(path) == quality.PANEL_SHA, "Different scoring panel")
        panel = json.loads(path.read_bytes())
    for key, row in data["datasets"].items():
        flagged, unfitted = {"spice": (10, 392), "scan": (0, 323)}[key]
        check(
            row["graphs"] == 2048
            and row["frames"] == quality.FRAMES[key]
            and row["flagged_frames"] == flagged
            and row["unfitted_lj_graphs"] == unfitted
            and row["history_sha256"] == quality.HISTORY_SHA[key]
            and (row["source"], row["source_bytes"]) == quality.SOURCES[key]
            and len(bytes.fromhex(row["evaluated_labels_sha256"])) == 32,
            f"Scoring coverage for {key}",
        )
        reference = None
        if data_root:
            path = data_root / quality.HISTORY / f"new-{key}-comparison.json"
            check(h.sha(path) == row["history_sha256"], f"Different R157 {key} history")
            check(panel["proof"][key] == row["declared_source_sha256"], "Different corpus")
            reference = json.loads(path.read_bytes())["full"]["metrics"]
        for mode, against in (("default", "R157 full"), ("batched", "default")):
            result = row[mode]
            metrics, changes = result["metrics"], result["max_abs_by_statistic"]
            check(
                result["against"] == against
                and result["worst_ids_match"]
                and set(metrics) == set(quality.METHODS)
                and set(changes) == set(quality.STATS)
                and all(set(item) == set(quality.STATS) for item in metrics.values()),
                f"Scoring schema or worst molecule mismatch for {key}/{mode}",
            )
            for stat in quality.STATS:
                for values in (changes[stat], *(t[stat] for t in metrics.values())):
                    check(len(values) == 3 and min(values) >= 0, "Invalid error vector")
                if reference is not None:
                    delta = [
                        max(abs(v[stat][j] - reference[m][stat][j]) for m, v in metrics.items())
                        for j in range(3)
                    ]
                    check(delta == changes[stat], f"Different {key}/{mode} {stat} errors")
            peak = max(max(v) for v in changes.values())
            check(peak == result["max_abs"], "Incorrect maximum difference")
            if mode == "default":
                check(peak < quality.TOLERANCE, "Historical scoring drift")
            else:
                bound = result["max_abs_graph_error_change"]
                check(
                    len(bound) == 3
                    and all(
                        max(v[i] for v in changes.values()) <= bound[i] + 1e-12 for i in range(3)
                    ),
                    "Inconsistent per-graph score change",
                )
            reference = metrics


def audit(root, directory, data_root=None):
    release = load(directory, "release")
    standalone = load(directory, "standalone")
    pins = authenticate(root, release, standalone)
    reports = {}
    for name, path in PROGRAMS.items():
        document = reports[name] = load(directory, name)
        env = document.get("environment", document.get("platform"))
        for field, expected in pins.items():
            check(env[field] == expected, f"Inconsistent {field} in {name}")
        check(env["script_sha256"] == h.sha(path), f"Changed program for {name}")
    base = reports["benchmark"]["environment"]
    for name, doc in reports.items():
        env = doc.get("environment", doc.get("platform"))
        for key in ("cpu", "python", "molpy", "numpy", "scipy", "torch"):
            check(env[key] == base[key], f"Platform change in {name}")
    standard, pages = (reports[k] for k in ("training", "training-pages-off"))
    scoring = reports["quality"]
    check_scoring(scoring, data_root)
    model = root / h.CLASSICAL / "models"
    check(
        scoring["encoder_index_sha256"] == h.sha(root / h.COMPACT / "weights/index.json")
        and scoring["contact_sha256"] == h.sha(model / "contact.json")
        and scoring["readouts"]
        == {
            tag: dict(name=quality.READOUTS[tag], settings_sha256=h.sha(model / file))
            for tag, file in (("140", "settings.json"), ("144", "joint.json"))
        },
        "Scored a different model",
    )
    tags = standard["sha256"]
    check(
        tags == pages["sha256"]
        and tags["benchmark"] == h.sha(PROGRAMS["training"])
        and tags["fit_sample"] == training_bench.LABELS
        and tags["encoder_index"] == scoring["encoder_index_sha256"],
        "Training input mismatch",
    )
    for key, folder, prefix, modules in (
        (
            "reference",
            HERE.parent / "bonded_profiles",
            "bonded_profiles",
            ("batches", "readout", "statistics"),
        ),
        (
            "candidate",
            root / "src/molzoo/general_ff",
            "molzoo.general_ff",
            ("encoder", "packing", "physics", "readout", "training"),
        ),
    ):
        check(
            tags[key] == {f"{prefix}.{name}": h.sha(folder / f"{name}.py") for name in modules},
            f"Changed {key} training implementation",
        )
    for data in (standard, pages):
        fitting(data)
    check(
        standard["sample"] == pages["sample"]
        and standard["platform"]["numpy_madvise_hugepage"] == "default"
        and pages["platform"]["numpy_madvise_hugepage"] == "0",
        "Changed training sample or page setting",
    )
    math_test = reports["projection"]
    check(
        len(math_test["timing"]["rows"]) == 40
        and len(math_test["shared"]["rows"]) == 4
        and math_test["timing"]["iterations"] == math_test["shared"]["iterations"] == 21,
        "Missing projection timings",
    )
    for row in math_test["timing"]["rows"]:
        check_projection_time(row)
    for row in math_test["shared"]["rows"]:
        check(row["projections"] == 12, "Incomplete shared projection")
        check_projection_time(row["separate_vs_shared"])
        check_projection_time(row["shared_vs_batched"])
    probes = math_test["numerical"]["projections"].values()
    count = sum(r["count"] for r in probes)
    check(
        count == 760 and all(max(r["max_abs"].values()) < 1e-9 for r in probes),
        "Projection regression",
    )
    series = reports["long-series"]
    for key in ("long_series", "high_symmetry"):
        item = series[key]
        for row in item["rows"]:
            check_projection_time(row)
        check(
            item["dense_plan"]["blocks"] == 1
            and item["plan"]["blocks"] > 1
            and len(item["rows"]) == 6
            and all(max(row["max_abs"].values()) < 1e-9 for row in item["rows"]),
            "Blocking regression",
        )
    return dict(
        release=release,
        standalone=standalone,
        native=native_totals(reports["native"]["results"]),
        environment=base,
        measurements=timings(reports["benchmark"]),
        repeats=reports["benchmark"]["repeats"],
        training=standard,
        quality=scoring,
        pages_off=pages,
        projection_count=count,
        shared=math_test["shared"]["rows"],
        series={k: series[k] for k in ("long_series", "high_symmetry")},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", required=True, type=Path)
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument("--data-root", type=Path, help="Also compare to the original R157 records")
    parser.add_argument("--html", type=Path, help="Optional offline benchmark viewer")
    args = parser.parse_args()
    report = audit(args.release.resolve(strict=True), args.results, args.data_root)
    if args.html:
        template = (HERE / "report.html.in").read_text()
        payload = json.dumps(report, sort_keys=True, allow_nan=False).replace("<", "\\u003c")
        check(template.count("__METRICS__") == 1, "Invalid report template")
        with args.html.open("x", encoding="utf-8") as output:
            output.write(template.replace("__METRICS__", payload))
    print(
        json.dumps(
            {
                **{k: report[k] for k in ("release", "native", "projection_count")},
                "scoring": {
                    k: dict(graphs=v["graphs"], frames=v["frames"], max_abs=v["default"]["max_abs"])
                    for k, v in report["quality"]["datasets"].items()
                },
            },
            sort_keys=True,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
