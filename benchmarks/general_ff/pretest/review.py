"""Recheck the pretest evidence offline with NumPy. Never loads models or HDF5 labels."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RELEASE = "a19fbdc434b92b18ada2e665f21184a12c9c5d4dbc3a04f7497ebdbdbfe62e69"
DRAW = "65141f72f5cfdd37ff63139934d7449215d7f6c20af9001b6dab204c0187fab1"
# Ordered (panel, UID, frame count) projection of the coordinate-verified roster.
# DRAW also covers scaffold keys, which are not present in the portable scores.
SCORE_ROSTER = "d2b0af801b1181c5e595f98c299a70ecaa8f066f17034248f0a419e21325dba0"
NATIVE = "1b13a2d7db035a32e39d600728a87efdbd05c6e521a1416a2ccd0c5df93508ac"
COUNTS = {
    "spice/fit": (32, 1600),
    "scan/fit": (32, 768),
    "spice/dev": (12, 600),
    "scan/dev": (12, 288),
    "spice/common": (64, 3199),
    "scan/common": (62, 1366),
}


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    def unique(items):
        result = dict(items)
        check(len(items) == len(result), "Repeated JSON key")
        return result

    data = json.loads(path.read_bytes(), object_pairs_hook=unique)
    json.dumps(data, allow_nan=False)
    return data


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=2e-12, atol=2e-12)


def check_scores(study):
    """Recompute all development and training statistics, independently of evaluation.py."""
    check(set(study["scores"]) == set(study["summary"]) == set(COUNTS), "Missing panel")
    rows = [
        [tag, r["uid"], r["frames"]]
        for tag in sorted(COUNTS)
        for r in study["scores"][tag]["series"]
    ]
    digest = hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()
    check(digest == SCORE_ROSTER, "Wrong series identity, order or frame count")
    check(
        study["fields"] == ["relative_energy_rmse", "force_component_rmse", "energy_range_abs"],
        "Changed scoring fields",
    )
    check(study["bootstrap"] == dict(seed=140144, draws=4096), "Changed paired draws")
    seen = set()
    models = study["models"]
    check(len(models) == 17 and study["encoder_parameters"] == 1_134_592, "Model coverage")
    raw = (json.dumps(models, sort_keys=True, separators=(",", ":")) + "\n").encode()
    check(
        hashlib.sha256(raw).hexdigest() == study["frozen_candidates_sha256"], "Changed model lock"
    )
    for tag, (n, frames) in COUNTS.items():
        panel = study["scores"][tag]
        summary = study["summary"][tag]
        series = panel["series"]
        identifiers = [r["uid"] for r in series]
        check(
            len(set(identifiers)) == n == len(series) == summary["graphs"]
            and not seen.intersection(identifiers),
            "Panel overlaps",
        )
        seen.update(identifiers)
        counts = study["panel"]["counts"][tag]
        elements = {z for r in series for z in r["elements"]}
        check(
            n == counts["selected"]
            and counts["mbis_role"] == ("fit" if tag.endswith("/common") else "absent")
            and frames == sum(r["frames"] for r in series) == summary["frames"] == counts["frames"]
            and summary["elements"]
            == {str(z): sum(z in r["elements"] for r in series) for z in elements}
            and summary["flagged"] == sum(r["flagged"] for r in series)
            and summary["unfitted_lj_graphs"] == sum(bool(r["unfitted_lj"]) for r in series),
            "Frame coverage",
        )
        names = panel["models"]
        check(
            set(names) == set(summary["metrics"]) == set(models) and len(names) == len(models),
            "Model order",
        )
        values = np.asarray([r["errors"] for r in series])
        check(values.shape == (n, len(names), 3) and values.min() >= 0, "Score shape or range")
        draws = np.random.default_rng(140144).integers(n, size=(4096, n))
        for j, name in enumerate(names):
            rec = summary["metrics"][name]
            test = values[:, j]
            for metric, expected in (
                ("mean", test.mean(0)),
                ("median", np.median(test, 0)),
                ("p95", np.percentile(test, 95, axis=0)),
                ("worst", test.max(0)),
            ):
                close(rec[metric], expected)
            check(rec["worst_ids"] == [identifiers[i] for i in test.argmax(0)], "Worst graph")
            control = "spice" if name.startswith(("spice", "w")) else "joint"
            if name in ("spice", "joint"):
                control = "joint" if name == "spice" else "spice"
            check(rec["against"] == control, "Wrong comparator")
            ref = values[:, names.index(control)]
            pair = rec["paired"]
            delta = test - ref
            close(pair["delta"], delta.mean(0))
            close(pair["relative_pct"], (test.mean(0) / ref.mean(0) - 1) * 100)
            close(
                pair["p95_delta_pct"],
                100 * (np.percentile(test, 95, axis=0) / np.percentile(ref, 95, axis=0) - 1),
            )
            close(pair["largest_delta"], delta.max(0))
            check(
                pair["largest_delta_ids"] == [identifiers[i] for i in delta.argmax(0)],
                "Worst delta",
            )
            for key, mask in (("wins", delta < 0), ("ties", delta == 0), ("losses", delta > 0)):
                close(pair[key], mask.sum(0))
            contrast = test[draws].mean(1) - ref[draws].mean(1)
            close(pair["interval95"], np.percentile(contrast, [2.5, 97.5], axis=0))
            close(
                pair["relative_interval95_pct"],
                np.percentile(contrast / ref[draws].mean(1) * 100, [2.5, 97.5], axis=0),
            )
    check(len(seen) == 214 and study["panel"]["selection_sha256"] == DRAW, "Roster")
    check(
        set(study["screen"])
        == {"late", "calibrated", "interpolated", "spice48", "spice32", "joint48", "joint32"}
        and study["limits"] == dict(mean_pct=1.0, p95_pct=3.0, readout_saving_pct=20.0),
        "Screen rules",
    )
    for name, model in models.items():
        reference = "spice" if name.startswith(("spice", "w")) else "joint"
        check(model["reference"] == reference, "Model reference")
        ref = models[reference]
        for key in ("readout_parameters", "total_parameters", "total_weight_bytes"):
            close(model[key + "_saved_pct"], 100 * (1 - model[key] / ref[key]))
        params = {32: 45515, 48: 87467, 64: 142219}[model["width"]] * model["networks"]
        check(
            params == model["readout_parameters"]
            and model["total_parameters"] == params + 1134592
            and model["total_weight_bytes"] == params * 4 + 1134592 * 8,
            "Weight count",
        )
        if name not in study["screen"]:
            continue
        contrasts = [
            row["metrics"][name]["paired"]
            for tag, row in study["summary"].items()
            if not tag.endswith("/fit")
        ]
        mean = max(max(c["relative_pct"][:2]) for c in contrasts)
        tail = max(max(c["p95_delta_pct"][:2]) for c in contrasts)
        record = study["screen"][name]
        check(record["reference"] == reference, "Screen reference")
        close(
            record["upper95_mean_pct"],
            max(max(c["relative_interval95_pct"][1][:2]) for c in contrasts),
        )
        for label, key in (
            ("largest_mean_pct", "relative_pct"),
            ("largest_p95_pct", "p95_delta_pct"),
        ):
            peak, panel_key, field = record[label]
            check(
                not panel_key.endswith("/fit") and field in study["fields"][:2],
                "Wrong worst-case metadata",
            )
            close(
                peak,
                study["summary"][panel_key]["metrics"][name]["paired"][key][
                    study["fields"].index(field)
                ],
            )
        close((mean, tail), (record["largest_mean_pct"][0], record["largest_p95_pct"][0]))
        passed = dict(
            mean=mean <= 1, p95=tail <= 3, saving=params <= 0.8 * ref["readout_parameters"]
        )
        check(passed == record["tests"] and all(passed.values()) == record["eligible"], "Decision")


def check_fit(s, b):
    train = s["training"]
    direct = train["direct"]
    check(
        direct["graphs"] == 64
        and direct["frames"] == 2368
        and max(direct["energy_mse"], direct["force_mse"]) < 1e-8
        and direct["directional_force"] < 2e-6,
        "Force convention",
    )
    check(
        set(train["gradient"]) == {"spice", "spice48"}
        and all(
            0 <= g["relative"] < 1e-4 and g["parameters"] == s["models"][k]["readout_parameters"]
            for k, g in train["gradient"].items()
        ),
        "Gradient",
    )
    trials = train["trials"]
    check(
        len(trials) == 8
        and {(v["width"], v["lr"], v["seed"]) for v in trials.values()}
        == {(w, r, k) for w in (48, 64) for r in (0.0001, 0.0018) for k in (140, 144)},
        "Trial roster",
    )
    for key, v in trials.items():
        check(
            v["exact"]
            and v["width"] == s["models"][key]["width"]
            and v["clip"] == 8
            and 0 <= v["clipped"] <= v["steps"]
            and v["steps"] == 16
            and v["restored_from"] == 7
            and v["batch"] == 16
            and v["update_l2"] > 0
            and len(v["fit_loss"]) == 6
            and v["before"]["loss"] == v["fit_loss"][0]
            and v["after"]["loss"] == v["fit_loss"][-1],
            "Bounded restart",
        )
    native = s["native"]
    singles = {key for key, model in s["models"].items() if model["networks"] == 1}
    check(
        native["singles"] == len(native["cases"]) == 32
        and set(native["cases"]) == {f"{d}/{k}" for k in singles for d in ("scan", "spice")},
        "LAMMPS coverage",
    )
    close(native["max_abs"], np.max(list(native["cases"].values()), axis=0))
    check(native["max_abs"][0] < 1e-8 and native["max_abs"][1] < 2e-7, "Single point")
    r = b["restart"]
    check(
        b["device"] == "cpu"
        and b["source"]["distinct_training_scaffolds"] == 10
        and b["parameters"] == 37689356
        and b["trainable"] == 36487430
        and r["independent_process"]
        and r["checkpoint_step"] == 1
        and r["final_step"] == 2
        and r["equal_model_optimizer_schedule_accumulators"]
        and r["equal_final_gradients"]
        and max(b["comparisons"]["max_abs_errors"].values()) < 1e-8,
        "B8-M pretest",
    )
    ready = b["production_readiness"]
    data = ready["molpy"]
    seals = data["training_sha256"] == ready["scale_required_seal"] == ready["medium_required_seal"]
    native_match = data["registered_extension_sha256"] == b["extension_sha256"]
    problems = {
        "training_seal_conflict": not seals,
        "historical_sources_changed": bool(ready["changed_source_files"]),
        "different_molpy_extension": not native_match,
        "hardware_mismatch": not ready["hardware"]["matches"],
    }
    for group in ("cached_blocks", "resident_fields"):
        present, expected = (data[group + suffix] for suffix in ("_present", "_expected"))
        check(0 <= present <= expected and expected > 0, "Invalid inventory")
        problems["missing_" + group] = present < expected
    blockers = {name for name, blocked in problems.items() if blocked}
    check(
        ready["historical_contract_verified"]
        and data["train_before_geometry"] - data["excluded_geometry"]
        == data["train_after_geometry"]
        == 2168604
        and ready["new_seal_accepted_by_both"] == seals
        and ready["registered_extension_matches_runtime"] == native_match
        and set(ready["blockers"]) == blockers
        and ready["status"] == ("blocked" if blockers else "needs calibration"),
        "Readiness evidence",
    )


def check_speed(row):
    counts = row["counts"]
    check(
        counts["blocks"]
        == sum(counts[k + "_blocks"] for k in ("reduced", "small", "low_symmetry", "incompatible"))
        and 0 < counts["encoded_atoms"] <= counts["atoms"]
        and 0 < counts["message_edges"] <= counts["directed_edges"] == 2 * counts["bonds"]
        and 0 < counts["transfer_bonds"] <= counts["bonds"]
        and min(row["max_abs"].values()) >= 0,
        "Inconsistent encoder counts or errors",
    )
    for stage in ("encoder", "readout", "build"):
        series = row["timing"][stage]
        x, y = (np.asarray(series[k + "_samples_ms"]) for k in ("baseline", "reduced"))
        check(x.shape == y.shape == (12,) and min(x.min(), y.min()) > 0, "Timing coverage")
        close(
            [
                series["baseline_ms"],
                series["reduced_ms"],
                series["speedup"],
                series["paired_speedup"],
            ],
            [np.median(x), np.median(y), np.median(x) / np.median(y), np.median(x / y)],
        )
    errors = row["max_abs"]
    passed = (
        max(errors["charge_e"], errors["net_charge_e"]) < 1e-10
        and errors["energy_kcal_mol"] < 1e-8
        and errors["force_kcal_mol_A"] < 2e-7
    )
    timings = row["timing"]["build"]
    check(
        passed == row["passed"]
        and row["candidate"] == (passed and timings["reduced_ms"] <= 0.95 * timings["baseline_ms"]),
        "Incorrect speed decision",
    )
    # Diagnostic only. Keep paired observations together when resampling
    # the ratio of the two medians used in the predetermined screen.
    x = np.array(timings["baseline_samples_ms"])
    y = np.array(timings["reduced_samples_ms"])
    draws = np.random.default_rng(137).integers(12, size=(4096, 12))
    change = 100 * (1 - np.median(y[draws], axis=1) / np.median(x[draws], axis=1))
    row["diagnostic"] = dict(
        ci95_pct=np.quantile(change, [0.025, 0.975]).tolist(),
        faster=int((y < x).sum()),
        reduction_pct=100 * (1 - np.median(y) / np.median(x)),
    )


def sensitivity(study):
    """Fit endpoints against their own starting states and simple robustness checks.

    No outcome here changes the prespecified reference or promotes a candidate.
    For the leave-one-out lower bound, let each development panel independently
    drop whichever graph most improves the candidate's result for each metric.
    """
    result = {}
    removal = {}
    for tag, data in study["scores"].items():
        if tag.endswith("/fit"):
            continue
        names = data["models"]
        scores = np.array([r["errors"] for r in data["series"]])
        mu = scores.mean(0)
        change = {}
        for key, trial in study["training"]["trials"].items():
            start = "spice48" if trial["width"] == 48 else "spice"
            change[key] = (100 * (mu[names.index(key)] / mu[names.index(start)] - 1)).tolist()
        result[tag] = change
        masks = {
            field: np.array([not r[field] for r in data["series"]])
            for field in ("flagged", "unfitted_lj")
        }
        for key, candidate in study["screen"].items():
            x, y = (scores[:, names.index(k), :2] for k in (key, candidate["reference"]))
            best_removal = ((x.sum(0) - x) / (y.sum(0) - y) - 1).min(0).max() * 100
            record = removal.setdefault(key, {})
            for field, number in (
                ("one_per_panel", best_removal),
                *(
                    (f"without_{field}", 100 * (x[mask].mean(0) / y[mask].mean(0) - 1).max())
                    for field, mask in masks.items()
                ),
            ):
                record[field] = max(record.get(field, -100.0), float(number))
    return dict(own_initial_mean_change_pct=result, max_mean_regression_pct=removal)


def audit(root):
    s, b, t, c = (read(root / (name + ".json")) for name in ("study", "mbis", "symmetry", "cost"))
    check(
        s["identity"]["release"] == t["sha256"]["release"] == c["release"] == RELEASE,
        "Different weight releases",
    )
    check(s["identity"]["molpy_binary"] == b["extension_sha256"] == NATIVE, "MolPy extension")
    ordinary = HERE / "ordinary.json"
    if not ordinary.exists():
        ordinary = HERE.parent / "engineering/ordinary.json"
    check(sha(ordinary) == t["sha256"]["ordinary"], "Changed example templates")
    check(
        set(s["identity"]["scripts"])
        == {"PROTOCOL.md", "study.py", "panel.py", "compress.py", "exercise.py", "evaluation.py"}
        and set(c["source_sha256"])
        == {"symmetry.py", "symmetry_bench.py", "cost.py", "compress.py", "panel.py"},
        "Missing source pins",
    )
    for pins in (
        s["identity"]["scripts"],
        c["source_sha256"],
        {"symmetry.py": t["sha256"]["symmetry"], "symmetry_bench.py": t["sha256"]["script"]},
    ):
        for name, pin in pins.items():
            check(Path(name).name == name and sha(HERE / name) == pin, "Changed source " + name)
    check_scores(s)
    check_fit(s, b)
    check(
        c["graphs"] == 214 and c["frames"] == 7821 and c["selection_sha256"] == DRAW, "Timing panel"
    )
    check(
        c["width"]["graphs"] == 64
        and set(c["width"]["models"]) == {"spice", "joint", *s["screen"]}
        and all(s["models"][k] == m for k, m in c["width"]["models"].items()),
        "Different model in timing test",
    )
    for group, n in (
        (c["equivalent"], 214),
        (t["panels"]["ordinary"], 95),
        (t["panels"]["low_symmetry"], 8),
    ):
        for mode in ("default", "batched"):
            check(
                group[mode]["batched"] == (mode == "batched")
                and group[mode]["counts"]["graphs"] == n
                and group[mode]["counts"] == group["default"]["counts"],
                "Inconsistent timing inputs",
            )
            check_speed(group[mode])
    check(set(c["width"]["timings"]) == {"default", "batched"}, "Missing timing mode")
    for mode in c["width"]["timings"].values():
        check(set(mode) == {"readout", "build"}, "Missing timing stage")
        for group in mode.values():
            check(set(group) == {"spice", "joint", "spice48", "spice32"}, "Missing timing control")
            for row in group.values():
                x = np.asarray(row["samples_ms"])
                check(x.shape == (12,) and x.min() > 0, "Width timing")
                close(row["median_ms"], np.median(x))
                close(row["median_ratio_to_spice"], np.median(x / group["spice"]["samples_ms"]))
    # The report embeds only aggregates. Molecular error rows stay in the receipt.
    return dict(
        study={k: v for k, v in s.items() if k != "scores"},
        mbis=b,
        symmetry=t,
        cost=c,
        sensitivity=sensitivity(s),
    )


def check_roster(runtime, results):
    """Check dataset identities using the checkout, MolPy and coordinates only."""
    import molpy

    from pretest import panel

    check(sha(Path(molpy.__file__).parent / "_core.abi3.so") == NATIVE, "Unexpected MolPy version")
    full = read(results / "study.json")
    for name, pin in full["identity"]["context"].items():
        check(sha(HERE.parent / name) == pin, "Different input code")
    items, proof = panel.select(runtime)
    check(proof == full["panel"] and len({x.key for x in items}) == 214, "Different source panel")
    for tag, scores in full["scores"].items():
        expected = [(i.uid, i.row["frames"]) for i in items if f"{i.domain}/{i.split}" == tag]
        check(
            expected == [(s["uid"], s["frames"]) for s in scores["series"]],
            "Role or series mismatch",
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument("--html", type=Path)
    parser.add_argument(
        "--runtime",
        type=Path,
        help="Also check MolPy graph roles and coordinates from the checkout",
    )
    args = parser.parse_args()
    data = audit(args.results)
    if args.runtime:
        check_roster(args.runtime, args.results)
    if args.html:
        template = (HERE / "report.html.in").read_text()
        check(template.count("__EVIDENCE__") == 1, "Template marker")
        payload = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
        with args.html.open("x") as output:
            output.write(template.replace("__EVIDENCE__", payload))
    print(
        json.dumps(
            dict(
                graphs=data["cost"]["graphs"],
                frames=data["cost"]["frames"],
                states=len(data["study"]["models"]),
                passed=[name for name, r in data["study"]["screen"].items() if r["eligible"]],
                production=data["mbis"]["production_readiness"]["status"],
            )
        )
    )


if __name__ == "__main__":
    main()
