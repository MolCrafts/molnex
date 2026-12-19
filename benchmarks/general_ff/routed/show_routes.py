"""Make a self-contained, read-only report of network selection and physical checks."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ARMS = ("b7s", "b7e")


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(file, expected=None):
    if expected and checksum(file) != expected:
        raise ValueError("Unexpected file digest")
    return json.loads(file.read_text())


def compact(groups):
    return {
        key: dict(
            n=g["molecules"],
            scaffolds=g.get("scaffolds"),
            metrics=g["metrics"],
            contrasts={
                a: {s: v[s][:2] for s in ("mean", "lower", "upper")}
                for a, v in g.get("paired", {}).items()
            },
        )
        for key, g in groups.items()
    }


def template(root, arm, weights):
    meta = read(root / f"shards/{arm}/manifest.json")
    records = [json.loads(l) for l in (root / f"runs/{arm}/metrics.jsonl").read_text().splitlines()]
    check = read(root / f"calibration/{arm}/review.json")
    if (
        meta["source"] != weights[arm]
        or len(records) != 9
        or records[-1]["step"] != 148136
        or check["parent"] != weights["b5all"]
    ):
        raise ValueError("Mismatched training run")
    return dict(
        files=meta["files"],
        size=meta["parameters"],
        logs=records,
        gpu={
            k: check[k] for k in ("headroom", "molecules_second", "trainable", "frozen", "peak_GiB")
        },
    )


def engine(root, arm, weights):
    a = root / "analysis"
    small = read(a / f"native-{arm}.json")
    report = read(a / f"bulk/{arm}/checks.json")
    replay = read(a / "native-replay.json")
    if (
        small["weights"] != weights[arm]
        or report["data"] != small["bulk_table"]
        or replay["runs"] != 7
        or report["atoms"] != 7800
    ):
        raise ValueError("Unmatched MD example")
    return dict(
        net=small["bulk_charge"],
        error=max(small["max_error"].values()),
        rms=report["static"]["force_rms"],
        energy=report["static"]["delta_kcal_per_atom"],
        drift=report["dynamics"]["max_abs_drift_kcal_per_atom"],
        charge_change=report["dynamics"]["max_charge_change"],
        forces=replay["results"][arm]["shards"]["max_force_delta_error"],
    )


def advanced(folder, weights):
    output = {}
    for arm in ("b5x", "b5all"):
        p = read(folder / f"analysis/{arm}.json")
        calls = read(folder / f"analysis/{arm}-calls.json")
        water = read(folder / f"analysis/{arm}-accuracy.json")
        if (
            p["weights"] != weights[arm]
            or p["cases"] != 75
            or p["frames"] != 450
            or water["weights"] != weights[arm]
            or calls["engine"] != p["engine"]
        ):
            raise ValueError("Missing AMOEBA validation")
        modes = {}
        for name, row in calls["results"].items():
            case = p["results"][f"water2/{name}/base"]
            modes[name] = dict(
                permanent=case["thermo"][0][7],
                polar=case["thermo"][0][8],
                calls=row["counts"],
                error=case["errors"]["force"],
                files=case["engine_files"],
            )
        output[arm] = dict(modes=modes, maxima=p["checks"], water=water["H2O"])
    return output


def collect(root, scale, switches):
    analysis = root / "analysis"
    result = read(analysis / "route_report.json")
    weights = result["models"]
    records = read(analysis / "route_records.json", result["records"])
    source = read(root / "probes/panel.json", result["panel"])
    coverage = read(analysis / "coverage_report.json")
    verified = read(analysis / "verification.json")
    t = read(analysis / "route_timings.json")
    parent = read(scale / "analysis/scale_report.json")
    dimer = read(root / "interaction/analysis/interactions.json")
    if (
        len(records["records"]["base"]) != 288
        or len(records["records"]["alt"]) != 96
        or verified["static_values"] != 13440
        or verified["preferred_direct"] != result["primary"]["preferred_direct"]
        or coverage["groups"]["all"]["molecules"] != 643430
        or dimer["meta"]["weights"] != weights
        or dimer["groups"]["main"]["n"] != 1608792
        or any(checksum(root / f"runs/{k}/model.pt") != v for k, v in weights.items())
        or any(weights[k] != v for k, v in t["checkpoints"].items())
        or any(weights[k] != v for k, v in parent["models"].items())
        or any(weights[k] != v for k, v in coverage["meta"]["models"].items())
    ):
        raise ValueError("Missing or mismatched evidence")
    examples = {
        r["uid"]: dict(
            z=r["z"],
            pairs=r["graph"]["pairs"],
            x=r["x"],
            alt=r["alt"]["x"] if r["alt"] else None,
            smiles=r["smiles"],
            q=records["charges"][r["uid"]],
        )
        for r in source["records"]
    }
    return dict(
        weights=weights,
        primary=result["primary"],
        parent=parent["primary"],
        checks=result["checks"],
        combinations=result["element_combinations"],
        qm={k: compact(result[k]) for k in ("base", "alt")},
        records=records["records"],
        molecules=examples,
        population=compact(coverage["groups"]),
        population_drift=coverage["max_drift"],
        energy=dimer["groups"],
        training={a: template(root, a, weights) for a in ARMS},
        timings=t,
        native={a: engine(root, a, weights) for a in ARMS},
        switches=advanced(switches, weights),
    )


def render(data, path):
    raw = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    text = Path(__file__).with_name("routes.html.in").read_text()
    if text.count("__ROUTES__") != 1:
        raise ValueError("Invalid report template")
    path.write_text(text.replace("__ROUTES__", raw.replace("<", r"\u003c")))
    print(path, checksum(path))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("root", "scale", "switches", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    render(collect(args.root, args.scale, args.switches), args.out)
