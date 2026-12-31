"""Evaluate one frozen table on the source and an isolated, distinct target."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

import qm_provenance
from conditioned.compare import inspect_new
from consensus.anchored import SPEC
from consensus.distinct import SEAL
from consensus.measure import FROZEN
from consensus.prepare import PREVIOUS, read_receipt
from consensus.statistics_transfer import MODELS, PHASES, tabulate
from consensus.target_qm import CALCULATOR, PANEL, SELECTED, SOURCE
from medium.assess import verified_scores
from medium.qm_metrics import COLUMNS
from medium.static_tables import charge_checks
from medium.validate_reference import SCALES, checked, digest, read
from predict import graph
from report import paired
from train import load_weights, save_json

CONTROLS = "2d7ac18128f5dfcf9393c1c38c23600f6ab220bd3cf1006a1942229cea37743f"
ARCHIVED_TARGET = "8a54a78d736c35e85ad113d0c5788e4d2cf7bc27e11862c46311e672c414b8fa"


def provenance(a):
    checked(a.root / "initial-spec.md", SPEC)
    seal = read_receipt(a.root / "analysis/frozen.json", SEAL, "anchored.py")
    static = read(checked(a.root / "analysis/static.json", seal["charges"]))
    selected = read_receipt(a.root / "probes/selection.json", SELECTED, "distinct.py")
    original = read(checked(a.geometry / "probes/panel.json", SOURCE))
    target = read(checked(a.root / "probes/panel.json", PANEL))
    if (
        seal["sources"] != SOURCE
        or seal["prior"] != FROZEN
        or seal["protocol"] != SPEC
        or selected["seal"] != SEAL
        or selected["protocol"] != SPEC
        or target["selection"] != SELECTED
        or any(
            target[k] != original[k]
            for k in ("grid_level", "method", "scales", "basis", "origin", "spin")
        )
        or tuple(map(str, original["scales"])) != SCALES
        or len(static) != 423
        or len(target["records"]) != 126
    ):
        raise ValueError("Incompatible source and target registration")
    earlier = read(checked(a.ensemble / "analysis/frozen.json", FROZEN))
    parent = read(checked(a.ensemble / "analysis/charges.json", earlier["charges"]))
    controls = load_weights(checked(a.geometry / "analysis/controls.pt", CONTROLS), "cpu")
    sources = {r["uid"]: r for r in original["records"] if r["band"].startswith("medium_")}
    targets = {r["uid"]: r for r in target["records"]}
    distance = {r["uid"]: r for r in selected["all_valid"]}
    pairs = {r["uid"]: r for r in selected["records"]}
    if (
        len(sources) != 432
        or set(distance) != set(static)
        or set(pairs) != set(targets)
        or set(targets) != {uid for uid, v in distance.items() if v["selected"]}
    ):
        raise ValueError("Altered population")
    rows = []
    max_error = 0.0
    for uid, known in static.items():
        s = sources[uid]
        d = distance[uid]
        if s["net"] != d["net"] or any(known[k] != parent[uid][k] for k in ("mean8", "c8", "b8m")):
            raise ValueError("Different source charges")
        q = {k: torch.as_tensor(v, dtype=torch.double) for k, v in known.items()}
        q["b7s"] = controls[uid]["b7s"]
        if set(q) != set(MODELS):
            raise ValueError("Unexpected charge set")
        g = graph(s["z"], s["graph"])
        max_error = max(max_error, *(charge_checks(v, s, g) for v in q.values()))
        delta = {k: d[k] for k in ("source", "generated")}
        if uid in pairs:
            t = targets[uid]
            metadata = pairs[uid]
            if (
                any(t[k] != s[k] for k in ("group", "band", "z", "net"))
                or any(metadata[k] != v for k, v in delta.items())
                or metadata["group"] != s["group"]
                or metadata["n"] != len(s["z"])
            ):
                raise ValueError("Target identity drift")
            delta["symmetry"] = metadata["symmetry"]
        rows.append((dict(uid=uid, group=s["group"], net=s["net"], distance=delta), q))
    return original, target, sources, targets, rows, max_error


def score(row, charges, root, mesh, panel, stamp, calculator=qm_provenance.ARCHIVED):
    prefix = row["uid"] + "_base"
    path = checked(root / "probes" / (prefix + ".npz"), stamp)
    with np.load(path) as data:
        ref = dict(data)
    points = {k: mesh[prefix + "_" + k] for k in SCALES}
    qm_provenance.calculator(ref, calculator)
    if str(ref["panel_hash"]) != panel:
        raise ValueError("Wrong electronic structure record")
    if panel == SOURCE:
        info = inspect_new(row, ref, points)
    else:
        x = np.asarray(row["x"])
        de = abs(float(ref["electrons"]) - (sum(row["z"]) - row["net"]))
        if (
            panel != PANEL
            or str(ref["version"]) != "2.15.1"
            or x.shape != (len(row["z"]), 3)
            or not np.isfinite(x).all()
            or abs(x.mean(0)).max() > 1e-9
            or bool(ref["iodine"]) != (53 in row["z"])
            or not de < 1e-6
            or ref["dipole"].shape != (3,)
            or not np.isfinite(np.r_[ref["dipole"], ref["energy"], ref["homo"]]).all()
            or int(ref["nao"]) <= 0
            or not float(ref["seconds"]) > 0
        ):
            raise ValueError("Inconsistent target metadata")
        for k, p in points.items():
            y = ref[k]
            if (
                p.shape != (len(y), 3)
                or y.shape != (len(y),)
                or not len(y)
                or not np.isfinite(p).all()
                or not np.isfinite(y).all()
            ):
                raise ValueError("Invalid target grid")
        info = dict(
            points=sum(len(p) for p in points.values()),
            homo=float(ref["homo"]),
            positive_homo=bool(ref["homo"] > 0),
            electron_error=de,
            seconds=float(ref["seconds"]),
            newton=bool(ref["newton"]),
        )
    values, err = verified_scores(
        row["x"], {k: (v, None) for k, v in charges.items()}, points, ref, None
    )
    return dict(scores=values, reference=stamp, numpy_error=err, **info)


def compare_summary(rows, report):
    chosen = [v for v in rows if "target" in v]
    for frame in PHASES:
        for label, contrast in report["groups"][frame]["paired"].items():
            model, control = label.split("-minus-")
            batch = ("source", "target") if frame == "average" else (frame,)
            diff = np.mean(
                [
                    [
                        np.subtract(r[k]["scores"][model], r[k]["scores"][control])[:2]
                        for r in chosen
                    ]
                    for k in batch
                ],
                axis=0,
            )
            b = paired(diff, [r["group"] for r in chosen], replicates=4096)
            for field in ("mean", "lower", "upper"):
                np.testing.assert_allclose(b[field], contrast[field], atol=1e-11, rtol=0)


def check_completion(done, targets):
    """A result catalog must identify one matching driver and PBE0 calculator."""
    producers = (
        (ARCHIVED_TARGET, qm_provenance.ARCHIVED),
        (digest(Path(__file__).with_name("target_qm.py")), CALCULATOR),
    )
    if (
        done["panel"] != PANEL
        or (done["code"], done["calculator"]) not in producers
        or set(done["files"]) != set(targets)
        or done["selection"] != SELECTED
    ):
        raise ValueError("Wrong target completion log")


@torch.inference_mode()
def run(a):
    original, target, sources, targets, cache, drift = provenance(a)
    print("verified", len(cache), len(targets), drift, flush=True)
    if a.check_inputs:
        return
    done = read(a.root / "probes/complete.json")
    check_completion(done, targets)
    previous = a.geometry / "analysis"
    meta = read(previous / "primary.json")
    if meta["tables"] != PREVIOUS:
        raise ValueError("Control drift")
    ledger = read(checked(previous / "primary-references.json", meta["references"]))
    prior = {r["uid"]: r for r in read(checked(previous / "primary-records.json", meta["results"]))}
    c8 = read(a.ensemble / "analysis/primary.json")
    if c8["frozen"] != FROZEN:
        raise ValueError("C8 table drift")
    control = {
        r["uid"]: r
        for r in read(checked(a.ensemble / "analysis/primary-records.json", c8["records"]))
    }
    rows = []
    errors = []
    with (
        np.load(checked(a.geometry / "probes/points.npz", original["points_sha256"])) as mesh,
        np.load(checked(a.root / "probes/points.npz", target["points_sha256"])) as test,
    ):
        for row, charges in cache:
            uid = row["uid"]
            stamp = ledger[uid + "_base"]["sha256"]
            row["source"] = score(sources[uid], charges, a.geometry, mesh, SOURCE, stamp)
            for name in ("b8m", "b7s", "single", "c8", "mean8"):
                old = (
                    control[uid]["base"]["scores"][name]
                    if name in ("c8", "mean8")
                    else prior[uid]["scores"]["matched" if name == "single" else name]
                )
                errors.append(float(abs(np.subtract(row["source"]["scores"][name], old)).max()))
            if uid in targets:
                # Both calls receive the same charge tensors. No alternative-geometry
                # charge or prediction is ever loaded here.
                row["target"] = score(
                    targets[uid],
                    charges,
                    a.root,
                    test,
                    PANEL,
                    done["files"][uid],
                    done["calculator"],
                )
            rows.append(row)
            if len(rows) % 100 == 0:
                print(len(rows), flush=True)
    if max(errors) > 1e-9:
        raise ValueError("Source controls not reproducible")
    statistics = tabulate(rows)
    compare_summary(rows, statistics)
    out = a.root / "analysis"
    path = out / "transfer-records.json"
    save_json(rows, path)
    frames = [r[k] for r in rows for k in ("source", "target") if k in r]
    report = dict(
        frozen=SEAL,
        panel=PANEL,
        selection=SELECTED,
        records=digest(path),
        controls=CONTROLS,
        metrics=COLUMNS,
        frames=len(frames),
        molecules=len(rows),
        targets=len(targets),
        charge_error=drift,
        source_error=max(errors),
        numpy_error=max(r["numpy_error"] for r in frames),
        electron_error=max(r["electron_error"] for r in frames),
        points=sum(r["points"] for r in frames),
        target_points=sum(r["target"]["points"] for r in rows if "target" in r),
        **statistics,
    )
    save_json(report, out / "transfer.json")
    for k in (*PHASES, "target/distinct"):
        print(
            k,
            {
                m: np.round(v["mean"][:2], 5).tolist()
                for m, v in report["groups"][k]["metrics"].items()
            },
        )
    print(report["gates"], report["passed"], report["source_error"], report["numpy_error"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "geometry", "ensemble"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--check-inputs", action="store_true")
    torch.set_num_threads(1)
    run(parser.parse_args())
