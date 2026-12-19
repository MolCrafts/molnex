"""Open all signed 50 and 54 confirmation curves together. No fitting or model selection."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from angular_profile import samples
from directional_fit import assessment, authorization, freeze, native
from fixed_fit.contract import digest, read, require, save
from native_scans import audit, table


def qm(root, token, records, start, n):
    audit_record = read(root / "evidence/complete.json", token)
    manifest = read(root / "reference/manifest.json", audit_record["manifest"])
    require(
        manifest["source"] == digest(root / "records/design.json") == audit_record["source"]
        and audit_record["stats"]["counts"]["confirm"] == n * len(records),
        "Incorrect reference",
    )
    values = []
    for r in records:
        curve = []
        for k in range(n):
            name = r["key"] + "-" + str(k)
            frame = read(root / "reference/confirm" / (name + ".json"), manifest["records"][name])
            t = frame["result"]
            p = r["poses"][start + k]
            require(
                frame["tag"] == name
                and t["key"] == r["key"]
                and t["pose"] == k
                and t["identity"] == r["identity"]
                and t["angle"] == p["angle"]
                and t["distance"] == p["distance"]
                and t["level"] == "standard"
                and t["combined"]["converged"],
                "Mismatched label or geometry",
            )
            curve.append(t["interaction"])
        values.append(curve)
    a = np.array(values)
    require(a.shape == (16, n) and np.isfinite(a).all(), "Bad energy")
    return a


def observe(folder, entry, row):
    path = folder / "observed.npz"
    require(
        digest(path) == entry["arrays"]
        and digest(folder / "engine/frames.dump") == entry["outputs"]["dump"]
        and digest(folder / "engine/log.lammps") == entry["outputs"]["log"],
        "Changed native output",
    )
    with np.load(path, allow_pickle=False) as d:
        x, f, e = d["x"], d["f"], d["energy"]
    np.testing.assert_allclose(x, [p["x"] for p in row["poses"]], atol=1e-10, rtol=0)
    np.testing.assert_array_equal(e, entry["values"])
    return e, assessment.project(x, f, row["n"])


def evaluate(args):
    root = args.root
    profile = args.profile
    auth = read(profile / "evidence/open.json", args.permit)
    require(auth == authorization.signed(root, profile, auth["sealed"]), "Unverified comparison")
    model, weights = freeze.readout(root, auth["sealed"])
    active = auth["decision"] == "release"
    require(active == bool(args.candidate) == bool(args.overlay), "Wrong evaluation mode")
    book, rows = samples.join(profile, args.base, args.permit)
    previous = read(args.old / "index.json", args.grid)
    baseline = read(args.current / "index.json", args.baseline)
    require(
        previous["phase"] == baseline["phase"] == "confirm"
        and previous["failures"] == 0
        and baseline["link"] == args.grid
        and previous["permit"] == baseline["permit"] == args.permit
        and baseline["engine"] == samples.ENGINE
        and previous["engine"] == audit.SERIAL
        and previous["external"]
        == baseline["external"]
        == digest(profile / "records/ff26-confirm.json")
        and len(previous["records"]) == 96
        and len(baseline["records"]) == 16
        and baseline["passed"],
        "Changed native experiment",
    )
    if active:
        overlay = read(args.candidate / "index.json", args.overlay)
        require(
            overlay["stage"] == "confirm"
            and overlay["permit"] == args.permit
            and overlay["sources"]["release"] == auth["sealed"]
            and overlay["previous"] == args.baseline
            and len(overlay["records"]) == len(weights) * 16,
            "Changed candidate",
        )
    models = ("p2", "ff26", *(sorted(weights) if active else ()))
    pred = {k: [] for k in (*table.MODES, "ff26", *(sorted(weights) if active else ()))}
    forces = {k: [] for k in models}
    compare_old = {k: 0.0 for k in ("ff26", "p2")}
    for r in rows:
        name = r["key"]
        subset = dict(r, poses=r["poses"][:10])
        ten = {}
        for mode in table.MODES:
            key = name + "-" + mode
            ten[mode] = audit.verify(
                args.old / key,
                previous["records"][key],
                subset,
                mode,
                table.request(book, subset, mode, 0),
                False,
            )
            if mode != "p2":
                pred[mode].append(ten[mode])
        earlier = previous["reference"][name]
        require(
            max(earlier[k] for k in ("energy", "force", "net")) < 1e-5
            and all(
                digest(args.old / "ff26" / name / "engine" / f) == v
                for f, v in earlier["files"].items()
            ),
            "ByteFF replay failed",
        )
        header = baseline["records"][name]
        _, q, _ = native.load_source(args.current / name / "p2", r, header)
        for mode in models:
            if mode in ("ff26", "p2"):
                folder = args.current / name / mode
                entry = header[mode]
            else:
                folder = args.candidate / (name + "-" + mode)
                entry = overlay["records"][name + "-" + mode]
                params = native.coefficients(
                    r["element"], q, mode, weights[mode][native.ELEMENTS.index(r["element"])]
                )
                require(
                    entry["parameters"] == params
                    and max(entry["maximum"].values()) < 1e-5
                    and entry["frames"] == 39
                    and not entry["graph_calls"]
                    and all(digest(folder / "engine" / f) == v for f, v in entry["inputs"].items()),
                    "Unmatched native parameters",
                )
            e, projection = observe(folder, entry, r)
            if mode == "p2":
                compare_old[mode] = max(compare_old[mode], float(np.max(abs(e[:10] - ten[mode]))))
            if mode == "ff26":
                require(max(entry["error"].values()) < 1e-5, "External reproduction")
                check = max(earlier["energy"], entry["error"]["energy"])
                compare_old[mode] = max(compare_old[mode], check)
            pred[mode].append(e)
            forces[mode].append(projection)
    require(max(compare_old.values()) < 1e-5, "Changed energy zero")
    truth = np.column_stack(
        [qm(args.base, auth["first"], rows, 0, 10), qm(profile, auth["added"], rows, 10, 29)]
    )
    y = {k: np.array(v) for k, v in pred.items()}
    f = {k: np.array(v) for k, v in forces.items()}
    stats = assessment.by_group(rows, truth, y, f)
    verdict = assessment.decision(stats, model["choice"]["best"]) if active else None

    out = root / "evaluation"
    out.mkdir()
    path = out / "confirmation.npz"
    np.savez(path, truth=truth, **y, **{k + "_force": v for k, v in f.items()})
    csv_file = out / "energies.csv"
    with csv_file.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp, lineterminator="\n")
        writer.writerow(
            ["key", "family", "element", "grid", "angle", "distance", "quantum", *list(y)]
        )
        for i, r in enumerate(rows):
            for j, p in enumerate(r["poses"]):
                writer.writerow(
                    [
                        r["key"],
                        r["family"],
                        r["element"],
                        ("old" if j < 10 else "new" if j < 30 else "stencil"),
                        p["angle"],
                        p["distance"],
                        truth[i, j],
                        *[v[i, j] if j < v.shape[1] else "" for v in y.values()],
                    ]
                )
    for k, t in stats["all"].items():
        items = [
            t[g][field]["mae"]
            for g in ("old", "new")
            if g in t
            for field in ("energy", "direction")
        ]
        items.extend(
            t[kind]["difference"]["fine"]["mae"] for kind in ("radial", "angular") if kind in t
        )
        print(k, np.round(items, 6))
    print(verdict)
    print(
        save(
            out / "report.json",
            dict(
                permit=args.permit,
                previous=args.grid,
                baseline=args.baseline,
                overlay=args.overlay,
                release=auth["sealed"],
                choice=model["choice"] if active else None,
                arrays=digest(path),
                csv=digest(csv_file),
                ids=[r["key"] for r in rows],
                checks=compare_old,
                groups=stats,
                verdict=verdict,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "profile", "base", "old", "current"):
        p.add_argument(k, type=Path)
    for k in ("permit", "grid", "baseline"):
        p.add_argument(k)
    p.add_argument("--candidate", type=Path)
    p.add_argument("--overlay")
    evaluate(p.parse_args())
