"""Join LAMMPS snapshots only after verifying every immutable input and observation."""

from __future__ import annotations

import argparse
import csv
import importlib
from pathlib import Path

import numpy as np
import torch

from contact_check import story
from native_rank import contact, selection, summary, validation
from nonbonded.identity import digest, read, save
from rank_cluster import export, panel, scores

PRIOR = "5e2b534931b33e8119ddb4d09f49d9be47d5ed879c8335e0ca7c73dcf835c7b5"
PILOT = "5c2fe244fe7cedc6c3a0da29f8708374ba44228e8835c92382be49f99bf8b832"
ENGINE = "bd383267fc82e7df026037a32ad92abcc9671ec74bc4a4672e87b5e4626fc9e7"


def certificate(path, entry, req):
    src = path / "input"
    report = read(src / "inference.json", entry["source"])
    deck = read(src / "deck.json", report["deck"])
    param = read(src / "parameters.json", deck["parameters"])
    s = entry["comparison"]
    shift = param["interaction"]
    flags = selection.flags(req)
    if (
        any(r["cluster_spec"] != export.SPEC for r in (report, deck, param))
        or report["base"] != param["base"]
        or param["base"] != selection.R1
        or report["spec"] != selection.SPEC
        or report["copies"] != len(req["molecules"])
        or report["graphs"] != len({r["smiles"] for r in req["molecules"]})
        or report["graph_calls_per_step"]
        or deck["network_calls_per_step"]
        or any(r["settings"] != flags for r in (report, param, s))
        or read(src / "request.json", report["request"]) != req
        or any(r.get("profile") != req.get("profile") for r in (deck, param, report))
        or report["short_range"] != (selection.READOUT if flags["short_range"] == "27A" else None)
        or report["interaction"] != shift
        or not shift["rigid_only"]
        or entry["reference_pe"] != shift["reference_pe"]
        or export.reference_zero(param) != shift
        or s["steps"] != req["steps"]
        or s["frames"] != 1 + req["steps"]
        or s["checked"] != 1 + req["steps"] // 8
        or deck["steps"] != req["steps"]
        or set(s["maximum"]) != set(validation.LIMITS)
        or any(not 0 <= v <= validation.LIMITS[k] for k, v in s["maximum"].items())
        or any(digest(src / name) != sha for name, sha in deck["files"].items())
        or digest(path / "observed.npz") != entry["arrays"]
        or digest(path / "engine/log.lammps") != entry["log"]
        or digest(path / "engine/frames.dump") != entry["dump"]
    ):
        raise ValueError(("Changed observation", path))
    for check in s["details"].values():
        if sum(d["distant_pairs"] for d in shift["bodies"].values()) != check["distant"]:
            raise ValueError("Missing internal pairs")
        if flags["polarization"] and not (
            check["minimum_eigenvalue"] > 0 and check["residual"] <= 1e-10
        ):
            raise ValueError("Unstable polarization")
    with np.load(path / "observed.npz", allow_pickle=False) as arrays:
        x, f, t = arrays["x"], arrays["f"], arrays["thermo"]
    if (
        x.shape != (s["frames"], len(param["initial"]), 3)
        or x.shape != f.shape
        or not all(np.isfinite(v).all() for v in (x, f, t))
    ):
        raise ValueError("Damaged trajectory")
    np.testing.assert_allclose(x[0], param["initial"], atol=1.0e-10, rtol=0)
    np.testing.assert_array_equal(t[:, 0], np.arange(s["frames"]))
    zero = shift["reference_pe"]
    np.testing.assert_allclose(
        t[[0, -1], 1] - zero, [entry["energy"], entry["final"]], atol=1.0e-9, rtol=0
    )
    polar = float(t[0, 8]) if flags["polarization"] else 0.0
    np.testing.assert_allclose([t[0, 2] - polar, polar, t[0, 3]], s["origin"], atol=1.0e-10, rtol=0)
    return dict(
        value=entry["energy"],
        offset=zero,
        perm=float(t[0, 2] - polar - zero),
        pol=polar,
        radial=float(t[0, 3]),
        distant=s["details"]["native"]["distant"],
    )


def cases(a):
    book = read(a.path / "index.json", a.sha)
    stage = book["phase"]
    if (
        digest(a.root / "evidence/protocol.md") != export.SPEC
        or book["spec"] != export.SPEC
        or book["study"] != contact.STUDY
        or book["binary"] != ENGINE
        or stage not in {"pilot", "all"}
        or (a.sha if stage == "pilot" else book["pilot"]) != PILOT
        or any(digest(importlib.util.find_spec(k).origin) != v for k, v in book["sources"].items())
        or digest(importlib.util.find_spec("native_rank_cluster").origin) != book["program"]
        or (
            stage == "all"
            and digest(importlib.util.find_spec("native_cluster_panel").origin) != book["scheduler"]
        )
    ):
        raise ValueError("Wrong protocol")
    if stage == "all":
        rows = {}
        for k, h in book["shards"].items():
            shard = read(a.path / f"worker{k}.json", h)
            if set(shard) & set(rows):
                raise ValueError("Duplicate run")
            rows.update(shard)
        if rows != book["records"]:
            raise ValueError("Unexpected results")
    cases = panel.load(a.rank, a.contacts)
    earlier = read(a.contacts / "evidence/all-native.json", PRIOR)["cases"]
    window = read(a.rank / "evidence/window.json", summary.SWITCH)["rows"]
    peaks = {k: 0.0 for k in validation.LIMITS}
    compiled = {}
    statistics = {k: [] for k in ("analytic", "zero", "old")}
    total = 0
    checks = 0
    for name, num, mode, req, target in panel.requests(cases, stage):
        item = book["records"][name]
        if item["number"] != num or item["mode"] != mode or not item["passed"]:
            raise ValueError((name, item.get("error")))
        result = certificate(a.path / name, item, req)
        for k, v in item["comparison"]["maximum"].items():
            peaks[k] = max(peaks[k], v)
        value = result["value"]
        if target is not None:
            statistics["analytic"].append(abs(value - target))
        if num is not None:
            if mode in {"s0", "p0"}:
                statistics["zero"].append(
                    abs(value - earlier[str(num)][mode[0] + "27"]["gas"]["engine"])
                )
            if cases[num][1]["representable"]:
                statistics["old"].append(abs(value - window[name]["gas"]))
            compiled.setdefault(num, {})[mode] = result
        total += item["comparison"]["frames"]
        checks += item["comparison"]["checked"]
        if checks % 512 == 0:
            print(checks, flush=True)
    n = len(compiled)
    coverage = {k: dict(n=len(v), maximum=max(v)) for k, v in statistics.items()}
    if (
        n != (514 if stage == "all" else 9)
        or len(book["records"]) != n * 12 + (18 if stage == "pilot" else 0)
        or any(len(result) != 12 for result in compiled.values())
        or any(v["maximum"] > 1e-5 for v in coverage.values())
        or len(statistics["old"]) != sum(12 for k in compiled if cases[k][1]["representable"])
        or len(statistics["zero"]) != 2 * n
        or len(statistics["analytic"]) != 10 * n
    ):
        raise ValueError(coverage)
    return (
        cases,
        compiled,
        dict(
            coverage=coverage,
            maximum=peaks,
            frames=total,
            checked=checks,
            runs=len(book["records"]),
        ),
    )


def serialize(a, values, reference, report):
    ordered, _ = story.rows(a.base, a.contacts)
    results = []
    for r in ordered:
        num = r["number"]
        if num not in values:
            continue
        case, old = reference[num]
        if (
            r["total"] != old["total"]
            or r["coulomb"] != old["coulomb"]
            or case["label"] != r["label"]
        ):
            raise ValueError("Unmatched rows")
        fields = (
            "number",
            "label",
            "donor",
            "acceptor",
            "seen",
            "nearest",
            "farthest",
            "total",
            "coulomb",
            "ff",
            "pol",
        )
        row = {k: r[k] for k in fields}
        if any(isinstance(v, str) and v.startswith(("=", "+", "-", "@")) for v in row.values()):
            raise ValueError("Unsafe label")
        row.update(diameter=old["diameter"], legacy=old["representable"])
        native = values[num]
        row.update({mode: result["value"] for mode, result in native.items()})
        row["distant_pairs"] = native["p2"]["distant"]
        for mode in ("p0", "p1", "p2"):
            for col in ("offset", "perm", "pol", "radial"):
                row[mode + "_" + col] = native[mode][col]
        results.append(row)
    if len(results) != len(values):
        raise ValueError("Different number of rows")
    output = a.root / "records" / (a.path.name + ".csv")
    with output.open("x", encoding="utf8", newline="") as stream:
        w = csv.DictWriter(stream, fieldnames=results[0])
        w.writeheader()
        w.writerows(results)
    report.update(data=digest(output), example=next(r for r in results if r["number"] == 1325))
    if len(results) == 514:
        report["groups"] = scores.groups(results)
        for key, subset in report["groups"].items():
            print(
                key,
                subset["n"],
                {m: round(t["mae"], 4) for m, t in subset["interaction"]["scores"].items()},
            )
    print(report["coverage"], report["maximum"])
    print(save(a.root / "evidence" / (a.path.name + ".json"), report))


def main(a):
    torch.set_num_threads(1)
    reference, values, report = cases(a)
    report.update(
        program=digest(Path(__file__)),
        scores=digest(Path(scores.__file__)),
        index=a.sha,
        spec=export.SPEC,
        prior=PRIOR,
        window=summary.SWITCH,
    )
    serialize(a, values, reference, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "rank", "contacts", "base", "path"):
        parser.add_argument(k, type=Path)
    parser.add_argument("sha")
    main(parser.parse_args())
