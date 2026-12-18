"""Cross-check the archived scans and combine only complete, verified records."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from native_rank import selection
from native_rank.validation import LIMITS
from native_scans import table
from nonbonded.identity import digest, read, save
from rank_cluster import export

SERIAL = "bd383267fc82e7df026037a32ad92abcc9671ec74bc4a4672e87b5e4626fc9e7"


def verify(folder, entry, row, mode, req, standalone):
    if (
        not entry["passed"]
        or entry["pair"] != row["key"]
        or entry["role"] != row["role"]
        or entry["mode"] != mode
        or entry["identity"] != row["identity"]
    ):
        raise ValueError("Wrong entry")
    plan = read(folder / "scan/scan.json", entry["scan"])
    info = read(folder / "first/inference.json", plan["source"])
    opts = selection.flags(req)
    if (
        plan["spec"] != table.SPEC
        or plan["frames"] != 10
        or plan["network_calls_per_frame"]
        or info["cluster_spec"] != export.SPEC
        or info["graph_calls_per_step"]
        or info["base"] != selection.R1
        or info["settings"] != opts
        or read(folder / "first/request.json", info["request"]) != req
        or info["interaction"] != entry["zero"]
        or plan["interaction"] != entry["zero"]
    ):
        raise ValueError("Wrong provenance")
    for file, sha in plan["files"].items():
        if any(digest(folder / sub / file) != sha for sub in ("scan", "engine")):
            raise ValueError("Changed input")
    for file, field in [
        ("observed.npz", "arrays"),
        ("engine/log.lammps", "log"),
        ("engine/frames.dump", "frames"),
    ]:
        if digest(folder / file) != entry[field]:
            raise ValueError("Changed output")
    with np.load(folder / "observed.npz", allow_pickle=False) as z:
        x, f, t, en = (z[k] for k in ("x", "f", "thermo", "energy"))
    if not all(np.isfinite(a).all() for a in (x, f, t, en)) or f.shape != x.shape:
        raise ValueError("Nonfinite or missing forces")
    np.testing.assert_array_equal(t[:, 0], np.arange(10))
    np.testing.assert_array_equal(en, entry["values"])
    np.testing.assert_allclose(en, t[:, 1] - entry["zero"]["reference_pe"], rtol=0, atol=1e-10)
    np.testing.assert_allclose(x, [p["x"] for p in row["poses"]], rtol=0, atol=1e-10)
    checks = read(folder / "validation.json", entry["checks"])
    if len(checks) != 10 or any(
        c["checked"] != 1 or c["settings"] != opts or c["frames"] != 1 for c in checks
    ):
        raise ValueError("Unchecked frame")
    for c in checks:
        for v in c["details"].values():
            if opts["polarization"] and not (
                v["minimum_eigenvalue"] > 0 and 0 <= v["residual"] <= 1.0e-10
            ):
                raise ValueError("Response matrix")
    for k, v in LIMITS.items():
        if not (0 <= max(c["maximum"][k] for c in checks) == entry["maximum"][k] <= v):
            raise ValueError(k)
    if set(entry["endpoints"]) != ({"first", "last"} if standalone else set()):
        raise ValueError("Missing endpoint replay")
    for label, case in entry["endpoints"].items():
        if (
            digest(folder / label / "inference.json") != case["source"]
            or digest(folder / ("solo-" + label) / "log.lammps") != case["log"]
            or digest(folder / ("solo-" + label) / "frames.dump") != case["frames"]
            or max(case["delta"].values()) > 1e-5
        ):
            raise ValueError("Different standalone checks")
    return en


def audit(root, base, path, sha):
    book = read(base / "records/design.json", table.DESIGN)
    idx = read(path / "index.json", sha)
    if (
        idx["spec"] != table.SPEC
        or idx["design"] != table.DESIGN
        or idx["engine"] != SERIAL
        or idx["failures"]
        or idx["phase"] not in ("pilot", "development")
        or digest(root / "evidence/spec.md") != table.SPEC
    ):
        raise ValueError("Failed or incompatible panel")
    pilot = idx["phase"] == "pilot"
    if not pilot:
        prior = read(root / "evidence/pilot.json", idx["pilot"])
        if prior["source"] != idx["source"] or not prior["passed"]:
            raise ValueError("Changed runner")
    selected = [
        r for r in book["records"] if r["role"] in ("fit", "dev") and (r["pilot"] or not pilot)
    ]
    observed = {}
    endpoint = []
    peak = dict.fromkeys(LIMITS, 0.0)
    for r in selected:
        methods = {}
        for mode in table.MODES:
            req = table.request(book, r, mode, 0)
            key = r["key"] + "-" + mode
            entry = idx["records"][key]
            en = verify(path / key, entry, r, mode, req, pilot)
            for k, v in entry["maximum"].items():
                peak[k] = max(peak[k], v)
            endpoint.extend(v["delta"] for v in entry["endpoints"].values())
            if not pilot and r["pilot"]:
                np.testing.assert_allclose(en, prior["values"][r["key"]][mode], atol=1e-9, rtol=0)
            methods[mode] = en.tolist()
        observed[r["key"]] = methods
    if len(observed) != (4 if pilot else 48) or len(idx["records"]) != len(observed) * len(
        table.MODES
    ):
        raise ValueError("Incomplete panel")
    replay = {k: max(q[k] for q in endpoint) for k in endpoint[0]} if endpoint else {}
    print(peak, replay)
    print(
        save(
            root / "evidence" / (idx["phase"] + ".json"),
            dict(
                spec=table.SPEC,
                design=table.DESIGN,
                index=sha,
                source=idx["source"],
                audit=digest(Path(__file__)),
                passed=True,
                frames=10 * len(idx["records"]),
                replayed=len(endpoint),
                maximum=peak,
                endpoints=replay,
                values=observed,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "base", "path"):
        p.add_argument(key, type=Path)
    p.add_argument("sha")
    audit(**vars(p.parse_args()))
