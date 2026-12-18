"""Verify the 31B zero-step LAMMPS files and join the published electrostatic panel."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import itertools
from pathlib import Path

import numpy as np

from contact_check import story
from native_rank import fixtures, validation
from nonbonded.identity import digest, read, save
from rank_cluster import scores
from static_cloud import lookup, panel, reproduce

PARITY = "a560e66a2d9389bbccb6babd75a245432b5675155bf40fc6ee171263c24b3c30"
SERIAL = "bd383267fc82e7df026037a32ad92abcc9671ec74bc4a4672e87b5e4626fc9e7"


def verify(path, record, req):
    src = path / "input"
    info = read(src / "inference.json", record["source"])
    deck = read(src / "deck.json", info["deck"])
    params = read(src / "parameters.json", deck["parameters"])
    sites = read(src / "sites.json", info["table"])
    requested = read(src / "input.json", info["source"])
    normalized = read(src / "request.json", info["request"])
    tables = params["molecules"]
    molecules = req["molecules"]
    smi = [g["smiles"] for g in molecules]
    expected = [sites["molecules"][j - 1] for j in sites["index"]]
    check = record["comparison"]
    if (
        requested != req
        or normalized != dict(req, **lookup.SETTINGS, profile="gas14")
        or info["signed"] != lookup.SIGNED
        or info["cloud_spec"] != lookup.SPEC
        or params["cloud_release"] != lookup.SIGNED
        or sites["base"] != lookup.selection.R1
        or sites["release"] != lookup.SIGNED
        or info["graph_calls_per_step"]
        or deck["network_calls_per_step"]
        or check["checked"] != 1
        or check["steps"]
        or deck["steps"]
        or deck["amoeba"]
        or info["copies"] != len(smi)
        or info["graphs"] != len(set(smi))
        or any(r["settings"] != lookup.SETTINGS for r in (info, params, check))
        or set(check["maximum"]) != set(validation.LIMITS)
        or any(not 0 <= v <= validation.LIMITS[k] for k, v in check["maximum"].items())
        or any(k.get("profile") != "gas14" for k in (params, info, deck))
        or expected != list(tables.values())
        or smi != [r["smiles"] for r in expected]
        or digest(src / "sites.tsv") != sites["sites"]
        or any(digest(src / k) != v for k, v in deck["files"].items())
        or digest(path / "engine/log.lammps") != record["log"]
        or digest(path / "engine/frames.dump") != record["dump"]
        or digest(path / "observed.npz") != record["arrays"]
    ):
        raise ValueError(("Unexpected deck or comparison", path))
    with np.load(path / "observed.npz", allow_pickle=False) as arrays:
        t, x, f = arrays["thermo"], arrays["x"], arrays["f"]
    xyz = np.concatenate([r["xyz"] for r in molecules])
    if (
        x.shape != (1, len(xyz), 3)
        or f.shape != x.shape
        or not np.isfinite(f).all()
        or t.shape != (1, 7)
    ):
        raise ValueError("Unexpected trajectory shape")
    np.testing.assert_allclose(x[0], xyz, atol=1e-10, rtol=0)
    np.testing.assert_array_equal(
        t[0, :4], [0.0, record["energy"], record["point"], record["penetration"]]
    )
    parts = list(zip(expected, [np.asarray([r["xyz"]]) for r in molecules], strict=True))
    target = sum(
        float(reproduce.predict(a, b, np.concatenate((p, q), axis=1))[0])
        for (a, p), (b, q) in itertools.combinations(parts, 2)
    )
    if record["reference"] != target or not abs(target - record["energy"]) <= 1e-5:
        raise ValueError("Wrong independent energy")
    return abs(target - record["energy"]), sites


def invariance(records):
    base = records["neutral"]
    differences = {}
    for variant in ("swapped", "turned"):
        moved = records[variant]
        delta = [abs(moved[k] - base[k]) for k in ("energy", "point", "penetration")]
        for item in ("net", "torque"):
            ref = np.array(base["comparison"][item])
            target = ref[::-1] if variant == "swapped" else ref @ fixtures.TURN
            delta.append(float(np.max(abs(target - moved["comparison"][item]))))
        if max(delta) > 1e-7:
            raise ValueError("Broken rigid invariance")
        differences[variant] = max(delta)
    return differences


def stats(rows):
    masks = {
        "all": rows,
        "common": [r for r in rows if r["ELEC"] is not None],
        "missing": [r for r in rows if r["ELEC"] is None],
        "unseen": [r for r in rows if not r["seen"]],
    }
    if [len(g) for g in masks.values()] != [514, 296, 218, 57]:
        raise ValueError("Different comparator coverage")
    for label in ("Cl", "Br", "I", "S", "P"):
        masks[label] = [r for r in rows if r["label"] == label]
    methods = ("mono", "cp", "ff_q", "ELEC", "cloud")
    output = {}
    for k, data in masks.items():
        v = scores.compare(data, methods, "coulomb", [("cloud", base) for base in methods[:-1]])
        output[k] = dict(n=len(data), **v)
        print(k, len(data), {m: round(t["mae"], 4) for m, t in v["scores"].items()})
    return output


def run(a):
    trial = read(a.path / "index.json", a.sha)
    phase = trial["phase"]
    if (
        trial["spec"] != lookup.SPEC
        or trial["engine"] != SERIAL
        or trial["reproduction"] != PARITY
        or any(digest(importlib.util.find_spec(k).origin) != v for k, v in trial["sources"].items())
        or digest(importlib.util.find_spec("native_static_cloud").origin) != trial["program"]
        or digest(a.root / "evidence/reproduce.json") != PARITY
        or digest(a.root / "evidence/spec.md") != lookup.SPEC
    ):
        raise ValueError("Changed prerequisites")
    old = {}
    if phase == "full":
        if a.pilot is None:
            raise ValueError("Missing control panel")
        old = read(a.pilot / "index.json", trial["pilot"])["records"]
    observed = trial["records"]
    peaks = {k: 0.0 for k in validation.LIMITS}
    reference = {}
    energies = {}
    overlap = 0
    difference = 0.0
    used = {}
    for name, n, req in panel.requests(a.contacts, phase):
        record = observed[name]
        if record["number"] != n or not record["passed"]:
            raise ValueError(("Failed case", name))
        gap, table = verify(a.path / name, record, req)
        for t in table["molecules"]:
            if used.setdefault(t["smiles"], t) != t:
                raise ValueError("Table depends on partner or coordinates")
        reference[name] = gap
        for k, v in record["comparison"]["maximum"].items():
            peaks[k] = max(peaks[k], v)
        if name in old:
            overlap += 1
            previous = old[name]
            if previous["source"] != record["source"] or previous["dump"] != record["dump"]:
                raise ValueError("Different native replay")
            difference = max(difference, abs(record["energy"] - previous["energy"]))
        if n is not None:
            energies[n] = record
    if (
        len(reference) != len(observed)
        or len(observed) != {"full": 514, "pilot": 18}[phase]
        or difference > 1e-9
        or (phase == "full" and overlap != 9)
    ):
        raise ValueError("Incorrect native coverage")
    report = dict(
        spec=lookup.SPEC,
        index=a.sha,
        runs=len(observed),
        phase=phase,
        largest=peaks,
        analytic=max(reference.values()),
        repeat=overlap,
        difference=difference,
        unique_graphs=len(used),
        program=digest(Path(__file__)),
        statistics=digest(Path(scores.__file__)),
    )
    if phase == "pilot":
        report["invariance"] = invariance(observed)
    else:
        original, _ = story.rows(a.base, a.contacts)
        rows = []
        for r in original:
            item = energies[r["number"]]
            row = {
                k: r[k]
                for k in (
                    "number",
                    "label",
                    "donor",
                    "acceptor",
                    "seen",
                    "nearest",
                    "farthest",
                    "coulomb",
                    "mono",
                    "cp",
                    "ff_q",
                    "ELEC",
                )
            }
            if any(isinstance(v, str) and v.startswith(("=", "+", "-", "@")) for v in row.values()):
                raise ValueError("Unsafe CSV cell")
            row.update(cloud=item["energy"], point=item["point"], penetration=item["penetration"])
            rows.append(row)
        report["groups"] = stats(rows)
        report["example"] = next(r for r in rows if r["number"] == 1325)
        out = a.root / "records" / (a.path.name + ".csv")
        with out.open("x", encoding="utf8", newline="") as stream:
            w = csv.DictWriter(stream, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
        report["data"] = digest(out)
    print(report["analytic"], peaks)
    print(save(a.root / "evidence" / (a.path.name + ".json"), report))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "contacts", "base", "path"):
        p.add_argument(k, type=Path)
    p.add_argument("sha")
    p.add_argument("--pilot", type=Path)
    run(p.parse_args())
