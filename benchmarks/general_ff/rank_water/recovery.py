"""Check the evidence for repeated, interrupted and rebound water runs before pooling."""

from __future__ import annotations

import argparse
import hashlib
import math
import statistics
from pathlib import Path

from fixed_fit.contract import require
from liquid_check import system as water
from nonbonded.identity import digest, read, save
from rank_water import overlap, results, series
from water_terms import cases

ARCHIVES = {
    "P36-6-np4-137.1": ("32516470c11a5dc7b61fbe3e47e8afaed355a9f09d703d2d8f11f7061b1ac505", 143),
    "P36-6-np4-1137.1": ("a3ab74e4623a8a57e87481c795ce8861e81e0c22cf9d6fe9f0c5477d224c5cb1", 6),
}
PLACEMENT = "010554bf385b0fc0bc85919aeb15cdd8c93eb88d5dafd7ab77adf824c417b48d"
CHANGE = "3a431137c72a31977a63a90c4f92b84b53c7bfbdce858f788f83e84b58cf4e5c"
FAILED_CHECK = "7ecf9813e628efe43acd19ebbb2ceddb54d22e86c00cc0b6dc048f1b14337a40"
LABEL = "P36-6-np4-2137"
FAILED = "P36-6-np4-1137"


def output(folder, stamp, permit, stage, steps):
    s = read(folder / "status.json", stamp)
    require(
        s["pass_native"] is True
        and s["exit"] == 0
        and s["trial"]["name"] == folder.name
        and s["trial"]["stage"] == stage
        and s["trial"]["steps"] == steps
        and s["source"] == series.BASE
        and s["program"] == permit["driver"]
        and s["native"] == permit["native"]
        and s["variants"] == permit["variants"]
        and set(s["inputs"]) == set(overlap.TEXT)
        and set(overlap.SAMPLES) | {"log.lammps"} <= set(s["outputs"])
        and all(digest(folder / k) == v for k, v in (s["inputs"] | s["outputs"]).items()),
        "Unverified native output " + folder.name,
    )
    return s


def restart(root, dest, name, current):
    label = name.rsplit(".", 1)[0]
    prior, rc = ARCHIVES[name]
    base = root / "interrupted" / name
    original = base / "original"
    index = base / "SHA256SUMS"
    proof = root / "records" / ("overlap-" + name + ".json")
    receipt = read(proof)
    require(
        digest(index) == prior
        and receipt["archive"] == prior
        and receipt["repeat"] == current
        and receipt["program"] == digest(overlap.__file__)
        and receipt["previous_exit"] == rc == int((base / "return_code").read_text()),
        "Interruption not linked to this trajectory",
    )
    frozen = {v: k for k, v in (r.split("  ", 1) for r in index.read_text().splitlines())}
    require(
        frozen
        == {
            str(p.relative_to(base)): digest(p)
            for p in base.rglob("*")
            if p.is_file() and p != index
        },
        "Archive mismatch",
    )
    work = dest / "production" / label
    require(
        all(digest(original / k) == digest(work / k) for k in overlap.TEXT), "Restart input changed"
    )
    joined = overlap.same_rows(
        (original / "log.lammps").read_bytes(),
        (work / "log.lammps").read_bytes(),
        True,
        failed_exit=rc == 6,
    )
    require(
        receipt["thermo"] == joined and joined["checked"] == joined["previous"],
        "Missing thermo overlap",
    )
    for k, (stride, n) in overlap.SAMPLES.items():
        match = overlap.same_dump(original / k, work / k, stride, n, True)
        require(
            match == receipt[k]
            and match["checked"] == match["bytes"]
            and (rc != 6 or match["bytes"] == (work / k).stat().st_size),
            "Missing snapshot overlap",
        )
    return digest(proof)


def frame(folder, step):
    size = 9 + 3 * water.N
    i = step // 4096 * size
    raw = (folder / "frames.dump").read_bytes().splitlines(keepends=True)[i : i + size]
    require(
        len(raw) == size
        and raw[0].strip() == b"ITEM: TIMESTEP"
        and int(raw[1]) == step
        and int(raw[3]) == 3 * water.N,
        "Snapshot missing",
    )
    return hashlib.sha256(b"".join(raw)).hexdigest()


def snapshot(path, token, source, trial, folder, step, prefix, dest, permit):
    h = read(path, token)
    errors = [h["error"][k] for k in ("energy_per_water", "pressure_atm", "force_component")]
    required = False if trial == FAILED else None
    require(
        h["source"] == source
        and h["trial"] == trial
        and h["accepted_for_production"] is required
        and h["step"] == step
        and h["frame"] == frame(folder, step)
        and h["prefix"] == prefix
        and set(h["inputs"]) == set(overlap.TEXT)
        and all(digest(folder / k) == v for k, v in h["inputs"].items())
        and h["tolerance"] == cases.TOLERANCE.tolist()
        and all(0 <= v <= tol for v, tol in zip(errors, h["tolerance"], strict=True)),
        "Snapshot comparison changed",
    )
    (p,) = (dest / "pressure").iterdir()
    output(p, h["native"]["status"], permit, "pressure", 0)
    return h


def placement(root, dest, runs, permit):
    place = read(root / "records/placement.json", PLACEMENT)
    bind = read(root / "records/rebind.json", CHANGE)
    require(
        place["binary"] == permit["native"]
        and place["permitted"]
        and place["terms"] == digest(overlap.__file__)
        and place["spec"] == digest(Path(__file__).with_name("RECOVERY.md"))
        and bind["test"] == PLACEMENT
        and place["output"] == bind["trial"] == LABEL
        and place["inputs"] == bind["inputs"]
        and bind["before"] == [29, 30, 33, 34]
        and bind["after"] == [29, 30, 26, 27],
        "Wrong placement record",
    )
    prod = dest / "production" / LABEL
    require(
        all(digest(prod / k) == v for k, v in place["inputs"].items()),
        "Input changed after placement",
    )
    times = {k: [] for k in ("one", "two", "across")}
    log = (prod / "log.lammps").read_bytes()
    for j, v in enumerate(place["trials"]):
        name = v["kind"]
        folder = runs / f"{j:02d}-{name}"
        state = output(folder, v["status"], permit, "placement", 256)
        require(
            v["cores"] == state["cores"]
            and len(set(v["l3"])) == (2 if name == "across" else 1)
            and v["prefix"] == overlap.same_rows((folder / "log.lammps").read_bytes(), log, False)
            and v["prefix"]["through"] == 256,
            "Timing run mismatch",
        )
        for k, (stride, n) in overlap.SAMPLES.items():
            match = overlap.same_dump(folder / k, prod / k, stride, n, True)
            require(match["through"] == 256 // stride * stride, "Missing placement frames")
        times[name].append(v["seconds"])
    medians = {k: statistics.median(v) for k, v in times.items()}
    require(
        all(len(v) == 2 for v in times.values())
        and medians == place["times"]
        and max(medians["one"], medians["two"]) <= 0.8 * medians["across"],
        "Timing condition not met",
    )
    prefix = bind["prefix"]
    lines = overlap.thermo(log)
    count = prefix["checked"]
    require(
        0 < count <= len(lines)
        and prefix["through"] == 64 * (count - 1)
        and hashlib.sha256(b"\n".join(lines[:count])).hexdigest() == prefix["sha256"],
        "Thermo prefix changed",
    )
    return prefix


def boundaries(root, dest, runs, failed, edge, token):
    permit = results.approval(root, "P")
    prefix = placement(root, dest, runs, permit)
    previous = FAILED + ".1"
    a = snapshot(
        root / "records/failure-check.json",
        FAILED_CHECK,
        ARCHIVES[previous][0],
        FAILED,
        root / "interrupted" / previous / "original",
        65536,
        None,
        failed,
        permit,
    )
    b = snapshot(
        root / "records/rebind-check.json",
        token,
        CHANGE,
        LABEL,
        dest / "production" / LABEL,
        (prefix["through"] // 4096 + 1) * 4096,
        prefix,
        edge,
        permit,
    )
    require(a["program"] == b["program"], "Different boundary drivers")
    return dict(placement=PLACEMENT, rebind=CHANGE, failed=FAILED_CHECK, snapshot=token)


def verify(a):
    require(len(a.token) == 64, "Missing boundary check digest")
    controls = boundaries(a.root, a.dest, a.runs, a.failed, a.edge, a.token)
    if not a.stamps:
        print("Native placement, prefix and both saved configurations verified")
        return
    require(
        len(a.stamps) == len(set(a.stamps)) == 6 and all(len(k) == 64 for k in a.stamps),
        "Need six independent records",
    )
    require(
        {p.name for p in (a.root / "interrupted").iterdir()} == set(ARCHIVES),
        "Unreviewed interrupted runs",
    )
    repeated = {}
    for j, stamp in enumerate(a.stamps):
        mode, seed = "SP"[j // 3], water.SEEDS[j % 3]
        permit = results.approval(a.root, mode)
        (case,) = series.plan(mode, "production", permit["grid"], permit["ranks"], seed)
        name = case["name"]
        entry = read(a.root / "records" / (name + ".json"), stamp)
        state = output(
            a.dest / "production" / name, entry["record"]["status"], permit, "production", 65536
        )
        require(
            entry["program"] == digest(results.__file__)
            and entry["trial"] == case == state["trial"]
            and entry["permit"] == state["approval"] == results.PERMITS[mode]
            and entry["record"]["stable"]
            and math.isfinite(entry["record"]["loop"])
            and (name != LABEL or state["cores"] == [29, 30, 33, 34]),
            "Production mismatch",
        )
        for old in ARCHIVES:
            if old.rsplit(".", 1)[0] == name:
                repeated[old] = restart(a.root, a.dest, old, stamp)
    target = a.root / "records/recovery.json"
    require(
        set(repeated) == set(ARCHIVES) and not target.exists(), "Incomplete or repeated recovery"
    )
    print(
        save(
            target,
            dict(trials=a.stamps, checks=controls, repeated=repeated, source=digest(__file__)),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "dest", "runs", "failed", "edge"):
        p.add_argument(k, type=Path)
    p.add_argument("token")
    p.add_argument("stamps", nargs="*")
    verify(p.parse_args())
