"""Verify byte-exact overlap after a fresh native run. Never stitch partial trajectories."""

from __future__ import annotations

import argparse
import hashlib
import math
from pathlib import Path

from nonbonded.identity import digest, read, save

TEXT = ("system.data", "system.in", "system.key", "system.prm", "system.table")
SAMPLES = {"oxygen.dump": (256, 729), "frames.dump": (4096, 2187)}


def thermo(raw):
    result = []
    for line in raw.splitlines():
        fields = line.split()
        if len(fields) == 17 and fields[0].isdigit():
            if int(fields[0]) != len(result) * 64 or not all(
                math.isfinite(float(v)) for v in fields
            ):
                raise ValueError("Invalid 64-step native trace")
            result.append(line)
    if not result or b"ERROR:" in raw or b"WARNING:" in raw:
        raise ValueError("Invalid log")
    return result


def same_rows(previous, current, complete, *, failed_exit=False):
    a, b = thermo(previous), thermo(current)
    count = min(len(a), len(b))
    # A failed MPI teardown can leave all 1,025 lines on disk. It never
    # counts as a successful run. A clean replay must match all of them.
    complete_overlap = len(a) == len(b) == 1025 if failed_exit else len(a) < len(b) == 1025
    if (complete and not complete_overlap) or a[:count] != b[:count]:
        raise ValueError("Different thermo overlap or incomplete repeat")
    return {
        "previous": len(a),
        "checked": count,
        "through": (count - 1) * 64,
        "sha256": hashlib.sha256(b"\n".join(a[:count])).hexdigest(),
    }


def same_dump(old, new, stride, atoms, complete):
    expected = old.read_bytes()
    n = len(expected)
    with new.open("rb") as f:
        data = f.read(n)
    if (complete and len(data) != n) or not data or data != expected[: len(data)]:
        raise ValueError("Different coordinate or atom record")
    lines = expected.splitlines()
    size = atoms + 9
    if not lines or len(lines) % size:
        raise ValueError("Archived dump ends inside a frame")
    for i in range(0, len(lines), size):
        if (
            lines[i] != b"ITEM: TIMESTEP"
            or int(lines[i + 1]) != i // size * stride
            or lines[i + 2] != b"ITEM: NUMBER OF ATOMS"
            or int(lines[i + 3]) != atoms
        ):
            raise ValueError("Archived snapshot order")
    return {
        "bytes": n,
        "checked": len(data),
        "frames": len(lines) // size,
        "through": (len(lines) // size - 1) * stride,
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def audit(root, dest, name, stamp, *, complete=None):
    archive = root / "interrupted" / name
    src = archive / "original"
    label = name.rsplit(".", 1)[0]
    work = dest / "production" / label
    index = archive / "SHA256SUMS"
    if len(stamp) != 64 or digest(index) != stamp:
        raise ValueError("Unexpected interrupted work")
    frozen = {v: k for k, v in (t.split("  ", 1) for t in index.read_text().splitlines())}
    files = [
        *(src.glob("*")),
        *(archive / x for x in ("return_code", "archived_utc", "driver.log")),
    ]
    rc = int((archive / "return_code").read_text())
    if not rc or frozen != {str(f.relative_to(archive)): digest(f) for f in files}:
        raise ValueError("Missing interrupted evidence")
    failed_exit = (src / "status.json").exists()
    if failed_exit:
        failed = read(src / "status.json")
        if (
            failed["pass_native"]
            or failed["exit"] != rc
            or failed["trial"]["name"] != label
            or not (src / "stderr").read_bytes().strip()
            or not (src / "log.lammps").read_text().splitlines()[-1].startswith("Total wall time:")
            or any(digest(src / k) != v for k, v in (failed["inputs"] | failed["outputs"]).items())
        ):
            raise ValueError("Inconsistent exit failure evidence")
    for f in TEXT:
        if digest(src / f) != digest(work / f):
            raise ValueError("Different input on restart")
    if complete:
        receipt = read(root / "records" / (label + ".json"), complete)
        state = read(work / "status.json", receipt["record"]["status"])
        if (
            not state["pass_native"]
            or state["exit"]
            or state["trial"] != receipt["trial"]
            or state["trial"]["name"] != label
            or not receipt["record"]["stable"]
            or any(digest(work / k) != v for k, v in (state["inputs"] | state["outputs"]).items())
        ):
            raise ValueError("Unverified repeated run")
        if failed_exit and any(
            state[k] != failed[k]
            for k in (
                "trial",
                "native",
                "program",
                "inputs",
                "variants",
                "approval",
                "plan",
                "source",
            )
        ):
            raise ValueError("Different run after exit failure")
    joined = same_rows(
        (src / "log.lammps").read_bytes(),
        (work / "log.lammps").read_bytes(),
        bool(complete),
        failed_exit=failed_exit,
    )
    result = dict(
        archive=stamp,
        previous_exit=rc,
        thermo=joined,
        repeat=complete,
        program=digest(Path(__file__)),
    )
    for f, (stride, count) in SAMPLES.items():
        matched = same_dump(src / f, work / f, stride, count, bool(complete))
        if abs(matched["through"] - 64 * (joined["previous"] - 1)) > stride:
            raise ValueError("Missing archived output")
        if failed_exit and (
            matched["through"] != 65536
            or (complete and (work / f).stat().st_size != matched["bytes"])
        ):
            raise ValueError("Missing final output or extra frames")
        result[f] = matched
    if complete:
        proof = root / "records" / ("overlap-" + name + ".json")
        if proof.exists():
            raise FileExistsError(proof)
        print(save(proof, result))
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("name")
    p.add_argument("stamp")
    p.add_argument("--complete")
    audit(**vars(p.parse_args()))
