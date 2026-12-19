"""Compare each interrupted trajectory with its replay, including all saved prefix bytes."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from nonbonded.identity import digest, save

PLAN = "b935aaacba02856569a6a031986ab7c70bb320d7cb62694e706755a2d47e52f5"
STATIC = "d8347fd235e94676dca648b2f636a705a2e23c34df1278c2546742f09dc471a7"
POLAR = "6db01c9cb54611b3c2a48cd0971000d858ba5aa3416a24d26c82b6fceb96ba54"
HISTORY = {
    "lj-137": 93120,
    "lj-1137": 92800,
    "lj-2137": 94592,
    "spline-137": 118272,
    "spline-1137": 114624,
    "spline-2137": 121536,
    "1137-36": 192,
    "2137-36": 128,
}


def prefix(old: Path, new: Path, partial: bool = False):
    n = old.stat().st_size
    limit = min(n, new.stat().st_size) if partial else n
    if not n or not limit:
        raise ValueError("No trajectory data")
    with old.open("rb") as a, new.open("rb") as b:
        for start in range(0, limit, 2**20):
            size = min(limit - start, 2**20)
            left = a.read(size)
            if len(left) != size or left != b.read(size):
                raise ValueError((new, "Different dump prefix", start))
    return limit


def rows(p):
    data = p.read_bytes()
    if not data.endswith(b"\n"):
        data = data[: data.rfind(b"\n") + 1]
    found = [
        line
        for line in data.splitlines()
        if re.match(rb"^\s*\d+\s+", line)
        and len(line.split()) == 17
        and all(re.fullmatch(rb"[-.0-9eE+]+", v) for v in line.split())
    ]
    if not found or any(int(row.split()[0]) != i * 64 for i, row in enumerate(found)):
        raise ValueError((p, "Missing or extra thermo rows"))
    return found


def check(old, new, last, partial=False):
    files = sorted(old.glob("system.*"))
    if not files or not all(f.read_bytes() == (new / f.name).read_bytes() for f in files):
        raise ValueError((old, "Input changed"))
    a, b = (rows(k / "log.lammps") for k in (old, new))
    limit = min(len(a), len(b)) if partial else len(a)
    if len(a) * 64 != last + 64 or a[:limit] != b[:limit]:
        raise ValueError((old, "Thermo replay mismatch"))
    sizes = {k: prefix(old / k, new / k, partial) for k in ("oxygen.dump", "frames.dump")}
    return dict(rows=limit, step=64 * (limit - 1), bytes=sizes, files=len(files))


def review(root, source, partial=False):
    seen = {}
    for d, stamp, before, after in (
        (root, POLAR, ".", "trial/matched"),
        (source, STATIC, "simulation", "simulation"),
    ):
        old = d / "interrupted-2149"
        listing = d / "evidence/interrupted-2149.sha"
        if digest(listing) != stamp or digest(d / "evidence/recovery.md") != PLAN:
            raise ValueError("Unauthenticated recovery plan")
        for line in listing.read_text().splitlines():
            h, key = line.split("  ", 1)
            if digest(old / key) != h:
                raise ValueError("Changed original artifacts")
        for folder in sorted((old / before).iterdir()):
            if not folder.is_dir():
                continue
            k = folder.name
            if k in seen or k not in HISTORY:
                raise ValueError(("Unexpected archived case", k))
            seen[k] = check(folder, d / after / k, HISTORY[k], partial)
            print(k, seen[k])
    if set(seen) != set(HISTORY):
        raise ValueError("Incomplete replay")
    if partial:
        return
    p = prefix(root / "records/through-65536.dump", source / "simulation/spline-137/frames.dump")
    return save(
        root / "evidence/identical.json",
        dict(
            archive=[STATIC, POLAR],
            plan=PLAN,
            cases=seen,
            prefix_bytes=p,
            program=digest(Path(__file__)),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("--partial", action="store_true")
    print(review(**vars(p.parse_args())))
