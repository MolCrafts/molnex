"""Stream MolLR25's di-molecule archive. Keep the original row order and force residuals."""

from __future__ import annotations

import argparse
import hashlib
import tarfile
from collections import Counter
from pathlib import Path

import molpy as mp
import numpy as np

from long_range.records import ACCEPTANCE, PATTERN, SOURCE, frames
from nonbonded.identity import digest, save


def unpack(source, scratch):
    if digest(source) != SOURCE:
        raise ValueError("Archive changed")
    folder = scratch / "individual"
    folder.mkdir(exist_ok=True)
    index = []
    other = Counter()
    with tarfile.open(source, "r|gz", bufsize=2**19) as f:
        for member in f:
            m = PATTERN.fullmatch(member.name)
            if m is None:
                if member.name.endswith(".lmdb"):
                    raise ValueError(member.name)
                other["locks" if member.name.endswith("-lock") else "other"] += 1
                continue
            if not member.isfile() or not 0 < member.size < 2**26:
                raise ValueError("Invalid LMDB")
            block = f.extractfile(member).read()
            dst = folder / f"{len(index)}.lmdb"
            dst.write_bytes(block)
            index.append(
                dict(
                    file=member.name,
                    hash=hashlib.sha256(block).hexdigest(),
                    group=m[1],
                    a=m[2],
                    b=m[3],
                    index=len(index),
                )
            )
            if len(index) % 1000 == 0:
                print("entries", len(index), flush=True)
    if not index:
        raise ValueError("No entries")
    info = dict(
        entries=len(index),
        other=dict(other),
        groups=Counter(r["group"] for r in index),
        monomers=len({r[k] for r in index for k in ("a", "b")}),
        unique_pairs=len({tuple(sorted((r["a"], r["b"]))) for r in index}),
    )
    print(info, flush=True)
    print(
        save(scratch / "entries.json", dict(info=info, source=SOURCE, records=index)),
        flush=True,
    )


def rigid(x):
    # Separated by motion, without any coordinate cut based on contact size.
    motion = x[-1, :, 0] - x[0, :, 0]
    mobile = motion > 0.5 * (motion.min() + motion.max())
    n = int((~mobile).sum())
    if n < 1 or n >= len(motion) or not np.array_equal(mobile, np.arange(len(motion)) >= n):
        raise ValueError("Noncontiguous fragments")
    displacement = x - x[0]
    shift = displacement[:, n:].mean(1)
    deviation = max(
        np.max(abs(displacement[:, :n])), np.max(abs(displacement[:, n:] - shift[:, None, :]))
    )
    if np.max(abs(shift[:, 1:])) > 1.0e-5 or np.min(np.diff(shift[:, 0])) <= 0:
        raise ValueError("Not a monotone translation")
    gap = x[:, n:, 0].min(1) - x[:, :n, 0].max(1)
    return n, float(deviation), gap


def load_curve(folder, row):
    src = folder / f"{row['index']}.lmdb"
    if digest(src) != row["hash"]:
        raise ValueError("LMDB checksum")
    names, z, d = frames(src)
    if tuple(names) != (row["a"], row["b"]):
        raise ValueError(("Identifier mismatch", names, row))
    r = d["distance"]
    n, deviation, gap = rigid(d["pos"])
    x = d["pos"]
    f = d["forces"]
    gaperr = float(np.max(abs(gap - r)))
    if deviation > 2.0e-5 or gaperr > 2.0e-5 or np.any(np.diff(r) <= 0):
        raise ValueError(("Unexpected translations", deviation, gaperr, r[0], r[-1]))
    a = x[:, :n]
    b = x[:, n:]
    distance = (
        mp.Box(mp.core.Cell.undefined())
        .pairwise_distances(a.astype(float, copy=False), b.astype(float, copy=False))
        .min((1, 2))
    )
    left = f[:, :n].sum(1)
    right = f[:, n:].sum(1)
    if min(distance) <= 0 or not 0 < z.min() <= z.max() <= 118:
        raise ValueError("Invalid nuclei")
    meta = dict(
        row,
        n=n,
        atoms=len(z),
        frames=len(r),
        min_gap=float(r.min()),
        max_gap=float(r.max()),
        rigid=deviation,
        gap_error=gaperr,
        order0=int(d["order"][0]),
        order1=int(d["order"][-1]),
        min_distance=float(distance.min()),
    )
    arrays = dict(
        coords=x.reshape(-1, 3),
        z=z,
        gap=r,
        order=d["order"],
        distance=distance,
        force=0.5 * (right - left),
        net=right + left,
        energy=d["energy"],
    )
    return meta, arrays


def process(task):
    folder, row = task
    try:
        return load_curve(folder, row)
    except Exception as error:
        return dict(row, error=repr(error)[:480]), None


def extract(root, scratch, stamp, workers):
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    from long_range import records
    from nonbonded.identity import read

    if digest(root / "evidence/acceptance.md") != ACCEPTANCE or not 1 <= workers <= 12:
        raise ValueError("Protocol")
    book = read(scratch / "entries.json", stamp)
    if book["source"] != SOURCE:
        raise ValueError("Different reference")
    source = scratch / "individual"
    tasks = [(source, r) for r in book["records"]]
    info = []
    missing = []
    start = atoms = coords = 0
    arrays = {}
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
        for j, (row, batch) in enumerate(pool.map(process, tasks, chunksize=8)):
            if batch is None:
                if len(missing) < 5:
                    print("failed", row["file"], row["error"], flush=True)
                missing.append(row)
                continue
            row.update(start=start, offset=coords, atom_start=atoms)
            start += row["frames"]
            atoms += row["atoms"]
            coords += len(batch["coords"])
            for k, v in batch.items():
                arrays.setdefault(k, []).append(v)
            info.append(row)
            if j % 512 == 511:
                print("parsed", j + 1, len(missing), start, flush=True)
    save(scratch / "missing.json", missing)
    if missing or len(info) != len(tasks):
        raise ValueError(("Unverified records", len(missing)))
    folder = root / "records"
    folder.mkdir(exist_ok=True)
    path = folder / "data.npz"
    np.savez(path, **{k: np.concatenate(v) for k, v in arrays.items()})
    stats = dict(
        files=len(info),
        frames=start,
        atoms=atoms,
        positions=coords,
        max_rigid=max(r["rigid"] for r in info),
        max_gap_error=max(r["gap_error"] for r in info),
        frames_histogram=Counter(r["frames"] for r in info),
        nearest=min(r["min_distance"] for r in info),
    )
    print(stats, flush=True)
    out = dict(
        source=SOURCE,
        protocol=ACCEPTANCE,
        info=stats,
        entries=stamp,
        arrays=digest(path),
        code=[digest(Path(__file__)), digest(Path(records.__file__))],
        records=info,
    )
    print(save(path.with_suffix(".json"), out), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("scratch", type=Path)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--source", type=Path)
    mode.add_argument("--entries")
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    if a.source:
        unpack(a.source, a.scratch)
    else:
        extract(a.root, a.scratch, a.entries, a.workers)
