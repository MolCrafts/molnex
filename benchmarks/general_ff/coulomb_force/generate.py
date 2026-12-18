"""Compute paired translation derivatives, restartably, without reading total-force targets."""

from __future__ import annotations

import argparse
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from coulomb_force import approval, dataset
from coulomb_force.translation import evaluate
from generalization.dft import KCAL
from medium_coulomb.approval import require
from rigid_force.references import digest, read, write

_STATE = {}


def validate(entry, ref):
    f = np.asarray(entry["forces"])
    total = np.asarray(entry["force"])
    e = np.asarray(entry["terms"])
    require(
        f.shape == (4, 3)
        and total.shape == (3,)
        and e.shape == (4,)
        and np.isfinite(f).all()
        and np.isfinite(total).all()
        and np.isfinite(e).all()
        and 0 <= entry["reciprocity"] < 1e-6
        and 0 <= entry["residual"] < 1e-8,
        "Invalid Coulomb force record",
    )
    pe = float(
        max(abs(e - KCAL * np.array(ref["terms"])).max(), abs(entry["energy"] - ref["coulomb"]))
    )
    require(pe < 2e-6 and abs(float(e.sum()) - entry["energy"]) < 1e-9, "Unmatched 71 energies")
    np.testing.assert_allclose(f.sum(0), total, rtol=0, atol=1e-9)
    np.testing.assert_allclose(
        f[3], np.add(entry["projection"], entry["metric"]), rtol=0, atol=1e-8
    )
    return pe


def initialize(root, source, contacts, split, proof):
    data = dataset.Data(source, contacts, split)
    meta = dict(
        protocol=approval.calibrate.SPEC,
        source=data.link,
        split=split,
        approval=proof,
        program=digest(Path(__file__)),
    )
    _STATE.update(data=data, folder=root / "qm" / split, meta=meta)


def checks(out, data, i, meta):
    source = data.pair(i)
    require(
        out["binding"] == meta
        and out["number"] == i
        and out["key"] == source["key"]
        and out["pair"] == source["pair"]
        and out["reference"] == data.index["pairs"][str(i)]
        and out["seconds"] > 0
        and len(out["frames"]) == 3,
        "Unmatched segment",
    )
    ret = []
    for j, (item, ref) in enumerate(zip(out["frames"], source["values"], strict=True)):
        require(
            item["pose"] == ref["pose"] == j
            and all(item[k] == ref[k] for k in ("a", "b", "nearest", "shift")),
            "Wrong placement",
        )
        ret.append(validate(item, ref))
    return max(ret)


def one(i):
    folder, data, meta = (_STATE[k] for k in ("folder", "data", "meta"))
    dest = folder / (str(i) + ".json")
    saved = dest.exists()
    if not saved:
        start = perf_counter()
        frames = []
        pair = data.pair(i)
        for j in range(3):
            a, b, mol, l, r, ref = data.frame(i, j)
            got = evaluate(a, b, mol, l, r)
            validate(got, ref)
            frames.append(dict(got, pose=j, **{k: ref[k] for k in ("a", "b", "nearest", "shift")}))
        item = dict(
            binding=meta,
            number=i,
            key=pair["key"],
            pair=pair["pair"],
            reference=data.index["pairs"][str(i)],
            frames=frames,
            seconds=perf_counter() - start,
        )
        checks(item, data, i, meta)
        write(dest, item)
    pin = digest(dest)
    current = read(dest, pin)
    return (
        str(i),
        pin,
        checks(current, data, i, meta),
        max(np.linalg.norm(q["force"]) for q in current["frames"]),
        saved,
    )


def run(root, source, contacts, split, proof, workers):
    require(1 <= workers <= 12 and split in ("fit", "dev"), "Only development folds")
    approval.approved(root, proof)
    folder = root / "qm" / split
    folder.mkdir(exist_ok=True)
    dest = root / "records" / (split + ".json")
    require(not dest.exists(), "A completed batch is immutable")
    start = perf_counter()
    src = dataset.Data(source, contacts, split)
    indices = src.roster.indices
    require(
        len(indices) == len(set(indices)) and set(map(str, indices)) == set(src.index["pairs"]),
        "Duplicate rows",
    )
    ready = {}
    peak = fmax = 0.0
    reused = 0
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=initialize,
        initargs=(root, source, contacts, split, proof),
    ) as pool:
        for i, pin, err, force, old in pool.map(one, indices, chunksize=1):
            require(i not in ready, "Repeated pairing")
            ready[i] = pin
            peak = max(peak, err)
            fmax = max(fmax, float(force))
            reused += old
            if len(ready) in (1, 4, 12, len(indices)) or len(ready) % 32 == 0:
                print(
                    split,
                    len(ready),
                    "/",
                    len(indices),
                    reused,
                    round(perf_counter() - start, 2),
                    peak,
                    fmax,
                    flush=True,
                )
    require(
        set(ready) == set(src.index["pairs"])
        and {p.name for p in folder.iterdir()} == {i + ".json" for i in ready},
        "Unexpected work directory",
    )
    approval.approved(root, proof)
    print(
        write(
            dest,
            dict(
                source=src.link,
                split=split,
                pairs=ready,
                max_energy_difference=peak,
                max_force=fmax,
                workers=workers,
                seconds=perf_counter() - start,
                used=reused,
                approval=proof,
                program=digest(Path(__file__)),
            ),
        ),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "source", "contacts"):
        p.add_argument(k, type=Path)
    p.add_argument("split", choices=("dev", "fit"))
    p.add_argument("proof")
    p.add_argument("workers", type=int)
    run(**vars(p.parse_args()))
