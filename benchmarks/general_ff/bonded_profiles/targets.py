"""Read the fixed #140 sample in physical units. Scratch arrays are disposable."""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import molpy as mp
import numpy as np

from bonded_profiles import census, frozen
from conformers import pack
from field_response.common import digest, read, require, save

CENSUS = "cc683641ee9053b2374c7ae40e78e8f1b1878f5f82cd91cb0d59bc9a8d7cf986"
KCAL = 627.5094740631
QUANTILES = (0, 0.5, 0.95, 0.99, 1)


def roster(root, split):
    meta = read(root / "records/census.json", CENSUS)
    require(
        meta["spec"] == census.SPEC
        and meta["roster"] == census.ROSTER
        and meta["source"] == pack.SOURCE
        and frozen.historical(meta, "census.py")
        and split in census.SPLITS,
        "Roster mismatch",
    )
    return meta["records"][split]


def extract(root, src, dest, split):
    rows = roster(root, split)
    if split == "confirmation":
        # Evaluation is allowed only after a concrete candidate is signed and present.
        lock = read(root / "records/lock.json")
        require(
            lock["census"] == CENSUS
            and lock["models"]
            and all(digest(root / "models" / k) == v for k, v in lock["models"].items()),
            "Not locked",
        )
    d = dest / split
    d.mkdir(parents=True)
    frames = np.cumsum([0] + [r["frames"] for r in rows])
    atoms = np.cumsum([0] + [len(r["z"]) * r["frames"] for r in rows])
    shape = (int(atoms[-1]), 3)

    def write(key, shape):
        return np.lib.format.open_memmap(
            d / (key + ".npy"), mode="w+", dtype=np.float64, shape=shape
        )

    x, f, e = write("x", shape), write("f", shape), write("e", (int(frames[-1]),))
    stats = []
    with h5py.File(src, "r") as h:
        for i, r in enumerate(rows):
            m, n = r["frames"], len(r["z"])
            g = h[r["uid"]]
            coords = census.coordinates(g, r)
            y = pack.field(g, "dft_total_energy", (m,), "hartree")
            grad = pack.field(g, "dft_total_gradient", (m, n, 3), "hartree/bohr")
            relative = KCAL * (y - y.mean())
            force = (-KCAL / pack.BOHR) * grad
            if "formation_energy" in g:
                form = pack.field(g, "formation_energy", (m,), "hartree")
                require(np.ptp(y - form) < 1e-8, "Inconsistent relative energy")
            net, torque = mp.op.force_resultants(coords, force)
            stats.append(
                (
                    np.ptp(relative),
                    np.sqrt(np.mean(force**2)),
                    abs(force).max(),
                    abs(net).max(),
                    abs(torque).max(),
                )
            )
            x[atoms[i] : atoms[i + 1]] = coords.reshape(-1, 3)
            e[frames[i] : frames[i + 1]] = relative
            f[atoms[i] : atoms[i + 1]] = force.reshape(-1, 3)
            if i % 2000 == 0:
                print(split, i, flush=True)
    for a in (x, f, e):
        a.flush()
    summary = {
        k: np.quantile(c, QUANTILES).tolist()
        for k, c in zip(
            ("range_kcal", "rms_force", "max_component", "net_force", "torque"),
            np.array(stats).T,
            strict=True,
        )
    }
    result = dict(
        census=CENSUS,
        source=pack.SOURCE,
        hartree_kcal=KCAL,
        bohr_angstrom=pack.BOHR,
        graphs=len(rows),
        frames=int(frames[-1]),
        atoms=int(atoms[-1]),
        quantiles=QUANTILES,
        stats=summary,
        program=digest(__file__),
        arrays={p.name: digest(p) for p in sorted(d.glob("*.npy"))},
    )
    print(split, summary, save(root / "records" / (split + "-target.json"), result))
    return result


class Targets:
    """Rows index molecule graphs, arrays index configuration atoms in map order."""

    def __init__(self, root, base, split):
        self.rows = roster(root, split)
        record = frozen.target_record(
            root / "records" / (split + "-target.json"), "spice", split, __file__
        )
        require(
            record["census"] == CENSUS
            and all(digest(base / split / k) == v for k, v in record["arrays"].items()),
            "Targets changed",
        )
        self.x, self.e, self.f = (
            np.load(base / split / (k + ".npy"), mmap_mode="r", allow_pickle=False)
            for k in ("x", "e", "f")
        )
        self.frames = np.cumsum([0] + [r["frames"] for r in self.rows])
        self.atoms = np.cumsum([0] + [r["frames"] * len(r["z"]) for r in self.rows])
        require(
            len(self.e) == self.frames[-1] and len(self.x) == len(self.f) == self.atoms[-1],
            "Truncated",
        )

    def __getitem__(self, i):
        lo, hi = self.atoms[i : i + 2]
        a, b = self.frames[i : i + 2]
        return self.x[lo:hi].reshape(b - a, -1, 3), self.e[a:b], self.f[lo:hi].reshape(b - a, -1, 3)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "source", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--held", action="store_true")
    a = p.parse_args()
    require(digest(a.source) == pack.SOURCE, "Wrong source")
    for split in ("confirmation",) if a.held else ("fit", "dev"):
        extract(a.root, a.source, a.output, split)
        Targets(a.root, a.output, split)
