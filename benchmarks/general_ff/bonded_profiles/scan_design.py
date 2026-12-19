"""Share the SPICE sufficient-statistics implementation for independently pinned scans."""

from __future__ import annotations

import argparse
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from bonded_profiles import charges, graph, models, scans, statistics
from bonded_profiles.physics import label_quality
from chemistry import mapped_mol
from field_response.common import digest, read, require, save

PLAN = "3119fd81a6471cf33291aba446e5b94107b3faa27e70797b52537411de125145"
SAMPLES = "29b6923da2ecf7077a4e0b06744828fdf7862de19f137b2cee73590d94034feb"
LABELS = {
    "dev": "6178308e21311b217fe6d4e05139924299cc03e9b918cb83f9473b0b52108ae0",
    "fit": "e4003ce89a1bc06cfa84e03b4db9cbd651ae3c334d1b384318f01cfe0a75a777",
}


def arguments(doc):
    p = argparse.ArgumentParser(description=doc)
    for k in ("root", "base", "spice", "spice_cache", "scan", "scan_cache", "weights", "lj"):
        p.add_argument(k, type=Path)
    return p


class Eligible:
    """Filter an unusable reference scan as a whole before allocating any design rows."""

    def __init__(self, t, split):
        self.data = t
        self.ids = []
        self.discarded = {}
        for i, r in enumerate(t.rows):
            x, _, f = t[i]
            keep = int(label_quality(x, f).sum())
            if keep < 5:
                self.discarded[r["uid"]] = r["frames"]
            else:
                self.ids.append(i)
        self.rows = [dict(t.rows[i], pool=f"torsion-{split}") for i in self.ids]

    def __getitem__(self, i):
        return self.data[self.ids[i]]


def enroll(a, split):
    require(
        digest(a.root / "evidence/spec.md") == PLAN
        and digest(a.scan / "records/scans-42.json") == SAMPLES
        and digest(a.scan / f"records/{split}-targets.json") == LABELS[split],
        "Changed sources",
    )
    t = Eligible(scans.Scans(a.scan, a.scan_cache, split), split)
    offsets = np.cumsum([0] + [len(r["z"]) for r in t.rows])
    return t, offsets


def generate(a, split):
    t, offsets = enroll(a, split)
    dst = a.base / split
    dst.mkdir(exist_ok=True)
    path = dst / "states.npy"
    receipt = a.root / f"records/{split}-states.json"
    if not receipt.exists():
        states = np.lib.format.open_memmap(
            path, mode="w+", dtype="<f8", shape=(int(offsets[-1]), 513)
        )
        net = charges.load(a.weights)
        items = (charges.topology(mapped_mol(r["smiles"])) for r in t.rows)
        imbalance = 0
        for i, (_, y) in enumerate(zip(t.rows, charges.encode(net, items), strict=True)):
            states[offsets[i] : offsets[i + 1]] = y
            imbalance = max(imbalance, float(abs(y[:, 0].sum())))
        states.flush()
        require(imbalance < 1e-10 and np.max(abs(states[:, 0])) < 3, "Charge imbalance")
        print(
            split,
            "states",
            save(
                receipt,
                dict(
                    plan=PLAN,
                    panel=SAMPLES,
                    source=charges.INDEX,
                    code=digest(charges.__file__),
                    labels=LABELS[split],
                    program=digest(__file__),
                    atoms=int(offsets[-1]),
                    net=imbalance,
                    sha=digest(path),
                ),
            ),
            flush=True,
        )
    return params(a, split)


def params(a, split):
    t, offsets = enroll(a, split)
    path = a.base / split / "states.npy"
    r = read(a.root / f"records/{split}-states.json")
    require(
        r["code"] == digest(charges.__file__)
        and r["program"] == digest(__file__)
        and r["labels"] == LABELS[split]
        and r["source"] == charges.INDEX
        and r["sha"] == digest(path),
        "Invalid scan states",
    )
    states = np.load(path, mmap_mode="r", allow_pickle=False)
    return t, states, offsets, models.pair_tables(a.lj)[0]


def signature(split):
    return dict(
        code=statistics.signature(),
        program=digest(__file__),
        plan=PLAN,
        panel=SAMPLES,
        labels=LABELS[split],
        lj=graph.LJ_DIGEST,
        source=digest(scans.__file__),
    )


def build(a):
    torch.set_num_threads(1)
    require(1 <= a.workers <= 8, "Invalid CPU budget")
    for split in ("dev", "fit"):
        receipt = a.root / f"records/{split}-design.json"
        if receipt.exists():
            Records(a, split)
            continue
        statistics.DATA = generate(a, split)
        n = len(statistics.DATA[0].rows)
        folder = a.base / split / "design"
        folder.mkdir(exist_ok=True)
        jobs = []
        parts = {}
        for i in range(0, n, 128):
            end = min(i + 128, n)
            part = folder / f"{i:05d}.json"
            if part.exists():
                rec = read(part)
                require(
                    digest(part.with_suffix(".bin")) == rec["file"]
                    and [v[0] for v in rec["rows"]] == list(range(i, end)),
                    "Interrupted design cache",
                )
                parts[part.name] = digest(part)
            else:
                jobs.append((folder, i, end))
        with ProcessPoolExecutor(max_workers=a.workers, mp_context=mp.get_context("fork")) as pool:
            parts.update(dict(pool.map(statistics.block, jobs)))
        rows = [r for k in sorted(parts) for r in read(folder / k, parts[k])["rows"]]
        require([r[0] for r in rows] == list(range(n)), "Incomplete design")
        discarded = statistics.DATA[0].discarded
        statistics.DATA = None
        proof = dict(
            discarded=discarded,
            quality=digest(a.root / "evidence/quality.md"),
            signature=signature(split),
            pieces=parts,
            graphs=n,
            atoms=sum(r[9] for r in rows),
            excluded=sum(r[10] for r in rows),
            frames=sum(r[8] for r in rows),
            prior=np.sqrt([r[11:] for r in rows]).mean(0).tolist(),
            widths=np.quantile([r[7] for r in rows], [0.5, 0.95, 1]).tolist(),
        )
        print(split, proof["prior"], proof["excluded"], save(receipt, proof), flush=True)


class Records(statistics.Records):
    def __init__(self, a, split):
        d = read(a.root / f"records/{split}-design.json")
        require(d["signature"] == signature(split), "Stale force design")
        self.rows = []
        self.arrays = []
        for key, token in sorted(d["pieces"].items()):
            path = a.base / split / "design" / key
            data = read(path, token)
            path = path.with_suffix(".bin")
            require(digest(path) == data["file"], "Damaged batch")
            self.rows.extend(data["rows"])
            self.arrays.extend([np.memmap(path, dtype="<f4", mode="r")] * len(data["rows"]))
        require(len(self.rows) == d["graphs"], "Changed scan count")


if __name__ == "__main__":
    parser = arguments(__doc__)
    parser.add_argument("--workers", type=int, default=4)
    build(parser.parse_args())
