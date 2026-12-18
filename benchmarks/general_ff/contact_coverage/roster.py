"""Reconstruct the exact atomic endpoints from the frozen training lookup."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from chemistry import mapped_mol
from contact_coverage.distances import LEVELS, WIDTH, code
from generalization import channels, geometry
from nonbonded.identity import digest, save

FIT = "4a4d9d4d806eb490a7041ca30bdde21d4516f6891ec62624911a23a0f405af7f"
PLAN = "56b61996c5c21a1cc44665154e071e9fccbf77a6f4d377fab204c3d7e5c230c6"


def endpoints(base, old):
    meta, data = geometry.pull(base / "cache", "fitting", FIT)
    groups = geometry.inputs(base, old)
    active = set()
    ids = []
    previous = 0
    first = 0
    offset = 0
    cat = data["kind"]
    lookup = data["lookup"]
    numbers = []
    for m, part in enumerate(groups):
        header, raw, roster, slugs, catalog = part
        names, _ = geometry.audit_roster(*part)
        if names & active or len(names) != len(roster):
            raise ValueError("Repeated graph pair")
        active.update(names)
        ids.extend(header["records"])
        expected = np.concatenate(
            [channels.classify(mapped_mol(catalog[k]["smiles"])) for k in slugs]
        )
        numbers.extend(z for k in slugs for z in catalog[k]["z"])
        np.testing.assert_array_equal(cat[offset : offset + len(expected)], expected)
        frames = slice(previous, previous + len(raw["n"]))
        np.testing.assert_array_equal(data["domain"][frames], np.full(len(raw["n"]), bool(m)))
        np.testing.assert_array_equal(data["dev"][frames], raw["dev"])
        np.testing.assert_array_equal(data["n"][frames], raw["n"])
        start = len(ids) - len(roster)
        np.testing.assert_array_equal(data["pair"][frames], raw["pair"] + start)
        for i in range(0, len(raw["r"]), 500000):
            j = min(i + 500000, len(raw["r"]))
            where = slice(first + i, first + j)
            a, b = raw["l"][i:j] + offset, raw["u"][i:j] + offset
            np.testing.assert_array_equal(lookup[data["l"][where]], geometry.compact(a, b, cat))
            np.testing.assert_array_equal(lookup[data["u"][where]], geometry.compact(b, a, cat))
            np.testing.assert_array_equal(raw["r"][i:j], data["r"][where])
        previous += len(raw["n"])
        first += len(raw["r"])
        offset += len(expected)
    if (
        ids != meta["records"]
        or len(numbers) != len(cat)
        or channels.NC != 16
        or len(data["r"]) != first
    ):
        raise ValueError("Different frozen lookup")
    z = np.asarray(numbers, dtype=np.int32)
    records = []
    for domain in (False, True):
        good = (data["domain"] == domain) & ~data["dev"]
        frame = np.flatnonzero(good).astype(np.int32)
        atom = np.repeat(good, data["n"])
        f = np.repeat(frame, data["n"][good])
        p = data["pair"][f].astype(np.int32)
        a = (lookup[data["l"][atom]] // channels.NC).astype(np.int32)
        b = (lookup[data["u"][atom]] // channels.NC).astype(np.int32)
        r = data["r"][atom]
        if not (np.isfinite(r).all() and r.min() > 0 and len(r) == len(p)):
            raise ValueError("Invalid fitted contacts")
        item = (len(np.unique(p)), len(frame), len(r))
        if item != ((4096, 12288, 578316) if domain else (2004, 191834, 13485879)):
            raise ValueError(("Unexpected partition", item))
        print("organic" if domain else "DES", item, float(r.min()), float(r.max()), flush=True)
        records.append((p, f, a, b, r))
    return records, z, cat.astype(np.int32)


def build(a):
    if digest(a.root / "evidence/spec.md") != PLAN:
        raise ValueError("Different protocol")
    data, z, classes = endpoints(a.base, a.old)
    files = {}
    for name, (p, f, i, j, r) in zip(("DES", "organic"), data, strict=True):
        keys = {}
        for level in LEVELS:
            t = code(z, classes, level)
            if t.min() < 0 or t.max() >= WIDTH:
                raise ValueError("Invalid atomic codes")
            col, row = t[i], t[j]
            keys[level] = np.minimum(col, row) * WIDTH + np.maximum(col, row)
        out = a.root / "records" / (name + ".npz")
        np.savez(out, pair=p, frame=f, distance=r, **keys)
        files[name] = digest(out)
    print(
        save(
            a.root / "evidence/fit.json",
            dict(
                spec=PLAN,
                source=FIT,
                code=digest(Path(__file__)),
                files=files,
                classes=channels.CLASSES,
            ),
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "base", "old"):
        parser.add_argument(name, type=Path)
    build(parser.parse_args())
