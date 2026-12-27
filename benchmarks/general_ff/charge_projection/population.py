"""A new calibration and neutral confirmation split within the non-historical SPICE side."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import h5py
import molpy as mp
import numpy as np

import scaffold_registry as registry
import scaffold_spice as spice
from deformation import dataset, records, roster
from deformation_check import forecast
from field_response.common import require
from nonbonded.identity import digest, hashtext, read, save

SPEC = "3fd888a582716109a2db7836cfe0b88f1b9121906fbe908bcd6f726d3a49ef7a"
FIT = 8192
VALIDATE = 1024


def prior_rows(previous, protected):
    """Keep the source index even when a native merge removes an old row."""
    rows = []
    used = set(protected)
    for i, row in enumerate(previous):
        group = registry.native(row["group"])
        side = row["split"]
        if group in used or spice.partition(group) != side:
            continue
        if not registry.allowed(group, registry.FIT if side == "fit" else registry.HELD):
            continue
        used.add(group)
        rows.append(
            dict(row, historical_group=row["group"], group=group, prior_index=i, pool="old_" + side)
        )
    return rows


def select(items, previous, protected=frozenset(), *, assigned=False):
    """Select one member per group.

    In a two-way source split, dev is held for confirmation and the tail of
    fit becomes development. A registered three-way split already specifies
    all roles, so a development group cannot move into confirmation.
    """
    blocked = {r["group"] for r in previous} | protected
    chosen = [dict(r, pool="old_" + r["split"]) for r in previous]
    confirmation = []
    sizes = Counter()
    for r in sorted(items, key=lambda v: hashtext("charge135|" + v["uid"])):
        side, group = r["split"], r["group"]
        if r["net"] or group in blocked or side not in ("fit", "dev", "confirmation"):
            continue
        if not assigned:
            if side == "dev":
                side = "confirmation"
            elif side == "fit" and sizes["fit"] >= FIT:
                side = "dev"
        if side == "confirmation":
            confirmation.append(dict(r, pool="neutral_confirmation"))
        elif sizes[side] < (FIT if side == "fit" else VALIDATE):
            chosen.append(dict(r, pool="extra_" + side))
            sizes[side] += 1
        blocked.add(group)
    return chosen, confirmation


def index(a):
    require(
        digest(a.root / "evidence/spec.md") == SPEC and digest(a.source) == roster.SOURCE,
        "Source or scope",
    )
    require(not (a.root / "records/roster.json").exists(), "Keep the signed population intact")
    protected = registry.project(r["group"] for r in forecast.panel(a.panel))
    protected.update(k for k, v in spice.index().items() if v & spice.HISTORY or v.bit_count() > 1)
    old = prior_rows(dataset.inputs(a.dev), protected)
    with h5py.File(a.source, "r") as f:
        seen, counts = roster.roster(f)
    protected.update(
        r["group"]
        for r in seen.values()
        if r["split"] == "confirmation" and not registry.allowed(r["group"], registry.HELD)
    )
    rows, test = select(seen.values(), old, protected, assigned=True)
    groups = {r["group"] for r in rows + test}
    require(
        len(groups) == len(rows) + len(test)
        and len(test) > 0
        and not groups.intersection(protected)
        and all(spice.partition(r["group"]) == r["split"] for r in rows + test)
        and all(r["net"] == 0 and r["split"] == "confirmation" for r in test)
        and all(r["net"] == 0 and r["split"] in ("fit", "dev") for r in rows[len(old) :]),
        "Invalid split",
    )
    summary = Counter(r["pool"] for r in rows + test)
    print(summary, flush=True)
    stamp = save(
        a.root / "records/roster.json",
        dict(
            spec=SPEC,
            source=roster.SOURCE,
            program=digest(__file__),
            group=dataset.ROSTER,
            former_panel=forecast.PANEL,
            molpy=mp.__version__,
            old_rows=len(old),
            native_index=spice.INDEX,
            pre_filter=counts,
            counts=summary,
            calibration=rows,
            confirmation=test,
        ),
    )
    print("roster", stamp, flush=True)
    return stamp


def collect(root, source, stamp, label, prior=None):
    book = read(root / "records/roster.json", stamp)
    require(
        book["program"] == digest(__file__)
        and book["spec"] == SPEC
        and book["source"] == roster.SOURCE,
        "Different census",
    )
    rows = book[label]
    known = None
    if prior:
        require(label == "calibration", "Incorrect old panel")
        h, known = records.load_arrays(prior / "records", "frames", records.FRAMES, dataset)
    coords = []
    targets = []
    frames = 0
    offset = 0
    selected = []
    stats = Counter()
    rejected = []
    mbis = []
    with h5py.File(source, "r") as f:
        for i, r in enumerate(rows):
            x, y, q = dataset.inspect(f[r["uid"]], r)
            k, n, _ = x.shape
            ok = q["geometry"]["frames"] == 0
            if known is not None and i < book["old_rows"]:
                pos = r["prior_index"]
                t = h["records"][pos]
                require(
                    t["uid"] == r["uid"] and ok == h["quality"][pos]["eligible"],
                    "Prior roster differs",
                )
                np.testing.assert_array_equal(
                    x.reshape(k * n, 3), known["coords"][t["offset"] : t["offset"] + k * n]
                )
                np.testing.assert_array_equal(y, known["dipoles"][t["start"] : t["start"] + k])
            if not ok:
                rejected.append({"index": i, "reason": q["geometry"]})
                continue
            if q["mbis"]:
                mbis.append(q["mbis"]["correct_D"])
            selected.append(dict(r, start=frames, offset=offset, index=i))
            stats[r["pool"]] += 1
            coords.append(x.reshape(k * n, 3))
            targets.append(y)
            frames += k
            offset += k * n
            if i % 1024 == 0:
                print(label, i, frames, flush=True)
    x, y = np.concatenate(coords), np.concatenate(targets)
    require(
        x.shape == (offset, 3)
        and y.shape == (frames, 3)
        and np.isfinite(x).all()
        and np.isfinite(y).all()
        and len(selected) + len(rejected) == len(rows),
        "Coverage",
    )
    if prior:
        full = Counter(
            t["split"] for t, q in zip(h["records"], h["quality"], strict=True) if q["eligible"]
        )
        expected = Counter(
            t["pool"]
            for t in rows[: book["old_rows"]]
            if h["quality"][t["prior_index"]]["eligible"]
        )
        require(
            full == {"fit": 1434, "dev": 340}
            and all(stats[k] == expected[k] for k in ("old_fit", "old_dev")),
            "Prior screen",
        )
    qa = np.quantile(mbis, [0.5, 0.95, 1]).tolist()
    require(qa[0] < 0.01, "Dipole reconstruction")
    file = root / "records" / (label + ".npz")
    np.savez(file, coords=x, dipoles=y)
    print(label, stats, frames, len(rejected), qa)
    print(
        save(
            file.with_suffix(".json"),
            dict(
                roster=stamp,
                kind=label,
                program=digest(__file__),
                arrays=digest(file),
                graphs=selected,
                counts=stats,
                rejected=rejected,
                frames=frames,
                mbis_n=len(mbis),
                mbis=qa,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "source", "dev", "panel"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    stamp = index(a)
    collect(a.root, a.source, stamp, "calibration", a.dev)
