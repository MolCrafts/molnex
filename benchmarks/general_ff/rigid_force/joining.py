"""Assemble only the approved training and development labels and the selected 27 arms."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from generalization import freeze
from generalization.geometry import CONTACTS, pull
from nonbonded.identity import digest, read, save
from rigid_force.load import load

DIRECTIONS = "96f1ae58003108c213da1f2e1ba1aaae1893fb253e685fe0d2029bcfdc644b08"
PROTOCOL = "646ba283e090320c50f1f3b0f12405c8bd17b0aed68d5ed2c97cf92f81d547ee"


def append(data, geometry, labels):
    pick = data["domain"]
    if not (np.all(pick[-len(geometry["n"]) :]) and pick.sum() == len(geometry["n"])):
        raise ValueError("Organic order")
    np.testing.assert_array_equal(data["n"][pick], geometry["n"])
    np.testing.assert_array_equal(data["dev"][pick], geometry["dev"])
    active = np.zeros(len(pick), bool)
    target = np.zeros((len(pick), 3))
    for name, dev in (("fit", False), ("dev", True)):
        label = labels[name]
        used = (geometry["dev"] == dev) & np.isin(geometry["original"], label["original"])
        np.testing.assert_array_equal(geometry["original"][used], label["original"])
        ids = np.flatnonzero(pick)[used]
        if len(ids) != 3 * label["pairs"] or (dev and len(ids) != 1536):
            raise ValueError("Missing force observations")
        active[ids] = True
        target[ids] = label["force"]
    if (active & ~pick).any() or not np.isfinite(target).all():
        raise ValueError("Invalid force subset")
    data["force"] = target
    data["has_force"] = active
    for key in ("cp_force", "pol_force"):
        z = np.zeros_like(target)
        z[pick] = geometry[key]
        data[key] = z
    data["direction"] = geometry["direction"]
    data["original"] = geometry["original"]
    return data


def warm(base):
    release = read(base / "release/manifest.json", freeze.OUT)
    weights = []
    modes = []
    mix = []
    for mode in ("static", "mutual"):
        w, _ = freeze.require(base, mode)
        weights.append(np.pad(w, ((0, 1024 - len(w)), (0, 0))))
        modes.append(len(w))
        name = release["choice"][mode]
        mix.append(0.25 if "25_" in name else 0.5)
    return dict(widths=np.array(modes), organic=np.array(mix), start=np.stack(weights, 1))


def assemble(root, base, fit, dev):
    if digest(root / "evidence/training.md") != PROTOCOL:
        raise ValueError("Training protocol changed")
    key = read(base / "evidence/approval.json")["config"]["task"]["data"]
    audit = read(base / "results/replay.json")
    if audit["sources"]["data"] != key or read(base / "release/manifest.json", freeze.OUT)[
        "replay"
    ] != digest(base / "results/replay.json"):
        raise ValueError("Wrong warm start")
    prev, data = pull(base / "cache", "fitting", key)
    meta, geo = pull(root / "cache", "directions", DIRECTIONS)
    if meta["input"] != CONTACTS or meta["records"] != prev["records"][-4608:]:
        raise ValueError("Different dimer order")
    stamps = dict(fit=fit, dev=dev)
    labels = {k: load(root, base, k, h) for k, h in stamps.items()}
    if len({l["plan"] for l in labels.values()}) != 1 or any(
        q["qm"] != prev["qm"] for q in labels.values()
    ):
        raise ValueError("Different level of theory")
    append(data, geo, labels)
    data.update(warm(base))
    dst = root / "cache/fitting.npz"
    np.savez(dst, **data)
    audit = {
        k: {name: q[name] for name in ("maxima", "plan", "pairs", "unit")}
        for k, q in labels.items()
    }
    summary = dict(
        protocol=PROTOCOL,
        previous=key,
        geometry=DIRECTIONS,
        base=freeze.OUT,
        labels=stamps,
        schema="30A",
        references=audit,
        arrays=digest(dst),
        records=prev["records"],
        source=digest(Path(__file__)),
        stats=prev["stats"],
        widths=data["widths"].tolist(),
        organic=data["organic"].tolist(),
    )
    print(audit, summary["widths"], summary["organic"], flush=True)
    print(save(dst.with_suffix(".json"), summary))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "base"):
        p.add_argument(k, type=Path)
    p.add_argument("fit")
    p.add_argument("dev")
    assemble(**vars(p.parse_args()))
