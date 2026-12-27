"""Write and open one physical subset. Exporting from a subset needs no training tree."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from native_tables import inference
from nonbonded.identity import digest, read, save
from split_readout import fit, routed
from split_readout.kernel import checked


def code():
    return {
        p.name: digest(p) for p in (Path(__file__), Path(routed.__file__), Path(routed.k.__file__))
    }


def contract(elements, profile):
    size = routed.sizes(elements, profile)
    return dict(
        code=code(),
        elements=elements,
        profile=profile,
        rank=2,
        polarization=profile == "P",
        penetration=True,
        static=fit.STATIC,
        short=None if profile == "J" else fit.SHORT,
        heads=["permanent"] + ([] if profile == "J" else ["other_" + profile.lower()]),
        parameters=size,
        domain="gas16 internal dimer replay",
        steps=0,
    )


def validate(arrays, elements, profile):
    dims = routed.sizes(elements, profile)
    shapes = dict(
        parameters=(dims["triangular"], dims["heads"] * len(routed.k.CENTERS)),
        centers=(len(elements), 256),
        transform=(256, 8),
    )
    checked(
        set(arrays) == set(shapes)
        and all(
            arr.shape == shapes[key] and arr.dtype == np.float64 and np.isfinite(arr).all()
            for key, arr in arrays.items()
        ),
        "Wrong or additional readout parameters",
    )
    return arrays


def create(root, weights, folder, pin, elements, profile):
    checked(not folder.exists(), "Cannot overwrite an earlier subset")
    settings = contract(elements, profile)
    matrix, transform, meta = fit.load(root, pin)
    checked(meta["md_enabled"] is False, "Invalid scope")
    arrays = validate(routed.select(matrix, transform, elements, profile), elements, profile)
    permanent, _, files = routed.planning(weights, elements, [profile])
    folder.mkdir(parents=True)
    inference.copy_selection(weights, folder / "weights", dict(files=files))
    np.savez(folder / "head.npz", **arrays)
    return save(
        folder / "subset.json",
        dict(
            settings=settings,
            release=pin,
            head=digest(folder / "head.npz"),
            files=files,
            retained_graph=permanent["retained_r1_parameters"],
            weight_bytes=sum((folder / "weights" / f).stat().st_size for f in files)
            + (folder / "head.npz").stat().st_size,
        ),
    )


def contents(folder, metadata):
    wanted = {"weights/" + k for k in metadata["files"]} | {"head.npz", "subset.json"}
    entries = list(folder.rglob("*"))
    checked(
        not any(p.is_symlink() for p in entries)
        and {p.relative_to(folder).as_posix() for p in entries if p.is_file()} == wanted
        and all(p.is_dir() or p.is_file() for p in entries)
        and sum(p.stat().st_size for p in entries if p.is_file() and p != folder / "subset.json")
        == metadata["weight_bytes"],
        "Subset contains extra or missing assets",
    )


def load(folder, token, release, elements, profile):
    checked(len(token) == len(release) == 64, "Missing subset provenance")
    record = read(folder / "subset.json", token)
    settings = contract(elements, profile)
    checked(
        record["settings"] == settings
        and record["release"] == release
        and record["head"] == digest(folder / "head.npz"),
        "Mismatched release, profile or subset",
    )
    contents(folder, record)
    weights = folder / "weights"
    plan, _, files = routed.planning(weights, elements, [profile])
    checked(
        files == record["files"] and plan["retained_r1_parameters"] == record["retained_graph"],
        "Mixed parent weights",
    )
    with np.load(folder / "head.npz", allow_pickle=False) as z:
        arrays = validate(dict(z), elements, profile)
    graphs = routed.Graphs(weights, elements, [profile])
    gen = routed.Routed(graphs, profile, arrays, release)
    checked(
        gen.info["heads"] == settings["heads"] and gen.info["parameters"] == settings["parameters"],
        "Changed routing",
    )
    return gen


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "weights", "folder"):
        p.add_argument(key, type=Path)
    p.add_argument("pin")
    p.add_argument("profile", choices=tuple(routed.MODES))
    p.add_argument("elements", nargs="+", type=int)
    a = p.parse_args()
    stamp = create(**vars(a))
    load(a.folder, stamp, a.pin, a.elements, a.profile)
    print(stamp)


if __name__ == "__main__":
    main()
