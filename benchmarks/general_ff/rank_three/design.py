"""Four frozen subclusters for each 3B-69 geometry and native AMOEBA profile."""

from __future__ import annotations

from pathlib import Path

import molpy as mp
import numpy as np

from cluster_transfer import data
from native_rank import selection
from native_release import finite
from nonbonded.identity import digest, read
from rank_cluster import export
from three_body import metrics, samples

SPEC = "70d88063424d51418586f97a384245ea264da785150aa1dd7b944a2baf84c3db"
PARENT = "dc2a198f014c944246239e154f2d4b9b731e95122d685042e557d7f8659a212e"
R1 = "8cafd3f977f7c2135bc3fcc7345cc0038124b968cbf0d30903fc7834be78b055"
ORIGINAL = "433d13835d7072e299e15f43edb2c1fc0d7dded21f03df7a5d68bd9243fc8b82"
PURE = ("P0", "P1", "P2")
FULL = {"60A": ("S60", "P60"), "65A": ("S65", "P65")}
LABELS = samples.LABELS


def inputs(root, source):
    if (
        digest(root / "evidence/spec.md") != SPEC
        or selection.R1 != R1
        or selection.READOUTS["60A"] != ORIGINAL
    ):
        raise ValueError("Changed graph model or source")
    packet = samples.load(source, metrics.INPUT)
    rows = packet["entries"]
    catalog = packet["catalog"]
    if (
        tuple(r["tag"] for r in rows) != samples.ORDER
        or len(catalog) != 30
        or {r["tag"] for r in rows if r["alternate_delta"] is not None} != {"12c", "19a"}
        or sorted({z for value in catalog.values() for z in value["z"]}) != [1, 6, 7, 8]
    ):
        raise ValueError("Incomplete 3B-69 roster")
    return rows, catalog


def pilot(rows, catalog):
    info = []
    for j, row in enumerate(rows):
        names = row["labels"]
        x = np.asarray(row["geometry"])
        pairs = mp.Box(mp.core.Cell.undefined()).pairwise_distances(x, x)
        owner = np.repeat(np.arange(3), [len(catalog[k]["z"]) for k in names])
        if (
            len(owner) != len(x)
            or x.shape != (len(x), 3)
            or not np.isfinite(pairs).all()
            or pairs.max() >= 22
            or pairs[np.triu_indices(len(x), 1)].min() <= 0.45
        ):
            raise ValueError("Unsupported native window")
        info.append(
            (
                len(x),
                pairs.max(),
                pairs[owner[:, None] != owner[None, :]].min(),
                len(set(names)),
            )
        )
    counts, diameter, nearest, unique = np.transpose(info)
    picked = {
        int(k)
        for k in (
            counts.argmin(),
            counts.argmax(),
            diameter.argmax(),
            nearest.argmin(),
            unique.argmax(),
        )
    }
    picked.update(j for j, r in enumerate(rows) if r["alternate_delta"] is not None)
    return sorted(picked)


def settings(name):
    if name in PURE:
        return dict(
            permanent_rank=int(name[1]), penetration=False, polarization=True, short_range="off"
        )
    if name not in (*FULL["60A"], *FULL["65A"]):
        raise ValueError("Unexpected physics")
    return dict(
        permanent_rank=2,
        penetration=True,
        polarization=name.startswith("P"),
        short_range=name[1:] + "A",
    )


def requests(row, catalog, name):
    for key, names, x in samples.subsets(row, catalog):
        fragments = []
        i = 0
        for uid in names:
            table = catalog[uid]
            n = len(table["z"])
            fragments.append(dict(smiles=table["smiles"], xyz=x[i : i + n].tolist()))
            i += n
        req = dict(settings(name), steps=0, profile="gas22", molecules=fragments)
        cfg, items, z = export.decode(req)
        if cfg != settings(name) or len(items) != len(names) or not set(z) <= {1, 6, 7, 8}:
            raise ValueError("Unexpected deployment settings")
        np.testing.assert_array_equal(np.concatenate([v[1][0] for v in items.values()]), x)
        yield key, names, req, items


def provenance(name, info):
    r = settings(name)
    if (
        info["settings"] != r
        or info["base"] != R1
        or info["elements"] != [1, 6, 7, 8]
        or info["short_range"]
        != (None if name in PURE else selection.READOUTS[r["short_range"]])
        or finite.gas_window(dict(profile="gas22")) != (22.0, 24.0)
    ):
        raise ValueError("Wrong deployment plan")
    return dict(
        spec=SPEC,
        profile=name,
        engine=data.ENGINE,
        source=metrics.INPUT,
        base=R1,
        graph=info,
        code=digest(Path(__file__)),
        cluster=digest(Path(export.__file__)),
        range=digest(Path(finite.__file__)),
        generator=digest(Path(selection.__file__)),
    )


def verify_input(path, req, names, info):
    data = read(path / "inference.json")
    deck = read(path / "deck.json", data["deck"])
    params = read(path / "parameters.json", deck["parameters"])
    if (
        read(path / "request.json", data["request"]) != req
        or any(data[k] != v for k, v in info.items())
        or data["graphs"] != len(set(names))
        or data["copies"] != len(names)
        or data["graph_calls_per_step"]
        or deck["network_calls_per_step"]
        or not deck["amoeba"]
        or deck["steps"]
        or deck["cut"] != 24
        or deck["profile"] != "gas22"
        or (deck["curves"] > 0) != req["penetration"]
        or params["interaction"] != data["interaction"]
        or params["settings"] != info["settings"]
        or params["profile"] != "gas22"
        or params["short_range_release"] != info["short_range"]
        or data["cluster_spec"] != export.SPEC
    ):
        raise ValueError("Stale parameters or extra network calls")
    for t, u in zip(params["molecules"].values(), req["molecules"], strict=True):
        if t["smiles"] != u["smiles"] or abs(sum(t["q"])) > 1e-10 or t["net"] != 0:
            raise ValueError("Incorrect molecular order or charge")
    np.testing.assert_array_equal(
        params["initial"], np.concatenate([m["xyz"] for m in req["molecules"]])
    )
    return params, deck
