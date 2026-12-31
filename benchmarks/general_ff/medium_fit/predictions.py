"""Lock graph, native, continuation and official predictions before scoring 64."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from fixed_fit.contract import require
from medium_contacts import panel
from medium_fit import freeze, geometry, kernel, reference, replay
from nonbonded.identity import digest, read, save

BASE = "158102e0497d306ea71e5dbd153680202c9e0da2a0e28c042fab7fc6a391ae2d"
BYTEFF = "16cb7d9e08b8e0a570538df0c975c2124df715ff4eae22558551f3eb06eaabf9"
APPROVAL = "59a9c7dcd1f33b28e3fb6a63d3c326d30e588723f89258eaf7d6021fb2ff1097"
BRANCHES = {
    "60A": {"s60r2": "static", "p60r2": "mutual"},
    "65A": {"s65r2": "static", "p65r2": "mutual"},
}
MODELS = (*BRANCHES["60A"], *BRANCHES["65A"], "control_static", "control_mutual", "ff", "pol")


def artifact(root, stem, stamp):
    p = root / "records" / (stem + ".npz")
    h = read(p.with_suffix(".json"), stamp)
    require(
        len(stamp) == 64 and h["arrays"] == digest(p) and h["protocol"] == geometry.PROTOCOL,
        "Wrong predictions or design",
    )
    with np.load(p, allow_pickle=False) as a:
        return h, dict(a)


def external(root, contacts):
    doc, rows, ids = reference.roster(root, contacts, "confirm")
    before, a = artifact(root, "baseline-confirm", BASE)
    byte, b = artifact(root, "byteff", BYTEFF)
    plan, official = artifact(root, "official-input", byte["plan"])
    h = read(root / "records/active-official.meta.json", byte["metadata"])
    require(
        before["protocol"] == byte["protocol"] == plan["protocol"] == geometry.PROTOCOL
        and before["source"] == panel.DESIGN == plan["design"]
        and before["initial"] == geometry.BASE
        and h["catalog"] == plan["catalog"] == digest(root / "records/active.json")
        and h["records"] == digest(root / "records/active-official.json")
        and before["indices"] == [i for i, _ in rows]
        and before["pairs"] == [r["pair"] for _, r in rows]
        and not any(byte["missing"].values())
        and byte["graphs"] == len(ids) == 128
        and byte["controls"] == 8
        and byte["pairs"] == 384
        and plan["baseline"] == BASE
        and b["terms"].shape == (384, 3, 5)
        and before["program"] == digest(Path(reference.__file__)),
        "Wrong panel, template coverage or solver",
    )
    names = np.array([[r["left"], r["right"]] for _, r in rows])
    for item in (b, official):
        np.testing.assert_array_equal(item["keys"], before["keys"])
        np.testing.assert_array_equal(item["names"], names)
    for j, (_, r) in enumerate(rows):
        np.testing.assert_array_equal(official[f"x{j}"], panel.cartesian(doc, r, True))
        np.testing.assert_array_equal(b["nearest"][j], [v["nearest"] for v in r["poses"]])
    np.testing.assert_allclose(b["terms"].sum(-1), b["pol"], atol=1e-3, rtol=0)
    require(
        all(np.isfinite(b[k]).all() for k in ("ff", "pol", "f_ff", "f_pol")),
        "Invalid official data",
    )
    return before, a, b


def native(root, version, token, batch, meta):
    errors = reference.native(root, "confirm", version, token, batch, meta, BRANCHES[version])
    path = root / "records" / ("confirm-" + version + ".npz")
    with np.load(path, allow_pickle=False) as f:
        values = {p + k: f[p + k] for k in BRANCHES[version] for p in ("", "f_")}
    return values, errors


def training(root, stamp):
    manifest = read(root / "release/manifest.json", stamp)
    proof = read(root / "results/replay.json", manifest["replay"])
    require(
        stamp == geometry.selection.READOUTS["65A"]
        and proof["choice"] == manifest["choice"] == replay.winners(proof["scores"])
        and proof["eligible"] == replay.gates(proof["choice"], proof["scores"])
        and proof["program"] == digest(Path(replay.__file__))
        and digest(root / "results/development.npz") == proof["arrays"]
        and proof["base"] == geometry.BASE
        and proof["protocol"] == geometry.PROTOCOL
        and manifest["freeze"] == digest(root / "evidence/freeze.md"),
        "Unsealed model",
    )
    return manifest, proof


def lock(root, contacts, weights, stamp, prior, current):
    meta, old, byte = external(root, contacts)
    manifest, proof = training(root, stamp)
    matrices = {k: freeze.recover(root, k, stamp)[0] for k in manifest["choice"]}
    prediction, report = reference.evaluate(root, contacts, weights, "confirm", matrices)
    for key in (
        "keys",
        "indices",
        "pairs",
        "graphs",
        "protocol",
        "source",
        "weights",
        "initial",
        "split",
    ):
        require(meta[key] == report[key], "Changed graph encoder or ordering")
    for key in ("cp", "pol", "cp_force", "pol_force"):
        np.testing.assert_array_equal(old[key], prediction[key])
    base, errors0 = native(root, "60A", prior, old, meta)
    fresh, errors1 = native(root, "65A", current, prediction, report)
    arrays = dict(**base, **fresh)
    for name in kernel.ARMS[:2]:
        arrays[name] = prediction[name].reshape(-1, 3)
        arrays["f_" + name] = prediction["f_" + name].reshape(-1, 3, 3)
    arrays.update(
        {k: byte[k] for k in ("ff", "pol", "f_ff", "f_pol", "terms", "keys", "names", "nearest")}
    )
    for k in MODELS:
        for p, shape in (("", (384, 3)), ("f_", (384, 3, 3))):
            y = arrays[p + k]
            require(y.shape == shape and np.isfinite(y).all(), "Unmatched predictions")
    out = root / "evaluation/predictions.npz"
    out.parent.mkdir(exist_ok=True)
    if out.exists() or (root / "evaluation/results.json").exists():
        raise FileExistsError(out)
    np.savez(out, **arrays)
    print(
        save(
            out.with_suffix(".json"),
            dict(
                plan=APPROVAL,
                protocol=geometry.PROTOCOL,
                models=MODELS,
                design=panel.DESIGN,
                prior=prior,
                current=current,
                baseline=BASE,
                byteff=BYTEFF,
                program=digest(Path(__file__)),
                formulas=digest(Path(reference.__file__)),
                release=stamp,
                freeze=manifest["freeze"],
                matrices=manifest["tables"],
                eligible=proof["eligible"],
                selection=manifest["choice"],
                training=proof["sources"],
                indices=meta["indices"],
                pairs=meta["pairs"],
                keys=meta["keys"],
                native=errors0 | errors1,
                arrays=digest(out),
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "contacts", "weights"):
        p.add_argument(key, type=Path)
    for key in ("stamp", "prior", "current"):
        p.add_argument(key)
    lock(**vars(p.parse_args()))
