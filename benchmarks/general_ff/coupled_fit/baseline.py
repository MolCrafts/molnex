"""Fixed 60A scores and counterfactual response when its static field changes.

All three development subsets use graph/pose-checked archives. The perturbation
is an off-line calculation only. It is not a matched MD table.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from coupled_fit import fields
from fixed_fit.contract import digest, read, require, save
from medium_contacts import ledger
from medium_fit import geometry, replay, training

REFERENCE = "f1496339ddc1009cae1f9926920619dcdd461c6e97456bcd9787fbb33974cecd"
PLAN = "59a9c7dcd1f33b28e3fb6a63d3c326d30e588723f89258eaf7d6021fb2ff1097"
DEV = "2f0ce1ec54ee7a334780c8dc66e4ccb9681896330ed1a64078be98f8f72d8256"
DIAGNOSTIC = "83b7037684d57fe9ac593490dd16e33e508a966492f0ceb72a0110abcf9680b7"
NATIVE = "0c9c4e4ce796c83812d6106eb570b1c317c29d50c06f300c157e51baeb292a07"


def artifact(folder, name, token):
    info = read(folder / (name + ".json"), token)
    path = folder / (name + ".npz")
    require(digest(path) == info["arrays"], "Changed arrays")
    with np.load(path, allow_pickle=False) as f:
        return info, dict(f)


def baseline(previous, large, contacts):
    release = read(previous / "release/manifest.json", geometry.BASE)
    oldinfo = read(previous / "results/replay.json", release["replay"])
    path = previous / "results/development.npz"
    require(
        digest(path) == oldinfo["arrays"] and len(oldinfo["records"]) == 752, "Changed legacy data"
    )
    with np.load(path, allow_pickle=False) as f:
        old = dict(f)
    ref, b = artifact(large / "records", "baseline-dev", REFERENCE)
    meta, native = artifact(large / "records", "dev-60A", NATIVE)
    index, y, f = ledger.load(contacts, "dev", DEV, PLAN)
    require(
        index == ref["indices"]
        and native["pairs"].tolist() == ref["pairs"]
        and ref["initial"] == geometry.BASE == meta["signature"]["weights"],
        "Different monomers or order",
    )
    b.update(
        group=np.repeat(np.arange(752, 1072), 3),
        domain=np.ones(960, bool),
        y=y.ravel(),
        force=f.reshape(-1, 3),
    )
    for name, prefix in (("static", "s60r2"), ("mutual", "p60r2")):
        arm = release["choice"][name]
        for k in ("", "f_"):
            old[k + name] = old[k + arm]
            np.testing.assert_allclose(
                native[k + prefix].reshape(b[k + name].shape),
                b[k + name],
                atol=1e-4 if k else 1e-5,
                rtol=0,
            )
    a = {k: np.concatenate([old[k], b[k]]) for k in b}
    a["medium"] = np.arange(len(a["group"])) >= 22760
    require(
        len(a["medium"]) == 23720 and len(np.unique(a["group"])) == 1072,
        "Missing development frames",
    )
    return a, oldinfo["records"] + ref["pairs"]


def shift(a, values, mode):
    new = dict(a)
    changed = mode + "_perturbed"
    for k, s in (("", ""), ("f_", "_force")):
        name = k + mode
        cp, pol = "cp" + s, "pol" + s
        delta = values[cp] - a[cp]
        response = values[pol] - a[pol] if mode == "mutual" else np.zeros_like(delta)
        new[k + changed] = a[name] + delta + response
    return new, changed


def effects(a, values):
    reports = {}
    for mode in ("static", "mutual"):
        new, changed = shift(a, values, mode)
        original = replay.summarize(a, mode)
        current = replay.summarize(new, changed)
        reports[mode] = dict(
            before=training.report(original, original), after=training.report(current, original)
        )
    mask = a["medium"]
    drift = {}
    for k in fields.FIELDS:
        values0 = values[k][mask] - a[k][mask]
        diff = abs(values0) if values0.ndim == 1 else np.linalg.norm(values0, axis=1)
        drift[k] = dict(all=float(diff.mean()), shells=diff.reshape(-1, 3).mean(0).tolist())
    return dict(controls=reports, medium=drift)


def measure(root, previous, large, contacts):
    require(digest(root / "evidence/training.md") == fields.SPEC, "Protocol changed")
    a, _ = baseline(previous, large, contacts)
    proof = read(root / "records/diagnostic.json", DIAGNOSTIC)
    p = root / "cache/diagnostic.npz"
    require(
        proof["arrays"] == digest(p)
        and proof["static"] == dict(approved=False, branch="31B")
        and proof["frames"] == 23720
        and proof["count"] == 1072
        and proof["program"] == digest(Path(fields.__file__)),
        "Different development perturbation",
    )
    with np.load(p, allow_pickle=False) as f:
        result = effects(a, dict(f))
    doc = dict(
        **result,
        static=DIAGNOSTIC,
        program=digest(Path(__file__)),
        base=geometry.BASE,
        reference=REFERENCE,
        native=NATIVE,
        dev=DEV,
        protocol=fields.SPEC,
    )
    print(result)
    print(save(root / "records/counterfactual.json", doc))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "previous", "large", "contacts"):
        p.add_argument(k, type=Path)
    measure(**vars(p.parse_args()))
