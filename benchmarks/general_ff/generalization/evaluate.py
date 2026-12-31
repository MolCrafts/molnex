"""Assemble two independent 27 evaluations, with force and cloud controls only on the DFT panel."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from cloud_fit import diagnostics
from cloud_fit import freeze as cloud
from cross_domain import freeze as context
from generalization import freeze, panels, readouts, references
from generalization.contacts import R1
from nonbonded import sealed
from nonbonded.identity import digest, read, save
from rigid_force import freeze as force
from rigid_force import load as gradients
from rigid_force import radial


def sealed_runs(root, name, forces, physical):
    runs = {"27A": (root, freeze.OUT)}
    if name == "organic":
        if not forces or not physical:
            raise ValueError("Need both frozen secondary studies")
        runs.update({"30A": (forces, force.OUT), "31B": (physical, cloud.OUT)})
    elif forces is not None or physical is not None:
        raise ValueError("Only 27 on the predeclared SHEF panel")
    return panels.locks(name, runs)


def official(root, name, releases, signature):
    dst = root / "evaluation" / (name + "-official.npz")
    meta = read(dst.with_suffix(".json"), signature)
    paths = Path(__file__).resolve().parent
    if (
        meta["arrays"] != digest(dst)
        or meta["releases"] != releases
        or meta["name"] != name
        or meta["input"] != panels.OFFICIAL
        or meta["program"] != digest(paths / "external.py")
        or meta["roster"] != digest(Path(panels.__file__))
        or meta["external"] != digest(paths.parent / "rigid_force/upstream.py")
        or (meta["pairs"], meta["frames"]) != panels.SIZES[name]
    ):
        raise ValueError("Missing official outputs")
    with np.load(dst, allow_pickle=False) as f:
        arrays = dict(f)
    for tag in ("pol", "ff"):
        arrays["f_" + tag] = np.column_stack([arrays.pop(tag + "_" + letter) for letter in "xyz"])
    arrays["pol"] = arrays.pop("pol_total")
    arrays["ff"] = arrays.pop("ff_total")
    return arrays


def targets(a, desc):
    if a.name == "shef":
        return panels.sheffield(a.shef, desc), dict(csv=panels.shef.LABELS, roster=panels.SHEF)
    base = read(a.root / "release/manifest.json", freeze.OUT)
    history = read(a.root / "results/replay.json", base["replay"])
    inputs = read(a.root / "cache/fitting.json", history["sources"]["data"])
    status = read(a.root / "qm/manifest.json", inputs["qm"])
    part = status["partitions"]["confirm"]
    ref = references.extract(a.root, "confirm", part)
    check = gradients.load(a.forces, a.root, "confirm", a.derivatives)
    if check["qm"] != inputs["qm"] or check["pairs"] != 512 or len(ref["original"]) != 1536:
        raise ValueError("Wrong level or incomplete label set")
    np.testing.assert_array_equal(ref["original"], check["original"])
    np.testing.assert_array_equal(ref["original"], np.repeat([k["index"] for k in desc], 3))
    ref["force"] = check["force"]
    return ref, dict(
        qm=inputs["qm"],
        partition=part,
        gradients=a.derivatives,
        maxima=check["maxima"],
        roster=panels.POSES,
        plan=check["plan"],
        retries=int(ref["retries"].sum()),
        cycles=int(ref["cycles"].max()),
        reciprocity=float(ref["reciprocity"].max()),
    )


def measure(a):
    stamps = sealed_runs(a.root, a.name, a.forces, a.physical)
    other = official(a.root, a.name, stamps, a.external)
    organic = a.name == "organic"
    keys = readouts.NAMES + (readouts.EXTRA if organic else ())
    memo = readouts.tablebook(a.production, a.des, a.context, a.root, a.forces, a.physical)
    catalog = read(a.root / "records/r1.json", R1)["tables"]
    rows, desc = [], []
    maximum = 0.0
    for j, (g, x) in enumerate(panels.groups(a.root, a.des, a.name, stamps)):
        a1, b1 = [memo.get(catalog[g[k]]) for k in ("left", "right")]
        entry, err = readouts.predict(a1, b1, x, keys, verify=j % 32 == 0)
        maximum = max(err, maximum)
        entry.update(
            pid=np.full(len(x), j), pair=np.full(len(x), g["pair"]), pose=np.arange(len(x))
        )
        if organic:
            es = diagnostics.combine(a1[0], b1[0], x)
            np.testing.assert_allclose(
                es[:, [0, 1, 4]],
                np.column_stack([entry[k] for k in ("mono", "point", "cp")]),
                atol=1.0e-9,
                rtol=1.0e-12,
            )
            for pos, k in [(2, "shells"), (3, "valence"), (5, "effective_cloud")]:
                entry[k] = es[:, pos]
            np.testing.assert_allclose(
                entry["nearest"], [p["nearest"] for p in g["poses"]], atol=1e-10, rtol=0.0
            )
        rows.append(entry)
        desc.append({k: v for k, v in g.items() if k != "poses"})
    outputs = {k: np.concatenate([q[k] for q in rows]) for k in rows[0]}
    for k in ("pid", "pair"):
        np.testing.assert_array_equal(outputs[k], other.pop(k))
    np.testing.assert_allclose(outputs["nearest"], other.pop("nearest"), atol=1.0e-11, rtol=0)
    y, label = targets(a, desc)
    if set(outputs) & set(other) or set(outputs) & set(y) or set(y) & set(other):
        raise ValueError("Duplicated field")
    data = {**outputs, **other, **y}
    active = np.isfinite(data["pol"])
    pol_keys = {"pol", "f_pol", "pol_q", "ELEC", "PAULI", "POLARIZATION", "DISP", "CHARGE_TRANSFER"}
    for k, v in data.items():
        if len(v) != len(active):
            raise ValueError("Length")
        if k == "pair":
            continue
        valid = np.broadcast_to(
            (active if k in pol_keys else np.ones_like(active))[:, None],
            v.reshape(len(active), -1).shape,
        )
        if not np.array_equal(np.isfinite(v.reshape(len(active), -1)), valid):
            raise ValueError("Missing " + k)
    path = a.root / "evaluation" / (a.name + ".npz")
    np.savez(path, **data)
    checks = dict(
        graphs=len(memo.memo),
        encoder=memo.worst,
        differentiation=maximum,
        residual=float(outputs["solve"].max()),
        pivot=float(outputs["pivot"].min()),
    )
    meta = dict(
        versions={"25": sealed.OUT, "26A": context.OUT, **stamps},
        input=R1,
        official=a.external,
        label=label,
        program=digest(Path(__file__)),
        readouts=digest(Path(readouts.__file__)),
        radial=digest(Path(radial.__file__)),
        roster=digest(Path(panels.__file__)),
        checks=checks,
        records=desc,
        arrays=digest(path),
        methods=keys,
        name=a.name,
    )
    print(a.name, checks, label, int(active.sum()), save(path.with_suffix(".json"), meta))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "des", "context", "production"):
        p.add_argument(k, type=Path)
    p.add_argument("name", choices=tuple(panels.SIZES))
    p.add_argument("external")
    for k in ("forces", "physical", "shef"):
        p.add_argument("--" + k, type=Path)
    p.add_argument("--derivatives")
    torch.set_num_threads(1)
    measure(p.parse_args())
