"""Join the signed training/validation data and verify 60A at step zero.

The old R1 reference comes from the sealed graph replay. The additional
development predictions are measured with stock LAMMPS through MolPy.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from fixed_fit.contract import require
from generalization import channels
from generalization.geometry import pull
from medium_contacts import ledger
from medium_fit import geometry, kernel, training
from nonbonded.identity import digest, read, save

GEOMETRY = "0a84684ae5b945de4de70fad798be843c997250e479043c5149a982fb4ed45a2"


def arrays(root, contacts, previous):
    old, base = pull(previous / "cache", "fitting", geometry.PARENT)
    new, extra = pull(root / "cache", "geometry", GEOMETRY)
    doc, rows = geometry.inputs(root, contacts)
    require(
        new["indices"] == [i for i, _ in rows]
        and new["records"] == [r["pair"] for _, r in rows]
        and new["code"] == digest(Path(geometry.__file__))
        and new["initial"] == geometry.BASE
        and new["source"] == ledger.GEOMETRY
        and old["rank"] == 2
        and old["schema"] == "30A",
        "Warm-start geometry mismatch",
    )
    records = old["records"] + new["records"]
    require(len(records) == len(set(records)) == 9604, "Repeated dimer")
    return base, extra, records, doc


def assemble(a, b, e, force):
    """Translate local atom, partner and dimer offsets without changing row order."""
    n0 = len(a["features"])
    new = dict(
        b,
        l=b["l"] + n0,
        u=b["u"] + n0,
        pair=b["pair"] + 6852,
        original=b["original"] + 5120,
        lookup=b["lookup"] + channels.NC * len(a["kind"]),
    )
    new.update(
        domain=np.ones(len(e), bool),
        has_force=np.ones(len(e), bool),
        sapt=np.zeros(len(e), bool),
        dispersion=np.zeros(len(e)),
        y=e,
        force=force,
    )
    require(
        e.shape == (8256,) and force.shape == (8256, 3) and len(b["r"]) == 1701363,
        "Unexpected reference count",
    )
    fit = 8532
    scale = np.where(b["dev"], 1.0, fit / 2432)
    # Preserve the original within-DES balancing and all legacy per-pair weights.
    full = {k: np.concatenate((a[k], new[k])) for k in new if k != "start"}
    full.update(
        start=b["start"],
        limits=a["limits"],
        widths=a["widths"],
        organic=a["organic"],
        scale=np.r_[a["scale"] * (fit / 6100), scale],
        medium=np.arange(len(full["n"])) >= len(a["n"]),
    )
    require(
        set(full) == set(a) | {"medium"}
        and len(full["n"]) == 235138
        and all(np.isfinite(x).all() for x in full.values()),
        "Incomplete data merge",
    )
    for k in ("l", "u"):
        require(
            np.array_equal(full["lookup"][full[k][len(a[k]) :]], new["lookup"][b[k]]),
            "Changed feature offsets",
        )
    return full


def labels(contacts, stamp, fit, dev):
    plan = read(contacts / "evidence/plan.json", stamp)
    expected = dict(geometry.PARTS, confirm=384)
    require(
        plan["counts"] == expected
        and plan["design"] == ledger.DESIGN
        and plan["program"]["ledger"] == digest(Path(ledger.__file__)),
        "Different label definition",
    )
    parts = [ledger.load(contacts, k, h, stamp) for k, h in (("fit", fit), ("dev", dev))]
    ids, values, force = (np.concatenate(v) for v in zip(*parts, strict=True))
    return ids, values.reshape(-1), force.reshape(-1, 3)


def expected(root, previous, receipt, d, records):
    release = read(previous / "release/manifest.json", geometry.BASE)
    meta = read(previous / "results/replay.json", release["replay"])
    src = previous / "results/development.npz"
    p = read(root / "records/dev-60A.json", receipt)
    f = root / "records/dev-60A.npz"
    sign = p["signature"]
    require(
        digest(src) == meta["arrays"]
        and digest(f) == p["arrays"]
        and sign["weights"] == geometry.BASE
        and sign["protocol"] == geometry.PROTOCOL
        and sign["design"] == ledger.DESIGN
        and sign["split"] == "dev"
        and p["cases"] == 640
        and p["frames"] == 1920,
        "Invalid graph replay or native outputs",
    )
    dev = d["dev"]
    ids = d["pair"][dev]
    out = {}
    with np.load(src, allow_pickle=False) as a, np.load(f, allow_pickle=False) as b:
        require(
            meta["records"] + b["pairs"].tolist() == [records[i] for i in np.unique(ids)],
            "Unmatched order",
        )
        for k in ("y", "force", "domain"):
            np.testing.assert_array_equal(a[k], d[k][dev][:22760])
        for mode in kernel.MODES:
            control = release["choice"][mode]
            name = "p60r2" if mode == "mutual" else "s60r2"
            out[mode] = np.concatenate((a[control], b[name].reshape(-1)))
            out["f_" + mode] = np.concatenate((a["f_" + control], b["f_" + name].reshape(-1, 3)))
    return out


def verify_mass(data, cap):
    plans, capacity = data.plan(cap)
    weights = np.zeros((2, 8))
    for ids in plans["fit"]:
        p = data.pack(ids, capacity, steps=len(plans["fit"]))
        e, f = kernel.masses(p[2], data.fixed[7])
        weights[0] += e.sum(0).cpu().numpy()
        weights[1] += f.sum(0).cpu().numpy()
    got = weights / len(plans["fit"])
    np.testing.assert_allclose(got, 1.0, rtol=0, atol=1e-12)
    return got.tolist()


def initial(d, ref):
    runner = training.Samples.__new__(training.Samples)
    runner.prepare(d, "cpu")
    plans, capacity = runner.plan(kernel.CAPS[0])
    output = runner.valid_output(
        runner.batchset(plans, capacity, "dev"),
        kernel.predict,
        torch.zeros(kernel.SHAPE, dtype=torch.float64),
    )
    idx = runner.dev
    errors = {}
    controls = []
    for j, mode in enumerate(kernel.MODES):
        for k in range(j + 2, len(kernel.ARMS), 2):
            np.testing.assert_array_equal(output[:, k], output[:, j])
        diff = output[:, j, 0] + d["y"][idx] - ref[mode]
        force = output[:, j, 2:] + d["force"][idx] - ref["f_" + mode]

        def maximum(s):
            return [float(abs(diff[s]).max()), float(abs(force[s]).max())]

        old, new = maximum(slice(None, 22760)), maximum(slice(22760, None))
        if max(old) > 1e-8 or new[0] > 1e-5 or new[1] > 1e-4:
            raise ValueError(("60A start differs", mode, old, new))
        errors[mode] = dict(graph=old, native=new)
        controls.append(training.scores(d, idx, output[:, j]))
    d["initial"] = np.stack(controls)
    stats = runner.validation(output, None)
    np.testing.assert_allclose([s["score"] for s in stats.values()], 1.0, atol=1e-12, rtol=0)
    return dict(errors=errors, units=verify_mass(runner, kernel.CAPS[1]), metrics=stats)


def stage(root, previous, contacts, stamp, fit, dev, native):
    torch.set_num_threads(1)
    a, b, records, doc = arrays(root, contacts, previous)
    ids, e, f = labels(contacts, stamp, fit, dev)
    np.testing.assert_array_equal(b["original"], np.repeat(ids, 3))
    require([doc["records"][i]["pair"] for i in ids] == records[6852:], "Incorrect label alignment")
    d = assemble(a, b, e, f)
    before = expected(root, previous, native, d, records)
    controls = initial(d, before)
    print("Step zero", controls["errors"], controls["metrics"]["control_mutual"], flush=True)
    out = root / "cache/fitting.npz"
    if out.exists():
        raise FileExistsError(out)
    np.savez(out, **d)
    print(
        save(
            out.with_suffix(".json"),
            dict(
                schema=kernel.NAME,
                protocol=geometry.PROTOCOL,
                source=digest(Path(__file__)),
                arrays=digest(out),
                geometry=GEOMETRY,
                prior=geometry.PARENT,
                initial=geometry.BASE,
                reference=stamp,
                native=native,
                labels=dict(fit=fit, dev=dev),
                controls=controls,
                records=records,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "previous", "contacts"):
        p.add_argument(k, type=Path)
    for k in ("stamp", "fit", "dev", "native"):
        p.add_argument(k)
    stage(**vars(p.parse_args()))
