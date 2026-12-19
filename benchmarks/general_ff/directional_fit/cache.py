"""Join approved fit/dev quantum energies and verified P2 data, excluding external models."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from angle_native import triplet
from angular_profile import samples
from directional_fit import kernel, native, training
from fixed_fit.contract import digest, read, require, save
from fixed_fit.solver import initial

FIRST = "38f5429cb0579732eca7c07493d0dc8879b7b7b3230acc26e046520d3855ceb9"
NATIVE_TEST = "82fb01b52182254ee16337c025a84b784ec85267aa9b29cedf07c77d6e49d08d"


def labels(root, token):
    report = read(root / "evidence/complete.json", token)
    data = read(root / "records/development.json", report["development"])
    require(
        len(data) == 48
        and set(d["role"] for d in data.values()) == {"fit", "dev"}
        and report["manifest"] == digest(root / "reference/manifest.json")
        and report["source"] == digest(root / "records/design.json")
        and report["stats"]["nonpositive_gaps"] == 0
        and report["stats"]["max_error"] < 1e-7,
        "Invalid reference inspection",
    )
    return data


def inputs(root, profile, base, previous, pilot):
    native.validate_morse()
    trial = read(pilot / "index.json", NATIVE_TEST)
    baseline = read(previous / "index.json", native.BASE)
    require(
        trial["passed"]
        and trial["base"] == native.BASE
        and trial["source"]["readout"] == digest(Path(native.__file__))
        and baseline["source"] == trial["source"]["base"]
        and kernel.ARMS == native.NAMES
        and (trial["protocol"] == native.PROTOCOL == digest(root / "evidence/training.md")),
        "Different readout or unverified inputs",
    )
    _, rows = samples.join(profile, base)
    charges = {}
    records = []
    cases = set()
    for row in rows:
        key = row["key"]
        ref = baseline["records"][key]
        src = previous / key / "p2"
        plan, q, d = native.load_source(src, row, ref)
        for field, c in zip(("left", "right"), q, strict=True):
            require(abs(charges.setdefault(row[field], c) - c) < 1e-12, "Charge depends on partner")
        xyz = triplet.check(row, row["triplet"])
        np.testing.assert_allclose(xyz, d["x"][:, row["triplet"]], rtol=0, atol=1e-10)
        if row["pilot"]:
            require(row["role"] == "fit", "Invalid pilot split")
            for arm in kernel.ARMS:
                name = key + "-" + arm
                cases.add(name)
                p = trial["records"][name]
                require(
                    p["frames"] == 30
                    and not p["graph_calls"]
                    and max(p["maximum"].values()) < 1e-5
                    and digest(pilot / name / "observed.npz") == p["arrays"]
                    and all(
                        p["inputs"][k] == v for k, v in plan["files"].items() if k != "system.in"
                    ),
                    "Different native test case",
                )
        records.append(
            dict(
                xyz=xyz,
                q=q,
                element=native.ELEMENTS.index(row["element"]),
                family=row["family"],
                fit=row["role"] == "fit",
                pilot=row["pilot"],
                n=len(row["z"]),
                p2=d["energy"],
            )
        )
    require(cases == set(trial["records"]) and len(charges) == 16, "Partial coverage")
    return rows, {k: np.array([r[k] for r in records]) for k in records[0]}


def combined(rows, original, added):
    y = []
    for r in rows:
        key = r["key"]
        item = []
        for book, n in ((original, 10), (added, 20)):
            line = book[key]
            require(
                line["identity"] == r["identity"]
                and line["role"] == r["role"]
                and len(line["values"]) == n
                and r["role"] in ("fit", "dev"),
                "Mislabeled pair",
            )
            item.extend(line["values"])
        y.append(item)
    out = np.array(y, dtype=float)
    require(out.shape == (48, 30) and np.isfinite(out).all(), "Incomplete reference")
    return out


def whole(arr):
    data = training.Samples.__new__(training.Samples)
    data.prepare(arr, "cpu")
    w = initial(kernel, "cpu")[0]
    w.copy_(torch.as_tensor(np.stack([native.probe(k) for k in kernel.ARMS], axis=1)))
    reference = kernel.objective(w, data.fixed, data.pack(data.fit, (1024, 32)))[1]
    grad = torch.func.grad(kernel.objective, has_aux=True)
    g0, _ = grad(w, data.fixed, data.pack(data.fit, (1024, 32)))
    checks = {}
    for cap in kernel.CAPS:
        plans, c = data.plan(cap)
        terms = [grad(w, data.fixed, p) for p in data.batchset(plans, c, "fit")]
        ge, loss = (torch.stack(x).mean(0) for x in zip(*terms, strict=True))
        gap = max(float((loss - reference).abs().max()), float((ge - g0).abs().max()))
        require(gap < 1e-10, "Batch-size dependent objective")
        checks[str(cap)] = gap
    return checks


def build(root, profile, base, previous, pilot, token):
    rows, arr = inputs(root, profile, base, previous, pilot)
    arr["qm"] = combined(rows, labels(base, FIRST), labels(profile, token))
    checks = whole(arr)
    path = root / "cache/fitting.npz"
    if path.exists() or path.with_suffix(".json").exists():
        raise FileExistsError(path)
    np.savez(path, **arr)
    h = save(
        path.with_suffix(".json"),
        dict(
            schema=kernel.NAME,
            ids=[r["key"] for r in rows],
            protocol=native.PROTOCOL,
            source=digest(Path(__file__)),
            first=FIRST,
            added=token,
            unaltered=native.BASE,
            precheck=NATIVE_TEST,
            agreement=checks,
            arrays=digest(path),
        ),
    )
    print(checks, flush=True)
    print(h, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "profile", "base", "previous", "pilot"):
        p.add_argument(k, type=Path)
    p.add_argument("token")
    torch.set_num_threads(1)
    build(**vars(p.parse_args()))
