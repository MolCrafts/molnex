"""Use MolPy and stock LAMMPS for frozen water trimers and their constituent pairs."""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

import native_angle_release as engine
import native_short_range as reader
from field_response import common as c
from field_response.common import require
from local_readout import calibrate, design
from water_triples import geometry, static

MODELS = "aa1c474972a725e092c306ff4c9a8c523f536e34fdb7eecd08eab455555e01ca"
POSES = "789f0c553c5e642f51238d7d5fc83a39d68f41f23055863e6efa1ba84cb91b2f"
WRITER = "bc243d73cb2362f192cb4fe1487dffb163c04cdf61e39b5144b019e11e79cf7a"
ENGINE = "000dc56629cf1656141bb13d4a901a5ea02b6dc208c228117ebf80fc8a100910"
EXPORT = "bd4dddcf4211d5ceaa27178bdc8be38b27b8a57d979905df1f42159ce10a4b83"
DRIVER = "0926c24017bc5a6dde8f6dea4021061fc364cb40e050ba3e9492ca96e2f9369b"
READER = "87b5b0ea89dbb13661a2773e2852c2d550cadcca735f9b98a775028e298b6f1a"
PROBES = (0, 16, 32)


def signature(binary):
    require(
        c.digest(binary) == ENGINE
        and c.digest(engine.__file__) == DRIVER
        and c.digest(reader.__file__) == READER
        and c.digest(static.__file__) == WRITER
        and c.digest(static.export.__file__) == EXPORT,
        "Changed LAMMPS protocol",
    )
    return dict(
        engine=ENGINE,
        runner=DRIVER,
        reader=READER,
        static=WRITER,
        export=EXPORT,
        code=c.digest(__file__),
        models=MODELS,
        samples=POSES,
        plan=geometry.PLAN,
        template=calibrate.signature(),
        geometry=geometry.signature(),
        requests=static.SETTINGS,
        probes=list(PROBES),
    )


def rerun(binary, folder, stamp, row, arm, subset, template):
    src = folder / "input"
    dest = folder / "engine"
    pin = folder / "result.json"
    key = row["key"]
    tables, xyz = static.setup(row["xyz"], template, subset)
    refresh = not pin.exists()
    if refresh:
        require(not folder.exists(), ("Inspect unfinished case", folder))
        files, token = static.render(src, tables, xyz, key, arm, subset, MODELS)
        text, proof = engine.engine_case(binary, src, dest, files, 1)
    else:
        old = c.read(pin)
        require(old["protocol"] == stamp, "Mixed run versions")
        token = old["parameters"]
        files = old["files"]
        text = (dest / "log.lammps").read_text()
        proof = old["output"]
    params = c.read(src / "parameters.json", token)
    require(
        params
        == dict(
            settings=static.SETTINGS,
            molecules=tables,
            initial=xyz.tolist(),
            key=key,
            arm=arm,
            subset=subset,
            calls_per_step=0,
            readout=MODELS,
            files=files,
        )
        and text.startswith("LAMMPS (30 Sep 2026)")
        and "Total wall time:" in text
        and "run 0" in text
        and "Dangerous builds = 0" in text
        and "ERROR:" not in text
        and "WARNING:" not in text
        and set(files) == {"system.in", "system.data", "system.prm", "system.key"}
        and all(c.digest(src / k) == c.digest(dest / k) == v for k, v in files.items())
        and (src / "system.prm").read_text() == static.export.parameters(tables)
        and (src / "system.in").read_text() == static.export.program(static.SETTINGS, [])
        and c.digest(dest / "log.lammps") == proof["log"]
        and c.digest(dest / "frames.dump") == proof["dump"],
        "Unverified LAMMPS snapshot",
    )
    x, f, t = reader.frames(dest / "frames.dump", text, len(xyz), 0, True)
    np.testing.assert_allclose(x[0], xyz, atol=1e-10, rtol=0)
    checks = static.check(tables, xyz, difference=row["number"] in PROBES)
    energy = t[0, 7:9]
    e = max(
        float(np.max(abs(energy - checks["terms"]))), abs(float(t[0, 1] - sum(checks["terms"])))
    )
    force = float(np.max(abs(f[0] - checks["force"])))
    require(
        max(e, force) < 5e-5 and abs(t[0, 3]) < 1e-10 and abs(energy.sum() - t[0, 1]) < 1e-10,
        ("LAMMPS discrepancy", key, arm, subset, e, force),
    )
    data = dict(
        protocol=stamp,
        parameters=token,
        files=files,
        output=proof,
        terms=energy.tolist(),
        static=checks,
        errors=dict(energy=e, force=force),
    )
    if refresh:
        c.save(pin, data)
    else:
        require(old == data, "Modified replay")
    return data, c.digest(pin)


def run(root, parent, binary, work, approval):
    torch.set_num_threads(1)
    start = perf_counter()
    stamp = signature(binary)
    rows = geometry.load(root, POSES)
    models = calibrate.load(parent, MODELS)
    full = approval is not None
    out = root / "records" / ("native-full.json" if full else "native-probe.json")
    require(
        not out.exists()
        and not (root / "records/lock.json").exists()
        and not (root / "qm").exists(),
        "Predictions must precede the reference",
    )
    if full:
        probe = c.read(root / "records/native-probe.json", approval)
        require(
            probe["signature"] == stamp
            and probe["approval"] is None
            and set(probe["predictions"]) == {rows[i]["key"] for i in PROBES},
            "Missing fixed pilot",
        )
    cases = rows if full else [rows[i] for i in PROBES]
    work.mkdir(exist_ok=True, parents=True)
    entries = {}
    proofs = {}
    maxima = dict(energy=0.0, force=0.0, numerical=0.0, residual=0.0, permanent=0.0, leading=0.0)
    low = float("inf")
    for row in cases:
        key = row["key"]
        entries[key] = {}
        for arm in design.ARMS:
            parts = {}
            for k in static.SUBSETS:
                rel = f"{key}/{arm}/{k}"
                part, h = rerun(binary, work / rel, stamp, row, arm, k, models[arm])
                parts[k] = part
                proofs[rel] = h
                maxima["energy"] = max(maxima["energy"], part["errors"]["energy"])
                maxima["force"] = max(maxima["force"], part["errors"]["force"])
                fields = part["static"]
                low = min(low, fields["minimum"])
                maxima["numerical"] = max(maxima["numerical"], fields["difference"] or 0.0)
                maxima["residual"] = max(maxima["residual"], fields["residual"])
                if full and row["number"] in PROBES:
                    require(probe["proofs"][rel] == h, "Pilot altered")
            summary = static.cluster(parts)
            maxima["leading"] = max(maxima["leading"], summary["identity"])
            maxima["permanent"] = max(maxima["permanent"], abs(summary["permanent"]))
            entries[key][arm] = summary
        if full and row["number"] in PROBES:
            require(entries[key] == probe["predictions"][key], "Changed pilot")
        print(
            key,
            len(proofs),
            maxima["energy"],
            maxima["force"],
            round(perf_counter() - start, 1),
            flush=True,
        )
    require(
        len(proofs) == len(set(proofs.values())) == 20 * len(cases) and low > 0, "Invalid cases"
    )
    print(
        c.save(
            out,
            dict(
                signature=stamp,
                approval=approval,
                predictions=entries,
                proofs=proofs,
                minimum=low,
                maxima=maxima,
                steps=0,
                per_frame=0,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "parent", "binary", "work"):
        p.add_argument(name, type=Path)
    p.add_argument("--approval")
    run(**vars(p.parse_args()))
