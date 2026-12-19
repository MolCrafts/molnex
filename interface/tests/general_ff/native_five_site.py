"""Validate the five-site rigid polarization table with original LAMMPS and MolPy."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

import native_water_triples as base
from field_response import common as c
from field_response.common import require
from offsite_response import fit, operator, static
from water_triples import registry as reg
from water_triples.static import cluster

PARAMS = "2f41d79025db08aa1401cc0fc4e155a5f163d2683f9ce36e48b02dc31c536ac5"
LOCK = "b71b1e0beaa76f630fb791219a438d3110fe734633915b9fb18209eb293c4552"


def snapshot(binary, path, signature, row, model, template, subset, prior):
    src = path / "input"
    dest = path / "engine"
    key = row["key"]
    tables, xyz = static.setup(row["xyz"], template, subset)
    pilot = row["number"] in base.PROBES
    if prior is None:
        require(not path.exists(), "Check unfinished snapshot")
        files, h = static.render(src, tables, xyz, key, model, subset, PARAMS)
        text, proof = base.engine.engine_case(binary, src, dest, files, 1)
    else:
        entry = c.read(path / "result.json", prior)
        require(pilot and entry["protocol"] == signature, "Missing pilot record")
        files, h, proof = entry["files"], entry["parameters"], entry["output"]
        text = (dest / "log.lammps").read_text()
    require(
        c.read(src / "parameters.json", h)
        == dict(
            settings=static.SETTINGS,
            molecules=tables,
            initial=xyz.tolist(),
            key=key,
            arm=model,
            subset=subset,
            readout=PARAMS,
            calls_per_step=0,
            files=files,
        )
        and text.startswith("LAMMPS (30 Sep 2026)")
        and "Total wall time:" in text
        and "run 0" in text
        and "WARNING:" not in text
        and "ERROR:" not in text
        and "Dangerous builds = 0" in text
        and set(files) == {"system.in", "system.data", "system.prm", "system.key"}
        and all(c.digest(src / k) == c.digest(dest / k) == v for k, v in files.items())
        and (src / "system.prm").read_text() == static.native(tables, xyz)[1]
        and (src / "system.in").read_text() == static.export.program(static.SETTINGS, [])
        and c.digest(dest / "log.lammps") == proof["log"]
        and c.digest(dest / "frames.dump") == proof["dump"],
        "Unverified native cluster",
    )
    x, f, t = base.reader.frames(dest / "frames.dump", text, len(xyz), 0, True)
    np.testing.assert_allclose(x[0], xyz, rtol=0, atol=1e-10)
    check = static.check(tables, xyz, difference=pilot)
    energies = t[0, 7:9]
    e = max(
        float(np.max(abs(energies - check["terms"]))), abs(float(t[0, 1] - sum(check["terms"])))
    )
    force = float(np.max(abs(f[0] - check["force"])))
    require(
        e < 1.0e-5
        and force < 1.0e-4
        and abs(t[0, 3]) < 1e-10
        and abs(sum(energies) - t[0, 1]) < 1e-10,
        ("LAMMPS discrepancy", key, model, subset, e, force),
    )
    data = dict(
        protocol=signature,
        parameters=h,
        files=files,
        output=proof,
        terms=energies.tolist(),
        static=check,
        errors=dict(energy=e, force=force),
    )
    if prior is None:
        prior = c.save(path / "result.json", data)
    else:
        require(data == entry, "Changed pilot data")
    return data, prior


def run(root, parent, binary, work, approval):
    torch.set_num_threads(1)
    rows = reg.locked(parent, LOCK)
    models = {"virtual": fit.load(root, PARAMS)["template"]}
    require(
        c.digest(base.__file__) == reg.DRIVER
        and c.digest(root / "evidence/spec.md") == operator.SPEC
        and not (root / "records/lock.json").exists(),
        "Changed historical reference definition",
    )
    stamp = dict(
        plan=operator.SPEC,
        static=c.digest(static.__file__),
        params=PARAMS,
        source=LOCK,
        original=base.signature(binary),
        program=c.digest(__file__),
    )
    full = approval is not None
    out = root / "records" / ("native-full.json" if full else "native-probe.json")
    old = {}
    if full:
        record = c.read(root / "records/native-probe.json", approval)
        require(
            record["signature"] == stamp
            and record["approval"] is None
            and set(record["predictions"]) == {rows[i]["key"] for i in base.PROBES},
            "Unrecognized pilot",
        )
        old = record["proofs"]
    else:
        rows = [rows[i] for i in base.PROBES]
    proof = {}
    predictions = {}
    errors = dict(energy=0.0, force=0.0, numerical=0.0, residual=0.0, permanent=0.0, leading=0.0)
    low = float("inf")
    for row in rows:
        key = row["key"]
        predictions[key] = {}
        for name, table in models.items():
            blocks = {}
            for sub in static.SUBSETS:
                rel = f"{key}/{name}/{sub}"
                item, proof[rel] = snapshot(
                    binary, work / rel, stamp, row, name, table, sub, old.get(rel)
                )
                blocks[sub] = item
                low = min(low, item["static"]["minimum"])
                for k, e in item["errors"].items():
                    errors[k] = max(errors[k], e)
                errors["numerical"] = max(errors["numerical"], item["static"]["difference"] or 0.0)
                errors["residual"] = max(errors["residual"], item["static"]["residual"])
            z = cluster(blocks)
            errors["permanent"] = max(errors["permanent"], abs(z["permanent"]))
            errors["leading"] = max(errors["leading"], z["identity"])
            predictions[key][name] = z
        if full and row["number"] in base.PROBES:
            require(predictions[key] == record["predictions"][key], "Changed five-site pilot")
        print(key, len(proof), errors["energy"], errors["force"], flush=True)
    require(
        len(proof) == len(set(proof.values())) == len(rows) * 4
        and low > 0
        and max(errors.values()) < 5e-5,
        "Incomplete runs",
    )
    print(
        c.save(
            out,
            dict(
                signature=stamp,
                approval=approval,
                predictions=predictions,
                proofs=proof,
                minimum=low,
                maxima=errors,
                steps=0,
                per_frame=0,
            ),
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "parent", "binary", "work"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--approval")
    run(**vars(parser.parse_args()))
