"""Native zero-step runs for a fixed trimer collection and a fixed set of graph tables."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

import native_water_triples as base
from field_response import common as c
from field_response.common import require
from liquid_triples import protocol as p
from response_transfer import decompose as d
from water_triples import static

GEOMETRY = "1c3a048beede51f4f31596b8c470747443d3a9a60f3a1c41450316f6aeb9d1ed"


def snapshot(binary, path, signature, row, model, template, subset, prior):
    src = path / "input"
    dest = path / "engine"
    key = row["key"]
    tables, xyz = static.setup(row["xyz"], template, subset)
    pilot = row["number"] in p.PROBES
    if prior is None and (path / "result.json").exists():
        prior = c.digest(path / "result.json")
    if prior is None:
        require(not path.exists(), "Check unfinished snapshot")
        files, h = static.render(src, tables, xyz, key, model, subset, signature["params"])
        text, proof = base.engine.engine_case(binary, src, dest, files, 1)
    else:
        entry = c.read(path / "result.json", prior)
        require(entry["protocol"] == signature, "Missing pilot record")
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
            readout=signature["params"],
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
        and (src / "system.prm").read_text() == static.export.parameters(tables)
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
        max(e, force) < 5e-5 and abs(t[0, 3]) < 1e-10 and abs(sum(energies) - t[0, 1]) < 1e-10,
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


def fields(row, template):
    """Return i<-j, sorted lexicographically over the six ordered pairs."""
    tables, x = static.setup(row["xyz"], template, "abc")
    _, details = static.operator(tables, torch.as_tensor(x[None], dtype=torch.float64))
    _, external, _, mu, theta, alpha, q = [v.detach().numpy() for v in details]
    frame = d.Frame(x, np.repeat(np.arange(3), 3), q, mu[0], theta[0], np.zeros((9, 9), bool))
    out = {}
    for label, radii in (("U", None), ("T", alpha * (d.THOLE / template["thole"]))):
        block = d.source(frame, radii).reshape(3, 3, 3, 3, 3).sum(3)
        if label == "T":
            check = np.sum(block * (1.0 - np.eye(3))[:, None, :, None], axis=2)
            np.testing.assert_allclose(check.ravel(), external[0], atol=1e-11, rtol=0.0)
        out[label] = [block[i, :, j].tolist() for i in range(3) for j in range(3) if i != j]
    return out


def run(root, models, binary, work, source, approval):
    torch.set_num_threads(1)
    rows = p.load(root, GEOMETRY)
    tables = c.read(models / "records/table.json", p.MODELS)["templates"]
    require(
        c.digest(base.__file__) == p.r.DRIVER
        and set(tables) == set(p.ARMS)
        and not (root / "records/lock.json").exists(),
        "Invalid native setup",
    )
    check = base.signature(binary)
    stamp = dict(
        spec=p.SPEC,
        geometry=GEOMETRY,
        params=p.MODELS,
        program=c.digest(__file__),
        contract=c.digest(p.__file__),
        field=c.digest(d.__file__),
        native={
            k: check[k]
            for k in ("engine", "runner", "reader", "static", "export", "code", "requests")
        },
        probes=list(p.PROBES),
    )
    out = root / f"records/native-{source}.json"
    require(not out.exists(), "Would overwrite a signed result")
    old = {}
    if source == "probe":
        require(approval is None, "Probe must run first")
        rows = [rows[i] for i in p.PROBES]
    else:
        require(approval is not None, "Missing native preflight")
        record = c.read(root / "records/native-probe.json", approval)
        require(
            record["signature"] == stamp
            and record["approval"] is None
            and set(record["predictions"]) == {rows[i]["key"] for i in p.PROBES},
            "Invalid preflight",
        )
        rows = [z for z in rows if z["source"] == source]
        old = record["proofs"]
    proof = {}
    predictions = {}
    errors = dict(energy=0.0, force=0.0, numerical=0.0, residual=0.0, permanent=0.0, leading=0.0)
    low = float("inf")
    for row in rows:
        key = row["key"]
        predictions[key] = {}
        for name in p.ARMS:
            table = tables[name]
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
            z = static.cluster(blocks)
            errors["permanent"] = max(errors["permanent"], abs(z["permanent"]))
            errors["leading"] = max(errors["leading"], z["identity"])
            predictions[key][name] = dict(z, fields=fields(row, table))
        if approval and row["number"] in p.PROBES:
            require(predictions[key] == record["predictions"][key], "Changed pilot")
        print(key, len(proof), errors["energy"], errors["force"], flush=True)
    require(
        len(proof) == len(set(proof.values())) == len(rows) * 4 * len(p.ARMS)
        and low > 0
        and max(errors.values()) < 5e-5,
        "Failed native check",
    )
    print(
        c.save(
            out,
            dict(
                signature=stamp,
                approval=approval,
                source=source,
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
    for name in ("root", "models", "binary", "work"):
        parser.add_argument(name, type=Path)
    parser.add_argument("source", choices=("probe", *p.SOURCES))
    parser.add_argument("--approval")
    run(**vars(parser.parse_args()))
