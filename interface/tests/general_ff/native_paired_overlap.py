"""Stock LAMMPS and MolPy check on every extreme and contact reversal of 113."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

import native_radial_roles as roles
import native_rerun
import native_split_batch as archive
import native_split_readout as runner
import paired_replay
from cluster_transfer import data
from contact_direction.report import geometry
from coupled_fit import deck
from field_response import common as c
from geometry_audit import sensitivity as s
from medium_contacts import panel
from paired_overlap import export, train
from radial_roles import export as sliced
from rank_cluster import validation
from split_readout import predict
from split_readout.kernel import checked


def choose(part, ids, report):
    records = report["splits"][part]
    cases = {v["row"] for v in records["worst"].values()}
    flips = {
        int(i)
        for mode in records["attraction"].values()
        for rec in mode.values()
        for i in rec["new_keys"]
    }
    selected = set(np.flatnonzero(np.isin(ids["indices"], list(flips))).tolist())
    checked(len(selected) == len(flips), "Missing reversals")
    return sorted(cases | selected), selected


def observe(folder, row, gen, engine, expected):
    plan = deck.prepare(folder, row, gen, gen.mode, write_curves=export.write_curves)
    text, receipt, sections = paired_replay.engine(engine, folder / "scan", folder / "engine", plan)
    paired_replay.verify(folder / "engine", plan, sections)
    params, x, f, t, en = native_rerun.reload(folder, plan, text)
    checked(
        params["interaction"] == deck.cluster.reference_zero(params)
        and params["paired"] == gen.info
        and not plan["network_calls_per_frame"],
        "Changed reference",
    )
    n = row["n"]
    mol = params["molecules"]
    co = np.asarray(mol["left"]["contact_readout"])
    np.testing.assert_array_equal(co, gen.full.sum(-1))
    energy, delta = export.analytic(x, *mol.values())
    raw = t.copy()
    raw[:, 1] -= energy
    raw[:, 3] -= energy
    clean = f - delta
    tests = [
        validation.compare(params, x[i : i + 1], clean[i : i + 1], raw[i : i + 1], 0)
        for i in range(3)
    ]
    worst = {key: max(test["maximum"][key] for test in tests) for key in runner.LIMITS}
    force = 0.5 * (f[:, n:].sum(1) - f[:, :n].sum(1))
    result = dict(
        engine=receipt,
        sections=sections,
        scan=c.digest(folder / "scan/scan.json"),
        input=plan["source"],
        maximum=worst,
        prediction=np.column_stack((en, force)).tolist(),
        correction=energy.tolist(),
        profile=gen.config,
        number=row["number"],
        key=row["key"],
        graph=gen.info,
        per_frame=0,
    )
    difference = runner.compare(result, expected)
    proof = c.save(folder / "result.json", result)
    runner.sealed(folder, row, gen, proof)
    terms = roles.evidence(folder, params, gen.config)
    shared = [{k: v[k] for k in archive.SITE} for v in mol.values()]
    return (
        dict(
            result=proof,
            terms=terms,
            delta=difference,
            maximum=worst,
            engine=receipt,
            prediction=result["prediction"],
        ),
        (shared, gen.full[:, :, :, 0].copy(), np.asarray(terms)[:, 0]),
        co,
    )


def run(a):
    torch.set_num_threads(1)
    checked(c.digest(a.binary) == data.ENGINE, "Unregistered engine")
    report = c.read(a.root / "records/evaluation.json", a.score)
    checked(report["pin"] == a.pin, "Different evaluation")
    doc = panel.inputs(a.contacts)
    w = train.sealed(a.root, a.pin, "weights")
    state = export.inventory(w["contact"], w, a.short)
    a.work.mkdir(parents=True)
    results = {}
    for part in train.COUNTS:
        pred = train.sealed(a.root, a.pin, part)
        base, ids, _ = predict.sealed(a.history, s.LOCK, part)
        for k in ids:
            np.testing.assert_array_equal(pred[k], ids[k])
        cases, flips = choose(part, ids, report)
        for i in cases:
            number = int(ids["indices"][i])
            row = panel.pair_data(doc, number, i)
            checked(row["key"] == ids["keys"][i], "Pose order")
            sel = slice(i * 3, 3 * i + 3)
            elements = sorted(
                {z for key in ("left", "right") for z in doc["monomers"][row[key]]["z"]}
            )
            label = f"{part}-{number:04d}"
            info = {}
            equality = {}
            table = {}
            for key in ("J", "S", "P"):
                weight = a.work / ("head-" + key + "-" + "-".join(map(str, elements)))
                if not weight.exists():
                    sign = sliced.create(a.weights, weight, key, elements, state, a.pin)
                    c.save(weight.with_suffix(".json"), dict(token=sign))
                token = c.read(weight.with_suffix(".json"))["token"]
                gen = export.load(weight, token, key, elements, a.pin)
                required = sliced.choose(state, key, elements)
                for name, v in gen.reduced.items():
                    np.testing.assert_array_equal(required[name], v)
                if key != "J":
                    np.testing.assert_array_equal(required["short"], gen.graphs.matrices[gen.mode])
                folder = a.work / label / key
                info[key], equality[key], table[key] = observe(
                    folder, row, gen, a.binary, pred["contact_" + key.lower()][sel]
                )
                info[key]["subset"] = token
                print(label, key, info[key]["delta"])
                del gen
            identity = archive.agreement(equality)
            np.testing.assert_array_equal(table["S"], table["P"])
            change = np.asarray(info["P"]["prediction"]) - np.asarray(info["S"]["prediction"])
            drift = float(abs(change - (base["p78"] - base["s78"])[sel]).max())
            checked(drift < 2.0e-5, "Polarization change")
            project = {}
            if i in flips:
                g = geometry(doc, 0, row)
                for mode in ("S", "P"):
                    ref = base[mode.lower() + "78"][3 * i, 1:] @ g["contact"]
                    new = np.asarray(info[mode]["prediction"])[0, 1:] @ g["contact"]
                    project[mode] = [float(ref), float(new)]
                    if (
                        number
                        in report["splits"][part]["attraction"][mode.lower()]["_contact"][
                            "new_keys"
                        ]
                    ):
                        checked(ref > 0 and new < 0, "Sign reversal not reproduced")
            results[label] = dict(
                agreement=identity.tolist(),
                elements=elements,
                cases=info,
                change=drift,
                project=project,
            )
            print(label, project)
    out = dict(
        code=c.digest(__file__),
        engine=data.ENGINE,
        operator=c.digest(export.__file__),
        score=a.score,
        pin=a.pin,
        records=results,
        profiles=len(results) * 3,
        frames=len(results) * 9,
        maximum=np.max(
            [case["delta"] for r in results.values() for case in r["cases"].values()], axis=0
        ).tolist(),
        mode=max(r["change"] for r in results.values()),
        per_frame=0,
    )
    print(out["profiles"], out["frames"], out["maximum"], out["mode"])
    print(c.save(a.root / "records/native.json", out))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "history", "contacts", "short", "weights", "work", "binary"):
        p.add_argument(key, type=Path)
    p.add_argument("pin")
    p.add_argument("score")
    run(p.parse_args())
