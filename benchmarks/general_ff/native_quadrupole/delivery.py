"""Research-only projection of static gas-phase tables, followed by strict graph export."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np
import torch

from matched_delivery import exercise
from native_flexible import axes_native
from native_quadrupole import calibrate, compile_sites
from native_quadrupole import projection as p
from nonbonded.identity import digest, read, save
from offline import graph_axes, matched, outputs
from rank_cluster import export as cluster
from rank_coulomb import export as electrostatics
from split_readout.kernel import checked

MODEL = "7065e7c020ca93b5f3503596d5ce1bf7665bb9827b71ed04669e4d6df20afd45"
RELEASE = "6ef54ae04b8b8aae45e41c089c4ce239fb1f70cfeca120fd76efb23322d60afb"
REMAP = "dev00"


def refit(work, source, remap):
    info, deck = outputs.readback(work)
    params = read(work / "parameters.json", deck["parameters"])
    checked(
        info["static_readout"] == calibrate.PARENT
        and params["settings"]["permanent_rank"] == 2
        and not deck["steps"]
        and params["profile"] == "gas16",
        "Different scope",
    )
    original = digest(work / "inference.json")
    old = params["interaction"]
    checked(old == cluster.reference_zero(params), "Unverified energy reference")
    tables = params["molecules"]
    xyz = np.asarray(params["initial"])
    pos = 0
    cached = {}
    report = {}
    for name, row in tables.items():
        key = row["smiles"]
        x = xyz[pos : pos + len(row["z"])]
        pos += len(x)
        if key not in cached:
            _, target, detail = p.fit(row, x)
            if not remap:
                signed = source[key]
                np.testing.assert_allclose(
                    row["coeff"], signed["parent"]["coeff"], atol=1.0e-9, rtol=0.0
                )
                np.testing.assert_allclose(
                    target["coeff"], signed["adjusted"], atol=1.0e-9, rtol=0.0
                )
            cached[key] = target["coeff"], detail
        row["coeff"], report[name] = cached[key]
    checked(
        len(cached) == info["graphs"] and any(v["changed"] for v in report.values()),
        "No routed change",
    )
    axes = graph_axes.graph_table(tables, xyz, "graph")
    axes.update(implementation=digest(graph_axes.__file__), axes=digest(axes_native.__file__))
    checked(not axes["projected"] and len(axes["reduced"]) > 0, "Unresolved axes")
    variant = dict(
        operator=MODEL,
        source=original,
        implementation=digest(__file__),
        fitted=report,
        changed_potential=True,
        reference="single input conformer",
        release=False,
    )
    info.update(
        model="103 constrained quadrupoles",
        purpose="research single point",
        md_enabled=False,
        variant=variant,
        axes=axes,
    )
    params.update(axis_policy=axes, variant=variant)
    # The intramolecular reference changes with the quadrupole table. Preserve all
    # dispersion curves, charges, polarization parameters and topology verbatim.
    ref = cluster.reference_zero(params)
    params["interaction"] = info["interaction"] = ref
    prm = work / "system.prm"
    from native_rank import export

    prm.write_text(export.parameters(tables))
    script = work / "system.in"
    text = script.read_text()
    source_line = f"variable isolated equal {old['reference_pe']:.17g}\n"
    checked(text.count(source_line) == 1, "Wrong original reference")
    script.write_text(
        text.replace(source_line, f"variable isolated equal {ref['reference_pe']:.17g}\n")
    )
    for file in (prm, script):
        deck["files"][file.name] = digest(file)
    if "sites" in info:
        ledger = read(work / "sites.json", info["sites"])
        for m in ledger["molecules"]:
            m["coeff"] = cached[m["smiles"]][0]
        ledger["variant"] = variant
        info["sites"] = save(work / "sites.json", ledger)
    deck["parameters"] = save(work / "parameters.json", params)
    info["deck"] = save(work / "deck.json", deck)
    save(work / "inference.json", info)
    outputs.readback(work)


def build(a):
    earlier = read(a.release / "records/native.json", RELEASE)
    pool = read(a.release / "records/fixtures.json", exercise.FIXTURES)["cases"]
    tables, _ = compile_sites.load(a.root, MODEL)
    by_smiles = {v["parent"]["smiles"]: v for v in tables.values()}
    selected = sorted(
        k for k in pool if k.startswith("dev") and earlier["results"][k + "-J"]["rigid"]
    )
    checked(len(selected) == 11 and REMAP in selected, "Changed audit set")
    out = a.output
    out.mkdir(parents=True)
    cases = {}
    for key in selected + ["permutation"]:
        remap = key == "permutation"
        for mode in exercise.MODELS:
            name = f"{key}-{mode}"
            req = exercise.case(pool[REMAP if remap else key], mode)
            if remap:
                req["molecules"] = [
                    dict(
                        smiles=calibrate.permuted(r["smiles"], np.arange(len(r["xyz"]))[::-1]),
                        xyz=r["xyz"][::-1],
                    )
                    for r in req["molecules"][::-1]
                ]
            with tempfile.TemporaryDirectory(dir=out) as tmp:
                folder = Path(tmp) / "first"
                backend = electrostatics if mode == "J" else matched
                backend.execute(a.weights, req, folder)
                refit(folder, by_smiles, remap)
                destination = out / name
                summary = outputs.compact(folder, destination)
                checked(
                    summary["variant"]["operator"] == MODEL
                    and summary["axes"]["projected"] == [],
                    "Projected rigid frame",
                )
                cases[name] = digest(destination / "inference.json")
                print(name, len(cases), flush=True)
    print(
        save(
            out / "inputs.json",
            dict(release=RELEASE, pin=MODEL, program=digest(__file__), cases=cases),
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "release", "weights", "output"):
        parser.add_argument(name, type=Path)
    torch.set_num_threads(1)
    build(parser.parse_args())
