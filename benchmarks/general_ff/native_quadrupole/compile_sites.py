"""Create one set of local tensor coefficients per admissible template. Uses no dimer labels."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

import axes
from axis_support import census
from native_flexible import axes_native
from native_quadrupole import calibrate
from native_quadrupole import projection as p
from nonbonded.identity import digest, read, save
from rank_coulomb import selection
from split_readout.kernel import checked

PROBES = "f2324c5c00106b0b0cbe0039fb95d0e76f62417f83edc9742f1b83bb343a23d9"
MODES = ("parent", "reduced", "adjusted")


def generate(root, contacts, guard, weights):
    proof = read(root / "records/calibration.json", PROBES)
    checked(
        proof["passed"] and proof["signature"] == calibrate.signature(),
        "Missing current operator validation",
    )
    doc, skip, gen = calibrate.source(root, contacts, guard, weights)
    tables = {}
    evidence = {}
    rng = np.random.default_rng(10301)
    for tag, m in sorted(doc["monomers"].items()):
        if tag in skip:
            continue
        x = np.asarray(m["x"])
        row = selection.predict(m["smiles"], gen)
        clean, adjusted, stats = p.fit(row, x)
        values = derivative = 0.0
        for table in (clean, adjusted) if stats["changed"] else (adjusted,):
            render = p.render(table, x)
            values = max(values, *axes_native.errors(render, x[None]))
            derivative = max(derivative, census.native_error(render, x, rng))
            checked(
                table["q"] == row["q"]
                and table["grid"] == row["grid"]
                and np.array_equal(np.array(table["coeff"])[:, :2], np.array(row["coeff"])[:, :2]),
                "Changed lower moment",
            )
        if stats["changed"]:
            symmetry = calibrate.parity(row, x, adjusted, gen, rng)
        else:
            checked(adjusted == clean == row, "Compatible graph was changed")
            symmetry = None
        checked(values < 1.0e-10 and derivative < 1.0e-6, "Frame fidelity")
        tables[tag] = dict(parent=row, adjusted=adjusted["coeff"], reduced=clean["coeff"])
        evidence[tag] = dict(
            split=m["split"],
            gradient=derivative,
            value=values,
            fit=stats,
            parity=symmetry,
            pair=sum(r[0] == axes.PAIR for r in row["recipe"]),
        )
        if len(tables) % 50 == 0:
            print(len(tables), flush=True)
    options = {}
    for phase in ("fit", "dev", "confirm"):
        data = [r for r in evidence.values() if r["split"] == phase]
        changed = [d for d in data if d["fit"]["changed"]]

        def dist(field, group):
            return np.percentile([c["fit"][field] for c in group], [0, 50, 95, 100]).tolist()

        options[phase] = dict(
            graphs=len(data),
            affected=len(changed),
            pair=sum(r["pair"] for r in data),
            removed=sum(r["fit"]["changed"] for r in data),
            max_gradient=max(t["gradient"] for t in data),
            max_value=max(t["value"] for t in data),
            maximum_condition=max(t["fit"]["condition"] for t in data),
            prior=dist("source", changed),
            projected=dist("distance", changed),
            solution=dist("scale", changed),
            higher=sum(r["fit"]["distance"] > r["fit"]["source"] + 1.0e-10 for r in changed),
        )
        print(phase, options[phase])
    folder = root / "release"
    checked(len(tables) == 511 and not folder.exists(), "Incomplete panel or duplicate release")
    folder.mkdir()
    print(
        save(
            folder / "manifest.json",
            dict(
                spec=p.SPEC,
                pilot=PROBES,
                implementation=digest(__file__),
                signature=proof["signature"],
                tables=save(folder / "tables.json", tables),
                evidence=save(folder / "evidence.json", evidence),
                summary=options,
                md_enabled=False,
            ),
        )
    )


def load(root, pin):
    folder = root / "release"
    d = read(folder / "manifest.json", pin)
    checked(
        d["spec"] == p.SPEC
        and d["pilot"] == PROBES
        and d["signature"] == calibrate.signature()
        and d["implementation"] == digest(__file__)
        and not d["md_enabled"],
        "Changed variant",
    )
    return read(folder / "tables.json", d["tables"]), read(folder / "evidence.json", d["evidence"])


def table(record, key):
    checked(key in MODES, "Unknown table selection")
    return record["parent"] if key == "parent" else dict(record["parent"], coeff=record[key])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "contacts", "guard", "weights"):
        parser.add_argument(key, type=Path)
    torch.set_num_threads(1)
    generate(**vars(parser.parse_args()))
