"""Re-export both static variants at peak-discrepancy frozen-density geometries."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np
import torch

from field_response.common import require
from medium_contacts import panel
from molecular_anchor import data, evaluate, fit, graph, pairs
from native_quadrupole.calibrate import permuted
from nonbonded.identity import digest, save
from offline import graph_axes, outputs
from rank_coulomb import export, selection

VARIANTS = ("direct", "projected")


def emit(dest, req, tables, plan, detail):
    """Write a fixed J table without evaluating an encoder a second time."""
    elements, names, items = export.decode(req)
    require(
        elements == plan["elements"]
        and len(set(names)) == len(tables)
        and plan["settings"] == selection.settings(2),
        "Unmatched head",
    )
    dest.mkdir()
    requested = dict(plan["settings"], profile=req["profile"], steps=0, molecules=req["molecules"])
    meta = dict(
        plan,
        model="molecular anchor research",
        variant=detail,
        purpose="single point only",
        md_enabled=False,
        graphs=len(tables),
        copies=len(names),
        graph_calls_per_step=0,
        input=save(dest / "input.json", req),
        request=save(dest / "request.json", requested),
        sites=export.write_table(dest, tables, names, plan),
    )
    meta.update(export.single(dest, req, items, tables, plan))
    save(dest / "inference.json", meta)
    desc = graph_axes.update(dest, "graph")
    require(not desc["axes"]["projected"], "Rigid-axis fallback")


def samples(doc, raw):
    for phase, count in pairs.COUNTS.items():
        source = panel.selected(doc, phase, count)
        index = sorted(
            set(
                [
                    0,
                    1,
                    2,
                    *[int(np.argmax(raw[phase + "_" + k][:, 5])) for k in (*VARIANTS, "null")],
                ]
            )
        )
        for j in index:
            _, r = source[j // 3]
            x = panel.cartesian(doc, r, True)[j % 3]
            sep = len(doc["monomers"][r["left"]]["z"])
            a, b = (r["left"], r["right"])
            group = [(a, x[:sep]), (b, x[sep:])]
            yield f"{phase}{j}", group, r, j, False
            if j == 0:
                yield (
                    f"{phase}perm",
                    [(tag, coords[::-1].copy()) for tag, coords in group[::-1]],
                    r,
                    j,
                    True,
                )


def make_inputs(doc, items, remap):
    mol = []
    for tag, x in items:
        smiles = doc["monomers"][tag]["smiles"]
        if remap:
            smiles = permuted(smiles, np.arange(len(x))[::-1])
        mol.append(dict(smiles=smiles, xyz=x.tolist()))
    return dict(molecules=mol, profile="gas16", steps=0, permanent_rank=2)


def run(root, contacts, prior, weights, out):
    model, w, stats = fit.lock(root, evaluate.PIN)
    raw = pairs.locked(root, evaluate.PIN, evaluate.LOCK)
    doc, base = graph.frozen(contacts, prior)
    out.mkdir()
    cases = {}
    cache = {}
    replay = 0.0
    for key, items, r, j, remap in samples(doc, raw):
        req = make_inputs(doc, items, remap)
        elements, names, ordered = export.decode(req)
        plan = selection.plan(weights, elements, 2)
        gen = selection.load(weights, plan)
        tables = {v: {} for v in VARIANTS}
        for (tag, x), name in zip(items, names, strict=True):
            if name not in cache:
                row, h, eq = graph.encode(name, gen)
                sm = data.build((row, x, h, eq), stats)
                coeff, _ = fit.predict(sm, w)
                cache[name] = row, coeff
            row, coeff = cache[name]
            inv = slice(None, None, -1 if remap else 1)
            for field in ("q", "grid", "coeff"):
                np.testing.assert_allclose(
                    np.array(base[tag]["parent"][field])[inv], row[field], atol=1.0e-9, rtol=0.0
                )
            for v in VARIANTS:
                frozen = np.asarray(model["tables"][tag]["coefficients"][v])[inv]
                gap = float(np.max(abs(frozen - coeff[v])))
                replay = max(replay, gap)
                require(gap < 1.0e-7, ("Template replay", tag, v, gap))
                tables[v][name] = dict(row, coeff=coeff[v].tolist())
        for v in VARIANTS:
            name = key + "-" + v
            detail = dict(
                operator=evaluate.PIN,
                program=digest(__file__),
                key=key,
                variant=v,
                single=True,
                release=False,
            )
            with tempfile.TemporaryDirectory(dir=out) as tmp:
                work = Path(tmp) / "source"
                emit(work, req, tables[v], plan, detail)
                outputs.compact(work, out / name)
            expected = raw[r["split"] + "_" + v][j, :4].copy()
            if remap:
                expected[1:] *= -1
            cases[name] = dict(
                signature=digest(out / name / "inference.json"),
                expected=expected.tolist(),
                left=len(items[0][1]),
                split=r["split"],
                index=j,
            )
            print(name, replay, flush=True)
    print(
        save(
            out / "inputs.json",
            dict(
                pin=evaluate.PIN,
                lock=evaluate.LOCK,
                program=digest(__file__),
                cases=cases,
                max_replay=replay,
                graph_calls=len(cache),
            ),
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "contacts", "prior", "weights", "out"):
        parser.add_argument(k, type=Path)
    torch.set_num_threads(1)
    run(**vars(parser.parse_args()))
