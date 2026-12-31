"""Offline native probe inputs, including maximal force perturbations and graph remapping."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np
import torch

from field_response.common import require
from medium_contacts import panel
from molecular_anchor import delivery as previous
from molecular_anchor import evaluate as old
from molecular_anchor import fit, graph, pairs
from nonbonded.identity import digest, save
from offline import outputs
from rank_coulomb import export, selection
from symmetry_filter import evaluate, smooth, stability

LOCK = "f16c4dfaa79ce7d7b3dd84d0c9105313b747a1bf8e7970281490b2548025c8fb"


def chosen(doc, raw, modes):
    for phase, total in pairs.COUNTS.items():
        source = panel.selected(doc, phase, total)
        indices = {0, 1, 2, *(int(np.argmax(raw[phase + "_" + mode][:, 5])) for mode in modes)}
        for j in sorted(indices):
            _, r = source[j // 3]
            x = panel.cartesian(doc, r, True)[j % 3]
            n = len(doc["monomers"][r["left"]]["z"])
            parts = [(r["left"], x[:n]), (r["right"], x[n:])]
            yield f"{phase}{j}", parts, phase, j, False
            if j == 0:
                yield f"{phase}perm", [(k, v[::-1].copy()) for k, v in parts[::-1]], phase, j, True


def write(out, weights, req, tables, title, detail, expected):
    elements, names, items = export.decode(req)
    plan = selection.plan(weights, elements, 2)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        work = Path(tmp) / "source"
        previous.emit(work, req, tables, plan, detail)
        outputs.compact(work, out / title)
    return dict(
        inference=digest(out / title / "inference.json"),
        left=len(tables[names[0]]["z"]),
        expected=expected.tolist(),
        metadata=detail,
    )


def run(root, parent, contacts, prior, weights, out):
    signed = stability.locked(root, evaluate.STABLE)
    raw = evaluate.locked(root, LOCK)
    _, w, stats = fit.lock(parent, old.PIN)
    doc, base = graph.frozen(contacts, prior)
    out.mkdir()
    seen = {}
    cases = {}
    worst = 0.0
    for key, parts, phase, j, perm in chosen(doc, raw, ("projected", "smooth", "change")):
        req = previous.make_inputs(doc, parts, perm)
        elements, names, _ = export.decode(req)
        loader = graph.loader(weights, elements)
        tables = {}
        for name, (tag, x) in zip(names, parts, strict=True):
            if name not in seen:
                row, h, eq = graph.encode(name, loader)
                seen[name] = smooth.predict((row, x, h, eq), stats, w)[0]
            tables[name] = seen[name]
            order = slice(None, None, -1 if perm else 1)
            for attr in ("q", "grid", "coeff"):
                src = signed[tag] if attr == "coeff" else base[tag]["parent"]
                worst = max(
                    worst, float(abs(np.asarray(src[attr])[order] - tables[name][attr]).max())
                )
            require(worst < 1.0e-9, "Broken remap")
        meta = dict(
            operator=evaluate.STABLE,
            program=digest(__file__),
            lock=LOCK,
            phase=phase,
            index=j,
            permuted=perm,
            variant="smooth",
            release=False,
        )
        y = raw[phase + "_smooth"][j, :4].copy()
        if perm:
            y[1:] *= -1
        cases[key] = write(out, weights, req, tables, key, meta, y)
        print(key, worst, flush=True)
    print(
        save(
            out / "inputs.json",
            dict(
                pin=evaluate.STABLE,
                lock=LOCK,
                program=digest(__file__),
                cases=cases,
                replay=worst,
                graphs=len(seen),
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "parent", "contacts", "prior", "weights", "out"):
        p.add_argument(k, type=Path)
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
