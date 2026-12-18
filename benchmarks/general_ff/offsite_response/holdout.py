"""Lock predictions and evaluation code before running independent monomer responses."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from field_response import common as c
from field_response.common import require
from local_readout import calibrate, physics
from offsite_response import fit
from offsite_response import operator as m
from recorded_sources import sources_for

ARMS = ("base", "joint", "virtual")


def identity(root, pin, code=c.digest):
    require(c.digest(root / "evidence/spec.md") == m.SPEC, "Incorrect split")
    return dict(
        operator=code(m.__file__),
        fit=fit.signature(code),
        table=pin,
        source=code(__file__),
        quantum=code(Path(__file__).with_name("reference.py")),
        arms=list(ARMS),
        seeds=list(m.SEEDS),
        radii=list(m.SHELLS),
    )


def predictions(root, source, parent, pin):
    current = calibrate.load(source, m.MODEL)
    info = fit.load(root, pin)
    x, t, _, old, *_ = calibrate.data(source, parent)
    rows = {}
    known = np.asarray(old).reshape(-1, 3, 3).tolist()
    for seed in m.SEEDS:
        vectors = list(m.placements(x, seed))
        group = [y for _, y, _ in vectors]
        sample = np.asarray(group).reshape(-1, 3, 3)
        for z in sample:
            require(
                np.min(np.linalg.norm(np.asarray(known) - z, axis=(1, 2))) > 1.0e-7,
                "Duplicate source",
            )
            known.append(z.tolist())
        answers = {}
        for model in ARMS:
            if model == "virtual":
                inputs = m.inputs(current["moment"], x, group)
                u, y, stats, _ = m.evaluate(inputs, info["fitted"])
                np.testing.assert_allclose(u, info["uniform"], atol=1.0e-10, rtol=0)
            else:
                row = current[model]
                args = physics.inputs(row, x, group)
                u, y, low, err = calibrate.predict(args, physics.sites(row))
                stats = dict(minimum=low, residual=err)
            require(y.shape == (4, 8, 8), "Incorrect prediction count")
            answers[model] = dict(diagnostics=stats, response=y.tolist())
        rows[str(seed)] = dict(
            sources=np.asarray(group).tolist(),
            draws=[n for _, _, n in vectors],
            predictions=answers,
        )
    folder = root / "records"
    print(
        c.save(
            folder / "forecast.json",
            dict(signature=identity(root, pin), origin=x.tolist(), sets=rows),
        )
    )


def errors(v, target):
    d = v - target
    n = len(d)
    masks = {
        "all": np.ones((n, n), bool),
        "diag": np.eye(n, dtype=bool),
        "cross": ~np.eye(n, dtype=bool),
    }
    return {
        k: float(np.linalg.norm(d[mask]) / np.linalg.norm(target[mask]))
        for k, mask in masks.items()
    }


def score(root, pin, lock, tokens):
    data = c.read(root / "records/forecast.json", lock)
    require(
        data["signature"] == identity(root, pin, sources_for(root / "records/forecast.json")),
        "Changed evaluation",
    )
    results = {}
    for seed, token in zip(m.SEEDS, tokens, strict=True):
        ref = c.read(root / f"qm/{seed}/labels.json", token)
        block = data["sets"][str(seed)]
        require(
            ref["seed"] == seed
            and ref["forecast"] == lock
            and ref["reader"] == data["signature"]["quantum"],
            "Changed label block",
        )
        targets = []
        for index, stamp in enumerate(ref["cases"]):
            r = c.read(root / f"qm/{seed}/{index}.json", stamp)
            require(
                r["sources"] == block["sources"][index]
                and r["distance"] == m.SHELLS[index]
                and r["forecast"] == lock
                and r["diagnostics"]["residual"] < 1.0e-7
                and r["diagnostics"]["charge"] < 1.0e-8
                and len(r["cases"]) == 8
                and max(a["reciprocity"] for a in r["cases"]) < 1.0e-6,
                "Unverified independent label",
            )
            target = np.asarray(r["target"])
            require(
                np.linalg.eigvalsh(target).min() > 0 and target.shape == (8, 8),
                "Invalid matrix",
            )
            targets.append(target)
        require(len(targets) == 4, "Missing distances")
        results[str(seed)] = {
            name: [
                errors(np.array(y), target)
                for y, target in zip(
                    block["predictions"][name]["response"], targets, strict=True
                )
            ]
            for name in ARMS
        }
    summary = {}
    for name in ARMS:
        distribution = {}
        for k in ("all", "diag", "cross"):
            s = np.asarray([[row[k] for row in group[name]] for group in results.values()])
            distribution[k] = dict(
                mean=float(s.mean()), by_distance=s.mean(0).tolist(), by_seed=s.mean(1).tolist()
            )
        summary[name] = distribution
        print(name, distribution["all"])
    print(
        c.save(
            root / "records/validation.json",
            dict(
                forecast=lock,
                labels=tokens,
                compiler=c.digest(__file__),
                seeds=list(m.SEEDS),
                radii=list(m.SHELLS),
                summary=summary,
                results=results,
            ),
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "source", "parent"):
        parser.add_argument(name, type=Path)
    parser.add_argument("pin")
    parser.add_argument("--lock")
    parser.add_argument("--tokens", nargs=4)
    a = parser.parse_args()
    torch.set_num_threads(1)
    if a.lock:
        score(a.root, a.pin, a.lock, a.tokens)
    else:
        predictions(a.root, a.source, a.parent, a.pin)
