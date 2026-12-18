"""Measure the source of format loss against two frozen internal potentials."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from bonded_profiles import comparison, models, targets
from bonded_profiles import physics as h
from bonded_profiles import projection as p
from bonded_profiles import representability as rep
from field_response.common import digest, read, require, save

SPEC = "282fd2475a55c36f75db2cab62b47a1e838fc21497e40d76630b9323c4c62957"
SCAN = "424791a171a9911bc65aee873f5e6bb079e087e6c4c45c1abcdb3bbeb54c0774"
BASELINE = "171041cf321760d57e3ec5e39a5ba0fe9f46fd145a4c4d8ed306f2fa50c2ce30"
TERMS = ("bond", "angle", "proper", "improper", "lj", "coulomb")


def branches(a):
    require(digest(a.scan / "records/lock.json") == SCAN, "Changed readouts")
    nets, seal = comparison.setup(a)
    table, alt, _ = models.pair_tables(a.spice / "models/contact.json")
    return nets, seal, table, alt


def components(g, x, c, profile):
    e, total = h.evaluate(g, x, c, profile)
    forces = []
    for (group, _, slope, f), coef in zip(
        h.basis(g, x, profile), h.split(g, c, profile), strict=True
    ):
        values = np.zeros_like(total)
        if group.count:
            df = f * np.einsum("mjc,jc->mj", slope, coef[group.owner])[..., None, None]
            np.add.at(
                values.transpose(1, 0, 2),
                group.index.ravel(),
                df.reshape(len(x), -1, 3).transpose(1, 0, 2),
            )
        forces.append(values)
    _, lj = h.nonbonded(replace(g, charge=np.zeros_like(g.charge)), x, profile)
    _, coul = h.nonbonded(replace(g, well=np.zeros_like(g.well)), x, profile)
    force = np.stack([*forces, lj, coul], axis=-1)
    np.testing.assert_allclose(force.sum(-1), total, rtol=1e-11, atol=2e-10)
    return h.centered(e), force.reshape(-1, len(TERMS))


def contributions(samples, alt, settings, expected):
    rows = {key: [] for key in rep.PROFILES}
    for g, x, c in samples:
        test = x[1::2]
        source = components(g, test, c, h.INTERNAL)
        for key in rep.PROFILES:
            target = h.PROFILES[key]
            v, y, _ = p.project(g, c, target, alt, p.Settings(**settings[key]))
            other = components(v, test, y, target)
            row = []
            for u, w in zip(source, other, strict=True):
                diff = w - u
                row.append(diff.T @ diff / len(diff))
            rows[key].append(row)
    result = {}
    for key, batch in rows.items():
        cov = np.array(batch)
        means = np.mean(cov, axis=0)
        totals = cov.sum(axis=(2, 3))
        metric = np.sqrt(np.c_[totals, 3 * totals[:, 1], totals.sum(1)])
        np.testing.assert_allclose(
            metric.mean(0), expected["targets"][key]["errors"]["graph"]["mean"], atol=1e-9, rtol=0
        )
        result[key] = dict(
            mean_square_cross_energy=means[0].tolist(),
            mean_square_cross_force=means[1].tolist(),
            joint_square=means.sum().item(),
            isolated_joint_square=np.diagonal(means.sum(0)).tolist(),
            joint_without_bonds=np.sqrt(cov[:, :, 1:, 1:].sum((1, 2, 3))).mean().item(),
        )
    return result


def measure(a):
    require(digest(a.root / "evidence/spec.md") == SPEC, "Wrong plan")
    nets, seal, table, alt = branches(a)
    original = read(a.spice / "records/bounds.json", BASELINE)
    require(original["lock"] == seal["140"], "Changed original")
    values = {}
    for tag, (n, opts) in nets.items():
        samples = list(rep.geometry(a.spice, a.base, "confirmation", a.weights, table, n, 128))
        analysis = original if tag == "140" else rep.audit(samples, alt, opts)
        require(analysis["graphs"] == 128 and analysis["frames"] == 3199, "Incomplete audit")
        parts = contributions(samples, alt, opts, analysis)
        values[tag] = dict(terms=parts, audit=analysis if tag != "140" else BASELINE)
        for key, result in parts.items():
            print(
                tag,
                key,
                result["joint_square"],
                result["isolated_joint_square"],
                result["joint_without_bonds"],
                flush=True,
            )
    print(
        save(
            a.root / "records/loss.json",
            dict(
                program=digest(__file__),
                plan=SPEC,
                models=seal,
                terms=TERMS,
                census=targets.CENSUS,
                results=values,
            ),
        )
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    p1 = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "spice", "scan", "joint", "base", "weights"):
        p1.add_argument(name, type=Path)
    measure(p1.parse_args())
