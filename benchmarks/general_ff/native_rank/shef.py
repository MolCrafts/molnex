"""Retrospective permanent-rank diagnostic on the locked 514-pair SHEF panel."""

from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from spherical import evaluate

import chemistry
from cloud_fit import angular
from contact_check import panel, story
from medium.contact_sites import compact
from medium.shards import load
from native_rank import reference, selection
from native_tables.inference import evaluate_graph
from nonbonded.identity import digest, read, save
from predict import density_field, laboratory
from reference import COULOMB, ELEMENTS
from rigid_force.radial import displacement

SCOPE = "a124e2bc810cb70eaead02ca74df68f05986b4c37d2d5eb5b1cde0010487c4ad"
CONTROL = "eb9701a70a1fcf48bbcc8579eb9e6a5e00001cd60f0439da2986d9c74dbfeefb"


def scores(estimate, target):
    errors = estimate - target
    absolute = np.abs(errors)
    return dict(
        mae=float(absolute.mean()),
        bias=float(errors.mean()),
        p95=float(np.quantile(absolute, 0.95)),
        maximum=float(absolute.max()),
        sign=int(np.sum((estimate >= 0) != (target >= 0))),
    )


def report(data, mask):
    truth = data["total"][mask]
    target = data["coulomb"][mask]
    old = data["s27"][mask]
    electro = {}
    total = {}
    for kind in ("a", "b", "c"):
        for rank in range(3):
            key = kind + str(rank)
            x = data[key][mask]
            electro[key] = scores(x, target)
            if kind == "a":
                continue
            y = x + data["rep"][mask] + data["disp"][mask]
            total[key] = dict(
                scores(y, truth),
                fixed=int(np.sum((old >= 0) & (y < 0))),
                new=int(np.sum((old < 0) & (y >= 0))),
                improved=int(np.sum(np.abs(y - truth) < np.abs(old - truth) - 1e-9)),
            )
    return dict(pairs=int(mask.sum()), electrostatic=electro, static=total)


def point(field):
    return dict(
        field,
        core=field["core"] - field["shell_population"].sum(-1),
        shell_population=torch.zeros_like(field["shell_population"]),
    )


def point_poles(fields, x, n):
    q = torch.cat([t["core"] for t in fields])
    mu = torch.cat([t["dipole"] for t in fields]).unsqueeze(0)
    quad = torch.cat([t["quadrupole"] for t in fields]).unsqueeze(0) / 3.0
    i, j = torch.cartesian_prod(torch.arange(n), torch.arange(n, x.shape[1])).T

    def energy(m, t):
        return reference.permanent(torch.from_numpy(x), q, m, t, i, j).item() * COULOMB

    return np.array([energy(0.0 * mu, 0.0 * quad), energy(mu, 0.0 * quad), energy(mu, quad)])


@torch.inference_mode()
def study(root, contacts, base, weights):
    torch.set_num_threads(1)
    if (
        digest(root / "evidence/study.md") != SCOPE
        or digest(root / "evidence/fftw1.json") != CONTROL
    ):
        raise ValueError("Unverified source")
    cases = read(contacts / "records/full.json", story.PLAN)["records"]
    # Verify every old scalar first. Do not fit or select on the study.
    rows, _ = story.rows(base, contacts)
    model, _ = load(weights / "b8m", ELEMENTS, "joint", expected_hash=selection.R1)
    oracle = density_field()

    @lru_cache(maxsize=None)
    def infer(s):
        info, g, _, out, _ = evaluate_graph(s, model)
        p = out["physical"]
        table = compact(
            info["z"],
            p["charge"].numpy(),
            p["shell_population"].numpy(),
            p["shell_inverse_width"].numpy(),
        )
        table.update(z=info["z"], b7s=out["effective"].tolist())
        return p, g, table, int(chemistry.distance_matrix(selection.mapped_mol(s)).max())

    results = []
    worst = dict(bare=0.0, shells=0.0, base=0.0)
    for row, case in zip(rows, cases, strict=True):
        if row["number"] != case["number"]:
            raise ValueError("Mixed samples")
        lx = []
        lab = []
        tables = []
        diam = []
        for group in case["request"]["molecules"]:
            p, g, site, width = infer(group["smiles"])
            y = np.asarray(group["xyz"], dtype=np.float64)
            lx.append(y)
            tables.append(site)
            lab.append(laboratory(p, g, torch.from_numpy(y)))
            diam.append(width)
        n = case["n"]
        x = np.concatenate(lx)[None]
        d, r = displacement(x, n)
        sph = evaluate(r, *tables)[0]
        worst["base"] = max(worst["base"], float(abs(sph[[0, 4]] - [row["mono"], row["cp"]]).max()))
        bare = [point(f) for f in lab]
        a = point_poles(bare, x, n)
        b = a + (sph[4] - a[0])
        terms = np.column_stack(([sph[2]], angular.multipoles(*lab, d, r)))
        c = terms.cumsum(1)[0]
        worst["bare"] = max(
            worst["bare"], angular.check(x, *bare, np.diff(a[None], prepend=0.0), oracle)
        )
        worst["shells"] = max(worst["shells"], angular.check(x, *lab, terms, oracle))
        fields = {
            key + str(i): z
            for key, vec in (("a", a), ("b", b), ("c", c))
            for i, z in enumerate(vec)
        }
        results.append(
            dict(
                number=case["number"],
                label=case["label"],
                seen=case["seen"],
                diameter=max(diam),
                representable=max(diam) <= 3 and not case["reason"],
                coulomb=row["coulomb"],
                total=row["total"],
                s27=row["s27"],
                rep=row["rep_s27"],
                disp=row["disp_s27"],
                **fields,
            )
        )
        if len(results) % 100 == 0:
            print(len(results), worst, flush=True)
    if len(results) != 514 or not max(worst.values()) <= 1e-6:
        raise ValueError(("Unmatched references", worst))
    data = {k: np.asarray([r[k] for r in results]) for k in results[0]}
    np.testing.assert_allclose(
        data["b0"] + data["rep"] + data["disp"], data["s27"], rtol=0.0, atol=1e-8
    )
    if any(not np.isfinite(v).all() for v in data.values() if v.dtype.kind == "f") or np.any(
        data["total"] >= 0
    ):
        raise ValueError("Malformed quantities")
    masks = dict(
        all=np.ones(514, dtype=bool),
        common=np.isin(data["label"], ["Cl", "S", "P"]),
        eligible=data["representable"],
        largest=data["number"] == 1325,
    )
    masks.update({k: data["label"] == k for k in panel.LABELS})
    masks.update({"seen_" + str(i): data["seen"] == i for i in range(3)})
    stats = {key: report(data, mask) for key, mask in masks.items() if mask.any()}
    for name, group in stats.items():
        print(
            name,
            group["pairs"],
            *[
                np.round([r["mae"] for r in group[k].values()], 3)
                for k in ("electrostatic", "static")
            ],
        )
    path = root / "records/shef.npz"
    np.savez(path, **data)
    print(
        save(
            root / "evidence/shef.json",
            dict(
                scope=SCOPE,
                source=story.PLAN,
                release=selection.READOUT,
                base=selection.R1,
                program=digest(Path(__file__)),
                angular=digest(Path(angular.__file__)),
                reference=digest(Path(reference.__file__)),
                checks=worst,
                arrays=digest(path),
                molecules=infer.cache_info().currsize,
                stats=stats,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "contacts", "base", "weights"):
        p.add_argument(k, type=Path)
    study(**vars(p.parse_args()))
