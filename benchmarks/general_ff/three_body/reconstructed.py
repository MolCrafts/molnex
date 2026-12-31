"""Retrospective sums of pair energies and total trimer interactions after all freezes.

Only the sum of the three CCSD(T)/CBS pair terms is used. Their printed table
order is immaterial. The two external totals are direct cluster evaluations.
The static and mutual short-range fits are independent, so their difference
is not the three-body effect. The latter is evaluated within one force field.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from nonbonded.identity import digest, read, save
from three_body import metrics, samples

THREE = "e35f352ae29a1e23bb0846072a0ad18e1c7478201d6808e0820d87e63c0936e3"
CONTRASTS = (("p27", "p25"), ("p30", "p27"), ("p30", "pe"), ("s30", "se"))


def panel(error, groups, models):
    er = np.asarray(error, dtype=float)
    names, inv = np.unique(groups, return_inverse=True)
    if (
        er.shape != (len(models), len(groups))
        or len(set(models)) != len(models)
        or not np.isfinite(er).all()
        or not len(groups)
    ):
        raise ValueError("Invalid retrospective panel")
    stats = metrics.aggregate(er)
    scores = {
        k: dict(mae=float(a), rmse=float(b), mean=float(v.mean()), max_abs=float(abs(v).max()))
        for k, v, (a, b) in zip(models, er, stats, strict=True)
    }
    ci = {}
    if len(names) > 1:
        plan = np.random.default_rng(137).integers(len(names), size=(4096, len(names)))
        weights = (inv[None, :] == np.arange(len(names))[:, None]).astype(float)
        w = weights[plan].sum(1)
        w /= w.sum(1, keepdims=True)
        boot = np.stack((w @ abs(er.T), np.sqrt(w @ er.T**2)), axis=-1)
        comparisons = [
            (k, "pol" if k.startswith("p") else "ff") for k in models if k not in ("ff", "pol")
        ]
        comparisons.extend(CONTRASTS)
        for a, b in comparisons:
            i, j = models.index(a), models.index(b)
            ci[a + "_minus_" + b] = dict(
                change=(stats[i] - stats[j]).tolist(),
                intervals=np.quantile(boot[:, i] - boot[:, j], [0.025, 0.975], axis=0).T.tolist(),
            )
    return dict(n=len(groups), crystals=len(names), metrics=scores, comparisons=ci)


def external(row):
    energy = np.asarray(row["raw"])
    if energy.shape != (4, 7) or not np.isfinite(energy).all():
        raise ValueError("Invalid original ByteFF record")
    summed = energy[1:].sum(0)
    d = energy[0] - summed
    np.testing.assert_allclose(d, row["difference"], rtol=0, atol=1e-10)
    if abs(d[0]) >= 1e-6 or abs(d[1] - d[3]) >= 0.002:
        raise ValueError("Missing component cancellation")
    return summed[:2], energy[0, :2], float(d[1] - d[3])


def local(item, catalog, tables, keys, row):
    from generalization import readouts
    from nonbonded.induction import solve

    total = np.zeros(len(keys))
    worst = 0.0
    pol = 0.0
    for label, names, x in samples.subsets(item, catalog):
        if label == "abc":
            continue
        a, b = (tables[name] for name in names)
        v = readouts.energy_only(a, b, x[None], keys)
        mid = len(a[0]["q"])
        u = readouts.energy_only(b, a, np.vstack((x[mid:], x[:mid]))[None], keys)
        original = row["subsets"][label]["energies"][0]
        check = solve(a[0], b[0], x[None], "element", verify=True)[0, 0]
        worst = max(
            worst, float(abs(check - original)), *(float(abs(v[k] - u[k]).max()) for k in keys)
        )
        total += np.array([v[k][0] for k in keys])
        pol += original
    e3 = row["difference"][0]
    worst = max(worst, abs(pol + e3 - row["subsets"]["abc"]["energies"][0]))
    if worst >= 1.0e-8 or not np.isfinite(total).all():
        raise ValueError("Inconsistent pair energy or R1 induction")
    return total, total + np.asarray([e3 if k.startswith("p") else 0.0 for k in keys]), worst


def run(root, production, des, contextual, organic, forces, physical):
    import torch

    from cloud_fit import freeze as cloud
    from cross_domain import context
    from generalization import evaluate, readouts

    torch.set_num_threads(1)
    seals = evaluate.sealed_runs(organic, "organic", forces, physical)
    cloud.require(physical)
    book = readouts.tablebook(production, des, contextual, organic, forces)
    keys = (*readouts.NAMES, *readouts.EXTRA)
    models = (*keys, "ff", "pol")
    evidence = read(root / "evaluation/three.json", THREE)
    prev = read(root / "validation/local.json", metrics.LOCAL)
    other = read(root / "validation/external.json", metrics.EXTERNAL)
    if (
        other["schema"][:2] != ["ff_total", "pol_total"]
        or other["schema"][3] != "POLARIZATION"
        or other["missing"]
        or not other["passed"]
        or evidence["external"] != metrics.EXTERNAL
        or evidence["local"] != metrics.LOCAL
    ):
        raise ValueError("Unverified external totals")
    data = samples.load(root, metrics.INPUT)
    charges = read(root / "models/local.json", prev["parameters"])
    ref = read(root / "reference/energies.json", evidence["references"])
    tables = {}
    for name, r in data["catalog"].items():
        t, x = context.hidden(r, book.model)
        if r["z"] != t["z"] or t["net"] != 0 or charges[name]["smiles"] != r["smiles"]:
            raise ValueError("Invalid fragment")
        np.testing.assert_allclose(t["q"], charges[name]["q_e"], rtol=0, atol=1e-10)
        tables[name] = t, book.make(t, x)
    raw = []
    groups = []
    clean = []
    worst = np.zeros(2)
    for tag, item, target in zip(samples.ORDER, data["entries"], ref, strict=True):
        if tag != item["tag"] or tag != target["tag"] or len(target["e2"]) != 3:
            raise ValueError("Source mismatch")
        pairs, whole, err = local(item, data["catalog"], tables, keys, prev["cases"][tag])
        y, z, err_ext = external(other["cases"][tag])
        worst = np.maximum(worst, [err, abs(err_ext)])
        base = sum(target["e2"])
        raw.append([np.r_[base, pairs, y], np.r_[base + target["e3"], whole, z]])
        groups.append(int(tag[:2]))
        clean.append(item["alternate_delta"] is None)
    raw = np.asarray(raw)
    groups = np.array(groups)
    clean = np.asarray(clean)
    if clean.sum() != 67 or len(groups) != 69 or not np.isfinite(raw).all():
        raise ValueError("Missing reference data")
    scores = {}
    for i, name in enumerate(("two_body_sum", "total")):
        errors = (raw[:, i, 1:] - raw[:, i, :1]).T
        scores[name] = dict(
            all=panel(errors, groups, models),
            original=panel(errors[:, clean], groups[clean], models),
            by_crystal={
                str(g): panel(errors[:, groups == g], groups[groups == g], models)
                for g in sorted(set(groups))
            },
        )
        print(name, {k: round(v["mae"], 5) for k, v in scores[name]["all"]["metrics"].items()})
    out = root / "evaluation/reconstructed.npz"
    np.savez_compressed(out, energies=raw, labels=samples.ORDER, models=("reference", *models))
    result = dict(
        scores=scores,
        checksum=digest(out),
        locks=seals,
        max_local_check=float(worst[0]),
        max_pol_closure=float(worst[1]),
        primary=THREE,
        source=digest(Path(__file__)),
        readouts=digest(Path(readouts.__file__)),
    )
    print(save(out.with_suffix(".json"), result))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "production", "des", "contextual", "organic", "forces", "physical"):
        p.add_argument(key, type=Path)
    run(**vars(p.parse_args()))
