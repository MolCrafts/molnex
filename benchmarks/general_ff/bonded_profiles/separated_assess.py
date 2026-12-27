"""Distinguish transfer to unseen poses from agreement with the quantum reference."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch

from bonded_profiles import assessment, comparison, models, moment_data, scans, separated, targets
from bonded_profiles import moment_projection as mp
from bonded_profiles import physics as h
from bonded_profiles import projection as p
from bonded_profiles import representability as rep
from bonded_profiles import separated_select as select
from field_response.common import digest, read, require, save

VARIANTS = ("standard", "moments", "separated")


def indices(rows):
    old = rep.sample(rows, 384)
    fresh = rep.sample(rows, 896)[384:]
    require(
        len(fresh) == len({rows[i]["group"] for i in fresh}) == 512
        and not ({rows[i]["group"] for i in old} & {rows[i]["group"] for i in fresh}),
        "Repeated graphs",
    )
    return fresh


def identity(rows, ids):
    return hashlib.sha256("".join(rows[i]["uid"] + "\n" for i in ids).encode()).hexdigest()


def calibrated(g, c, x, profile, settings, alt, net, config, rule):
    v, z, _ = p.project(g, c, profile, alt, settings)
    standard = p.refine(v, x, z, profile, h.evaluate(g, x, c))
    _, moments, _ = mp.project(g, c, profile, alt, settings, net, config, x)
    _, trial, _ = separated.project(g, c, profile, alt, settings, net, rule, x)
    return v, dict(standard=standard, moments=moments, separated=trial)


def bootstrap(numerator, denominator):
    rng = np.random.default_rng(154)
    x, y = np.asarray(numerator)[:, -1], np.asarray(denominator)[:, -1]
    require(y.mean() > 0 and np.all(x >= y - 1e-6), "Incorrect least-squares limit")
    estimates = []
    for _ in range(64):
        ix = rng.integers(len(x), size=(64, len(x)))
        estimates.extend(x[ix].mean(1) / y[ix].mean(1))
    return np.quantile(estimates, [0.025, 0.975]).tolist()


def fidelity(a, loaded):
    net, nets, table, alt, config, rule = loaded
    tag, key = a.readout, a.profile
    profile = h.PROFILES[key]
    branches, settings = nets[tag]
    opts = p.Settings(**settings[key])
    cache = moment_data.Coordinates(a.spice, a.base, "confirmation").load()
    ids = indices(cache.rows)
    graphs = models.graphs([cache.rows[i]["smiles"] for i in ids], a.weights, table)
    values = {k: [] for k in (*VARIANTS, "bound")}
    frames = 0
    for j, (i, (_, g)) in enumerate(zip(ids, graphs, strict=True)):
        require(np.array_equal(cache.rows[i]["z"], g.z), "Graph map changed")
        x = cache[i]
        c = models.predict(branches, g)
        v, options = calibrated(g, c, x[::2], profile, opts, alt, net, config, rule)
        test = x[1::2]
        ref = h.evaluate(g, test, c)
        for name, y in options.items():
            values[name].append(p.metrics(ref, h.evaluate(v, test, y, profile)))
        lower, _ = p.floor(v, test, options["standard"], profile, ref)
        require(all(lower[-1] <= values[k][-1][-1] + 1e-6 for k in VARIANTS), "Invalid lower bound")
        values["bound"].append(lower)
        frames += len(test)
        if not (j + 1) % 64:
            print(tag, key, j + 1, flush=True)
    stats = {k: rep.stats(x) for k, x in values.items()}
    ratios = {k: stats[k]["mean"][-1] / stats["bound"]["mean"][-1] for k in VARIANTS}
    deltas = {k: assessment.paired(values["separated"], values[k]) for k in VARIANTS[:-1]}
    print(tag, key, ratios, deltas["moments"], flush=True)
    return dict(
        graphs=len(ids),
        frames=frames,
        profile=key,
        readout=tag,
        fields=rep.FIELDS,
        metrics=stats,
        ratio=ratios,
        deltas=deltas,
        passes=ratios["separated"] <= 1.25,
        improves=deltas["moments"]["mean"][-1] < 0,
        interval=bootstrap(values["separated"], values["bound"]),
        roster=identity(cache.rows, ids),
        geometry=cache.record["arrays"]["x.npy"],
    )


def measured(a):
    folder = a.experiment / "records"
    proof = {}
    for tag in select.ORDER:
        path = folder / ("loss-" + tag + ".json")
        d = read(path)
        require(
            d["graphs"] == 512
            and d["program"] == digest(__file__)
            and d["lock"] == a.lock
            and d["readout"] + "-" + d["profile"] == tag,
            "Wrong fidelity arm",
        )
        proof[tag] = d
    require(
        len({(v["frames"], v["roster"], v["geometry"]) for v in proof.values()}) == 1
        and any(v["improves"] for v in proof.values()),
        "Incompatible arms or no improvement",
    )
    return proof


def physical(a, loaded):
    checks = measured(a)
    net, nets, table, alt, config, rule = loaded
    tag = a.readout
    branches, options = nets[tag]
    if a.mode == "spice":
        cache = targets.Targets(a.spice, a.base, "confirmation")
        stamp = digest(a.spice / "records/confirmation-target.json")
        ids = indices(cache.rows)
        require(identity(cache.rows, ids) == checks[tag + "-gaff2"]["roster"], "Different sample")
    else:
        cache = scans.Scans(a.scan, a.scan_base, "confirmation")
        stamp = digest(a.scan / "records/confirmation-targets.json")
        ids = list(range(len(cache.rows)))
        require(len(ids) == 1024, "Incomplete torsion control")
    control = read(a.scan / "records" / (a.mode + "-comparison.json"))
    require(
        control["targets"] == stamp and control["program"] == digest(comparison.__file__),
        "Changed previous controls",
    )
    records = []
    fidelity = {key: {k: [] for k in VARIANTS} for key in rep.PROFILES}
    graphs = models.graphs([cache.rows[i]["smiles"] for i in ids], a.weights, table)
    for j, (i, (_, g)) in enumerate(zip(ids, graphs, strict=True)):
        row = cache.rows[i]
        require(np.array_equal(row["z"], g.z), "Wrong atom order")
        x, e, f = cache[i]
        c = models.predict(branches, g)
        cal, test = x[::2], x[1::2]
        ref = h.evaluate(g, test, c)
        result = {"internal": comparison.errors(e[1::2], f[1::2], ref)}
        for key in rep.PROFILES:
            profile = h.PROFILES[key]
            opts = p.Settings(**options[key])
            v, candidates = calibrated(g, c, cal, profile, opts, alt, net, config, rule)
            for label, y in candidates.items():
                prediction = h.evaluate(v, test, y, profile)
                result[key + "-" + label] = comparison.errors(e[1::2], f[1::2], prediction)
                fidelity[key][label].append(p.metrics(ref, prediction))
        records.append((row["uid"], len(test), result))
        if not (j + 1) % 128:
            print(tag, a.mode, j + 1, flush=True)
    replay = {key: {k: rep.stats(v) for k, v in data.items()} for key, data in fidelity.items()}
    if a.mode == "spice":
        for key in rep.PROFILES:
            for m in VARIANTS:
                ref = checks[tag + "-" + key]["metrics"][m]
                for field, val in replay[key][m].items():
                    np.testing.assert_allclose(val, ref[field], atol=1e-9, rtol=0)
    methods = ["internal", *(key + "-" + k for key in rep.PROFILES for k in VARIANTS)]
    pairs = [
        (key + "-separated", other)
        for key in rep.PROFILES
        for other in ("internal", key + "-standard", key + "-moments")
    ]
    stats = comparison.summary(records, methods, pairs)
    return dict(
        targets=stamp,
        readout=tag,
        retrospective=True,
        fields=comparison.FIELDS,
        roster=identity(cache.rows, ids),
        fidelity=replay,
        **stats,
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    cli = select.arguments(__doc__)
    cli.add_argument("mode", choices=("loss", "spice", "scan"))
    cli.add_argument("readout", choices=comparison.VERSIONS)
    cli.add_argument("--profile", choices=rep.PROFILES)
    cli.add_argument("--scan-base", type=Path)
    cli.add_argument("--lock", required=True)
    a = cli.parse_args()
    require(
        bool(a.profile) == (a.mode == "loss") and bool(a.scan_base) == (a.mode == "scan"),
        "Incorrect inputs",
    )
    file = "-".join(k for k in (a.mode, a.readout, a.profile) if k) + ".json"
    path = a.experiment / "records" / file
    require(not path.exists(), "Already compared")
    loaded = select.load(a, a.lock)
    result = (fidelity if a.mode == "loss" else physical)(a, loaded)
    print(save(path, dict(program=digest(__file__), lock=a.lock, **result)), flush=True)
