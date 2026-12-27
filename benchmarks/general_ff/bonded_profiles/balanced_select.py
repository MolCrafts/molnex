"""Lock one table using only development energies and forces from both domains."""

from __future__ import annotations

import subprocess
from itertools import combinations

import numpy as np
import torch

from bonded_profiles import assessment, balanced, joint, mixture, models, scans, targets
from bonded_profiles import physics as h
from field_response.common import digest, read, require, save


def pool(a):
    folder = a.experiment / "records"
    sig = balanced.identity(a)
    start = read(folder / "preflight.json")
    require(
        start["identity"] == sig and start["checks"]["exact_resume"], "Inconsistent training inputs"
    )
    key = digest(folder / "preflight.json")
    sources = {k: (a.root / "models" / k, v) for k, v in sig["reference"].items()}
    for name, (_, _, cfg) in balanced.RECIPES.items():
        rec = read(folder / (name + ".json"))
        require(
            rec["epochs"] == cfg.iterations
            and rec["stamp"] == dict(preflight=key, run=name)
            and set(rec["models"]) == {"b" + name + t + ".pt" for t in "fe"},
            "Missing trained endpoint",
        )
        for k, v in rec["models"].items():
            sources[k] = (a.scratch / k, v)
    return sources, start["reference"], key


def choices(names):
    for name in names:
        if name.startswith("b"):
            yield {name: 1.0}
    for left, right in combinations(names, 2):
        if not left.startswith("b") and not right.startswith("b"):
            continue
        for i in range(1, 20):
            yield {left: (20 - i) / 20, right: i / 20}


def judge(stats, baseline):
    ratio = joint.scores(stats) / joint.scores(baseline)
    tail = np.array([np.divide(stats[k]["p95"], baseline[k]["p95"]) for k in balanced.DOMAINS])
    mean = float(ratio.mean())
    tests = dict(means=bool((ratio <= 1).all()), gain=mean <= 0.99, p95=bool((tail <= 1.03).all()))
    return dict(
        accepted=all(tests.values()),
        score=mean,
        checks=tests,
        ratios=ratio.tolist(),
        tails=tail.tolist(),
    )


def decide(data, nets, base):
    names = sorted(nets)
    cov = balanced.survey(data, {k: nets[k] for k in names})
    old = balanced.measure(cov, [{"late.pt": 0.75, "primary.pt": 0.25}.get(k, 0.0) for k in names])
    for d in balanced.DOMAINS:
        for k in ("mean", "p95", "worst"):
            np.testing.assert_allclose(old[d][k], base[d][k], atol=1e-7, rtol=0)
    candidates = []
    for spec in choices(names):
        v = balanced.measure(cov, [spec.get(k, 0.0) for k in names])
        candidates.append(dict(fractions=spec, metrics=v, **judge(v, base)))
    require(len(candidates) == 844, "Changed grid size")
    candidates.sort(
        key=lambda row: (
            not row["accepted"],
            row["score"],
            len(row["fractions"]),
            tuple(row["fractions"].items()),
        )
    )
    endpoints = [r for r in candidates if len(r["fractions"]) == 1]
    return candidates[0], dict(
        selected=candidates[0],
        endpoints=endpoints,
        choices=len(candidates),
        passing=sum(r["accepted"] for r in candidates),
    )


def direct(a, nets, expected):
    """Rebuild the selected graph potential from scratch. No design arrays enter this check."""
    table = models.pair_tables(a.lj)[0]
    out = {}
    for key, d in [
        ("spice", targets.Targets(a.spice, a.spice_cache, "dev")),
        ("scan", scans.Scans(a.scan, a.scan_cache, "dev")),
    ]:
        graphs = models.graphs([r["smiles"] for r in d.rows], a.weights, table)
        filtered = []
        all_values = []
        prior = []
        frames = flags = 0
        for i, (_, g) in enumerate(graphs):
            x, e, f = d[i]
            require(d.rows[i]["z"] == g.z.tolist(), "Changed map")
            y, z = h.evaluate(g, x, models.predict(nets, g))
            all_values.append(assessment.errors(e, f, (y, z))[::-1])
            keep = h.label_quality(x, f)
            frames += len(e)
            flags += int((~keep).sum())
            if keep.sum() >= 5:
                filtered.append(assessment.errors(e[keep], f[keep], (y[keep], z[keep]))[::-1])
                prior.append(
                    assessment.errors(e[keep], f[keep], h.evaluate(g, x[keep], h.prior(g)))[::-1]
                )
        actual = balanced.statistics_of(np.asarray(filtered))
        for k, tol in (("mean", 5e-5), ("p95", 0.0005), ("worst", 0.0005)):
            np.testing.assert_allclose(actual[k], expected[key][k], rtol=0, atol=tol)
        out[key] = dict(
            graphs=len(d.rows),
            frames=frames,
            flagged=flags,
            eligible=actual,
            all=balanced.statistics_of(np.asarray(all_values)),
            prior=balanced.statistics_of(np.asarray(prior)),
        )
        print(key, out[key], flush=True)
    return out


def select(a):
    torch.set_num_threads(1)
    folder = a.experiment / "models"
    path = a.experiment / "records/lock.json"
    require(not path.exists(), "Already selected")
    sources, baseline, stamp = pool(a)
    nets = {k: models.network(*v) for k, v in sources.items()}
    dev = joint.prepare(a, "dev", 64)
    chosen, results = decide(dev, nets, baseline)
    del dev
    print("top", chosen, results["passing"], flush=True)
    old = read(a.root / "records/lock.json", balanced.PARENT)
    params = dict(fractions=chosen["fractions"], models={}, settings=old["settings"])

    def transfer(source, token):
        dest = folder / source.name
        require(
            digest(source) == token and (not dest.exists() or digest(dest) == token),
            "Conflicting model",
        )
        subprocess.run(["rsync", "-pc", "--", str(source), str(dest)], check=True)
        require(digest(dest) == token, "Transfer failed")

    for key in params["fractions"]:
        source, token = sources[key]
        transfer(source, token)
        params["models"][key] = token
    transfer(a.lj, old["lj"])
    restored = mixture.networks(folder, params)
    raw = direct(a, restored, chosen["metrics"])
    again = judge({k: v["eligible"] for k, v in raw.items()}, baseline)
    require(again["checks"] == chosen["checks"], "Direct evaluation changed the decision")
    settings = folder / "settings.json"
    if settings.exists():
        require(read(settings) == params, "Settings already differ")
    else:
        save(settings, params)
    receipt = dict(
        preflight=stamp,
        program=digest(__file__),
        parent=balanced.PARENT,
        candidates={k: v[1] for k, v in sources.items()},
        development=results,
        reference=baseline,
        fields=["force_component", "energy"],
        direct=raw,
        passed=chosen["accepted"],
        table=digest(settings),
        mixture=digest(mixture.__file__),
        lj=old["lj"],
        **params,
    )
    print(save(path, receipt), flush=True)


if __name__ == "__main__":
    select(balanced.args(__doc__).parse_args())
