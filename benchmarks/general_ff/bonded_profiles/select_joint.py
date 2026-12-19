"""Blend on two development populations, audit by direct differentiation and lock."""

import subprocess
from pathlib import Path

import numpy as np
import torch

from bonded_profiles import (
    assessment,
    batches,
    capture,
    joint,
    mixture,
    models,
    scan_design,
    scans,
    targets,
)
from bonded_profiles import physics as h
from bonded_profiles import (
    representability as rep,
)
from field_response.common import digest, read, require, save

PLAN = "3290e126408521a0fe536645d327f368f99af3a9eb6a3edb7a0cb0702746ab9e"
PARENT = "03607f488c870aa0eda5d99b49244ae1276655c6e0e0702e9edacf375f5c30ea"
PANEL = "ea735ac0c52af419856c6df25654c738d3759c0c9c183a7918891a3bd931001d"


def endpoints(a):
    run = a.root / "primary"
    state = read(run / "result.json")
    preflight = read(run / "verified.json", state["preflight"])
    require(
        preflight["passed"]
        and preflight["signature"] == joint.signature(a, joint.SETTINGS)
        and state["logs"] == digest(run / "metrics.jsonl"),
        "Changed calibration",
    )
    proof = read(a.root / "records/endpoint.json")
    require(
        proof["stamp"] == state["preflight"]
        and proof["iteration"] == capture.EPOCH
        and proof["protocol"] == digest(a.root / "evidence/mixture.md") == PLAN,
        "Endpoint",
    )
    prior = read(a.spice / "records/lock.json", PARENT)
    require(all(prior[k] == v for k, v in assessment.signature(a.spice).items()), "Primary model")
    return dict(
        primary=(a.spice / "models/primary.pt", prior["models"]["primary.pt"]),
        chosen=(run / "selected.pt", state["model"]),
        late=(a.base / "late.pt", proof["model"]),
    ), state


@torch.inference_mode()
def survey(batch, nets):
    sel, gram, design = batch.stats
    c = {k: batches.predictions(m, batch.inputs, sel)[0].double() for k, m in nets.items()}
    # All force and energy residuals are affine in these coefficients.
    v = torch.stack(list(c.values()), dim=2)
    u = torch.bmm(design.double(), v)
    cov = torch.stack(
        (v.transpose(1, 2).bmm(gram.double().bmm(v)), u.transpose(1, 2).bmm(u)), dim=1
    )
    return cov.numpy()


def score(v, w):
    y = np.einsum("ntij,i,j->nt", v, w, w)
    require(np.isfinite(y).all() and np.min(y) > -1e-3, "Invalid quadratic")
    return dict(mean=np.sqrt(y.clip(0)).mean(axis=0).tolist())


def screen(a, items, state):
    nets = {k: models.network(path, token) for k, (path, token) in items.items()}
    data = joint.prepare(a, "dev", joint.SETTINGS.batch)
    cov = {k: np.concatenate([survey(b, nets) for b in v]) for k, v in data.items()}
    controls = state["initial"]
    results = []
    for j, name in enumerate(nets):
        for i in [0] if not j else range(1, 21):
            alpha = i / 20
            w = np.zeros(3)
            w[0] = 1 - alpha
            w[j] += alpha
            measurements = {k: score(v, w) for k, v in cov.items()}
            if j == 0 or (j == 1 and alpha == 1):
                np.testing.assert_allclose(
                    joint.scores(measurements),
                    joint.scores(controls if not j else state["best"]),
                    rtol=0,
                    atol=2e-5,
                )
            value, ok = joint.decision(measurements, controls)
            weights = {k + ".pt": float(f) for k, f in zip(nets, w, strict=True) if f}
            results.append(
                dict(name=name, fractions=weights, means=measurements, score=value, accepted=ok)
            )
    eligible = [r for r in results if r["accepted"]]
    best = (
        min(eligible, key=lambda r: (r["score"], len(r["fractions"]), r["name"] != "chosen"))
        if eligible
        else results[0]
    )
    print(best, flush=True)
    return best, results


def direct(a, nets, tables, goal):
    result = {}
    for key, d in [
        ("spice", targets.Targets(a.spice, a.spice_cache, "dev")),
        ("scan", scans.Scans(a.scan, a.scan_cache, "dev")),
    ]:
        graphs = models.graphs([r["smiles"] for r in d.rows], a.weights, tables[0])
        filtered, full = [], []
        excluded = frames = 0
        for i, (_, g) in enumerate(graphs):
            x, e, f = d[i]
            require(np.array_equal(d.rows[i]["z"], g.z), "Mapping")
            y, z = h.evaluate(g, x, models.predict(nets, g))
            full.append(assessment.errors(e, f, (y, z)))
            keep = h.label_quality(x, f)
            excluded += int((~keep).sum())
            frames += len(e)
            if keep.sum() >= 5:
                filtered.append(assessment.errors(e[keep], f[keep], (y[keep], z[keep])))
        # assessment.errors is [energy, force]. The packed loss is [force, energy].
        require(assessment.ORDER == ("energy", "force_component"), "Order")
        actual = np.mean(filtered, axis=0)[::-1]
        np.testing.assert_allclose(actual, goal[key]["mean"], atol=4e-5, rtol=0)
        result[key] = dict(
            graphs=len(full),
            frames=frames,
            flagged=excluded,
            eligible=len(filtered),
            mean=actual.tolist(),
            all=np.mean(full, axis=0)[::-1].tolist(),
            fields=["force_component", "energy"],
        )
        print(key, result[key], flush=True)
    return result


def bind(a):
    torch.set_num_threads(1)
    records = a.root / "records"
    folder = a.root / "models"
    folder.mkdir(exist_ok=True)
    require(
        not (records / "lock.json").exists() and not (a.scan / "records/lock.json").exists(),
        "Already locked",
    )
    items, state = endpoints(a)
    best, grid = screen(a, items, state)
    spec = dict(fractions=best["fractions"], models={})

    def sync(path, name, h):
        target = folder / name
        subprocess.run(["rsync", "-pc", "--", str(path), str(target)], check=True)
        require(digest(target) == h, "Transfer")

    for key in best["fractions"]:
        path, token = items[Path(key).stem]
        sync(path, key, token)
        spec["models"][key] = token
    tables = models.pair_tables(a.lj)
    sync(a.lj, "contact.json", digest(a.lj))
    nets = mixture.networks(folder, spec)
    check = direct(a, nets, tables, best["means"])
    choices = rep.choose(
        rep.geometry(a.spice, a.spice_cache, "dev", a.weights, tables[0], nets, 192), tables[1]
    )
    spec.update(settings=choices["selection"])
    selected = save(
        records / "selection.json",
        dict(
            protocol=PLAN,
            candidates={k: v[1] for k, v in items.items()},
            grid=grid,
            choice=best,
            direct=check,
            geometry=choices["graphs"],
            frames=choices["frames"],
            projections=choices["selection"],
        ),
    )
    final = save(folder / "settings.json", spec)
    require(digest(a.scan / "records/scans-46.json") == PANEL, "Changed confirmation panel")
    token = save(
        records / "lock.json",
        dict(
            parent=PARENT,
            program=digest(__file__),
            mixture=digest(mixture.__file__),
            result=digest(a.root / "primary/result.json"),
            selection=selected,
            table=final,
            lj=digest(a.lj),
            **spec,
        ),
    )
    print(
        token,
        save(
            a.scan / "records/lock.json",
            dict(
                held=PANEL,
                models={"140": PARENT, "144": token},
                plan=digest(a.scan / "evidence/spec.md"),
                program=digest(scans.__file__),
            ),
        ),
    )


if __name__ == "__main__":
    bind(scan_design.arguments(__doc__).parse_args())
