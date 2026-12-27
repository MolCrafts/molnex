"""Matched single-core graph-to-table timing with a common order and atom budget.

Invoke once per environment. Coordinates and electrostatic targets are not used.
Timed forward passes return Tensor dictionaries; conversion and validation are
always outside the timer.
"""

from __future__ import annotations

import argparse
import gc
import os
import platform
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from nonbonded.identity import digest, hashtext, read, save

MANIFEST = "e6198dec65f447ba45add347864947486a25f86da26e864617f7df72415f9d96"
SPEC = "2ca14f946d606096822b9bd2929169d5596090397527f27ef03fcd28b4fc198b"
HCNO = (1, 6, 7, 8)
REPEATS = 4
BUDGET = 512
CPU = 384


def roster(root, external):
    if os.sched_getaffinity(0) != {CPU} or digest(root / "evidence/export.md") != SPEC:
        raise ValueError("Benchmark configuration")
    m = read(external / "records/catalog-official.meta.json", MANIFEST)
    cat = read(external / "records/catalog.json", m["catalog"])
    keys = [
        k
        for k, v in cat.items()
        if any(s.startswith("independent/") for s in v["frames"])
        and 19 <= len(v["z"]) <= 34
        and set(v["z"]) <= set(HCNO)
    ]
    if len(keys) != 718:
        raise ValueError("Input set")
    selected = sorted(keys, key=lambda k: hashtext("33-native|" + k))[:128]
    records = [
        dict(uid=k, **{t: cat[k][t] for t in ("z", "bonds", "smiles", "net")}) for k in selected
    ]
    return records, m


def blocks(rows):
    plan = []
    total = 0
    for i, r in enumerate(rows):
        n = len(r["z"])
        if not total or total + n > BUDGET:
            plan.append([])
            total = 0
        plan[-1].append(i)
        total += n
    return plan


def approved(invocation, expected):
    if invocation.keys() != expected.keys():
        raise ValueError("Static fields")
    err = {}
    for k, v in invocation.items():
        y = expected[k]
        if y.shape != v.shape or not np.isfinite(v).all():
            raise ValueError(k)
        err[k] = float(np.max(abs(v - y), initial=0.0))
    return err


def flatten(items):
    if any(set(r) != set(items[0]) for r in items):
        raise ValueError("Changed static fields")
    return {
        k: torch.cat([r[k] for r in items], 0).detach().cpu().double().numpy() for k in items[0]
    }


def measured(fn):
    gc.collect()
    start = time.perf_counter()
    values = fn()
    return values, time.perf_counter() - start


def audit(obs, ref, rtol, atol):
    gaps = approved(obs, ref)
    for k in ref:
        np.testing.assert_allclose(obs[k], ref[k], rtol=rtol, atol=atol, err_msg=k)
    return gaps


def local(rows, plan, production):
    from chemistry import features, mapped_mol
    from medium.batch import pack
    from medium.shards import load
    from multiframe.latent import MODELS
    from predict import graph
    from reference import ELEMENTS

    def load_local(elements, profile):
        return load(production / "shards/b8m", elements, profile, expected_hash=MODELS["r1"])

    gs, prepare = measured(lambda: [graph(r["z"], features(mapped_mol(r["smiles"]))) for r in rows])
    for r, g in zip(rows, gs, strict=True):
        if (
            g["pairs"].tolist() != r["bonds"]
            or g["formal"].sum().item() != r["net"]
            or g["z"].tolist() != r["z"]
        ):
            raise ValueError("Topology mismatch")
    packed, stack = measured(lambda: [pack([gs[i] for i in take]) for take in plan])

    def cast(g):
        return {k: v.float() if torch.is_floating_point(v) else v for k, v in g.items()}

    small = [cast(g) for g in gs], [cast(g) for g in packed]

    def predict(net, data):
        t = net(data, reference=True)
        return {"q": t["effective"], **t.get("physical", {})}

    full, _ = load_local(ELEMENTS, "joint")
    ref = flatten([predict(full, g) for g in gs])
    del full
    refs = {}
    models = {}
    metrics = {}
    for k, domain, profile in (
        ("all", ELEMENTS, "effective"),
        ("sliced", HCNO, "effective"),
        ("joint", HCNO, "joint"),
        ("single", HCNO, "effective"),
    ):
        net, info = load_local(domain, profile)
        single = k == "single"
        models[k] = (net.float() if single else net, small if single else (gs, packed))
        refs[k] = ref if profile == "joint" else {"q": ref["q"]}
        metrics[k] = dict(
            retained=info["retained"],
            profile=profile,
            elements=domain,
            precision=str(next(net.parameters()).dtype),
        )
    return models, refs, metrics, predict, dict(prepare=prepare, pack=stack, origin=MODELS["r1"])


def upstream(rows, plan, external, h):
    import official
    from byteff2.data import GraphData, collate_data

    prov = official.provenance(external)
    if any(
        prov[k] != h[k] for k in ("commit", "release", "code", "assets", "torch", "numpy", "rdkit")
    ):
        raise ValueError("Changed assets")
    meta = official.load()
    original = read(external / "records/catalog-official.json", h["records"])
    gs, prepare = measured(
        lambda: [
            GraphData(
                r["uid"], r["smiles"], record_nonbonded_all=False, confdata=None, max_n_confs=1
            )
            for r in rows
        ]
    )
    for r, g in zip(rows, gs, strict=True):
        official.check_mapping(r, g)
    packed, stack = measured(lambda: [collate_data([gs[i] for i in take]) for take in plan])
    for batch, ix in zip(packed, plan, strict=True):
        if (batch.node_features[:, 0] + 1).tolist() != [z for k in ix for z in rows[k]["z"]]:
            raise ValueError("Wrong batch order")
    refs = {}
    models = {}
    metrics = {}
    for name, attributes in meta.items():
        refs[name] = {
            k: np.concatenate([original[r["uid"]][name]["params"][k] for r in rows])
            for k in official.FIELDS[name]
        }
        members = attributes["parameters"]
        metrics[name] = dict(
            retained=sum(members),
            members=members,
            elements=attributes["elements"],
            precision="torch.float32",
        )
        models[name] = (name, (gs, packed))

    def predict(name, data):
        result = official.MODELS[name][0](data, skip_ff=True, do_patch=False)["ff_parameters"]
        return {k: result[key].flatten() for k, key in official.FIELDS[name].items()}

    return models, refs, metrics, predict, dict(prepare=prepare, pack=stack, origin=MANIFEST)


def time_series(items):
    times = [t["seconds"] for t in items]
    return dict(
        ms_per_graph=statistics.median(times) * 1000 / 128,
        ms_per_graph_range=[min(times) * 1000 / 128, max(times) * 1000 / 128],
        graphs_per_second=128 / statistics.median(times),
        runs=items,
    )


@torch.no_grad()
def run(root, external, production, mode):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    rows, h = roster(root, external)
    plan = blocks(rows)
    gp = "static charges and released nonbonded outputs"
    models, refs, metrics, predict, origin = (
        local(rows, plan, production) if mode == "local" else upstream(rows, plan, external, h)
    )
    seq = [(m, i) for m in models for i in range(2)]
    runs = {(m, i): [] for m, i in seq}
    for epoch in range(REPEATS + 1):
        for key, i in seq if epoch % 2 == 0 else seq[::-1]:
            net, sets = models[key]

            def forward(net=net, group=sets[i]):
                return [predict(net, g) for g in group]

            raw, elapsed = measured(forward)
            obs = flatten(raw)
            tol = 1e-10 if mode == "local" and key != "single" else 1.0e-5
            gap = audit(obs, refs[key], tol, tol)
            if obs["q"].shape != (sum(len(r["z"]) for r in rows),):
                raise ValueError("Charge shape")
            charges = np.split(obs["q"], np.cumsum([len(r["z"]) for r in rows])[:-1])
            drift = max(abs(float(c.sum()) - r["net"]) for r, c in zip(rows, charges, strict=True))
            if not drift < tol:
                raise ValueError(("Nonconserved charges", drift))
            print(epoch, key, i, round(elapsed, 5), max(gap.values()), drift, flush=True)
            if epoch:
                runs[key, i].append(dict(seconds=elapsed, errors=gap, net=drift))
            del raw, obs
    for k in metrics:
        metrics[k].update(
            individual=time_series(runs[k, 0]),
            packed=time_series(runs[k, 1]),
            columns=list(refs[k]),
        )
    cfg = dict(
        sha=MANIFEST,
        protocol=SPEC,
        source=digest(Path(__file__)),
        model_fields=gp,
        records=[r["uid"] for r in rows],
        plan=plan,
        natoms=sum(len(r["z"]) for r in rows),
        atom_limit=BUDGET,
        repeats=REPEATS,
        affinity=CPU,
        threads=torch.get_num_threads(),
        torch=str(torch.__version__),
        numpy=np.__version__,
        python=platform.python_version(),
    )
    print(
        save(
            root / "evidence" / ("offline-" + mode + ".json"),
            dict(config=cfg, setup=origin, results=metrics),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "external", "production"):
        p.add_argument(k, type=Path)
    p.add_argument("mode", choices=("local", "upstream"))
    run(**vars(p.parse_args()))
