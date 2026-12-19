"""Distance-only input for 27. Never load any holdout energies in this stage."""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from spherical import COULOMB, cross_distances, evaluate, valence_delta

from cross_domain.freeze import OUT as RELEASE
from cross_domain.rescore import Registry, radial, total
from generalization.audit import POSES
from nonbonded.baseline import sites
from nonbonded.descriptors import LIMITS, graph_features, interaction
from nonbonded.identity import digest, read, save
from nonbonded.induction import solve
from nonbonded.sealed import OUT as PREVIOUS

AUDIT = "8ba2c7dd2e29d243ba8fee9cf395053a50fe78dcd339b03187c2ff78d4e58ff6"
R1 = "4a452c94d122d04f04e1fdf67766a166ad643cb45866f7054206ca053efd54b3"


def sources(root):
    status = read(root / "evidence/audit.json", AUDIT)
    if status["r1"] != R1 or status["identity"] != POSES:
        raise ValueError("Invalid graph audit")
    return read(root / "data/poses.json", POSES), read(root / "records/r1.json", R1)["tables"]


def cartesian(orient, pair):
    frames = []
    for f in pair["poses"]:
        a = orient[f["a"]]
        b = orient[f["b"]]
        if a["id"] != pair["left"] or b["id"] != pair["right"]:
            raise ValueError("Ordering")
        frames.append(np.concatenate((np.asarray(a["x"]), np.asarray(b["x"]) + f["shift"])))
    return np.stack(frames)


def terms(a, b, x, *, verify):
    d = cross_distances(x, len(a["z"]))
    qa, sa, va = sites(a, True)
    qb, sb, vb = sites(b, False)
    cloud = ((qa * qb + valence_delta(d, va, vb)) * COULOMB / d).sum((1, 2))
    point = (sa * sb * COULOMB / d).sum((1, 2))
    if verify:
        ref = evaluate(d, dict(a, b7s=a["effective"]), dict(b, b7s=b["effective"]))
        np.testing.assert_allclose(cloud, ref[:, 4], atol=1e-9, rtol=0)
        np.testing.assert_allclose(point, ref[:, 1], atol=1e-9, rtol=0)
    induction = solve(a, b, x, "element", verify=verify)
    data = dict(
        cp=cloud,
        point=point,
        induced=induction[:, 0],
        external=induction[:, 1],
        direct=induction[:, 2],
        pivot=induction[:, 3],
        residual=induction[:, 4],
        nearest=d.min((1, 2)),
    )
    data.update(radial(a, b, d, verify))
    return d, total(data)


def ordered(catalog, ids):
    indices = {}
    offset = 0
    descriptors = []
    for k in ids:
        h, p = graph_features(catalog[k])
        indices[k] = np.arange(offset, offset + len(p), dtype=np.int32)
        offset += len(p)
        descriptors.append((h, p))
    features, prior = (np.concatenate(v) for v in zip(*descriptors, strict=True))
    return indices, features, prior


def stage(root, production, base, previous):
    torch.set_num_threads(1)
    bundle, catalog = sources(root)
    eligible = [(i, p) for i, p in enumerate(bundle["records"]) if p["split"] in {"fit", "dev"}]
    ids = sorted({p[k] for _, p in eligible for k in ("left", "right")})
    if len(eligible) != 4608 or any(bundle["role"][k] == "confirm" for k in ids):
        raise ValueError("Non-training graph")
    cache = Registry(SimpleNamespace(root=previous, base=base, production=production))
    table = {k: cache.get(catalog[k]) for k in ids}
    indices, feat, prior = ordered(table, ids)
    columns = {}
    records = []
    for num, (idx, p) in enumerate(eligible):
        a, b = p["left"], p["right"]
        x = cartesian(bundle["orientations"], p)
        d, out = terms(table[a], table[b], x, verify=True)
        np.testing.assert_allclose(
            out["nearest"], [v["nearest"] for v in p["poses"]], atol=1e-12, rtol=0
        )
        l = indices[a]
        u = indices[b]
        rep, disp = interaction(prior[l], prior[u], d)
        out.update(
            r=d.ravel(),
            l=np.broadcast_to(l[None, :, None], d.shape).ravel(),
            u=np.broadcast_to(u[None, None, :], d.shape).ravel(),
            n=np.full(len(d), len(l) * len(u), np.int32),
            atoms=np.full(len(d), len(l) + len(u), np.int32),
            pair=np.full(len(d), num, np.int32),
            dev=np.full(len(d), p["split"] == "dev", bool),
            original=np.full(len(d), idx, np.int32),
            ratio=np.asarray([v["ratio"] for v in p["poses"]]),
            rep0=rep.sum((1, 2)),
            disp0=disp.sum((1, 2)),
            pol=out["induced"],
        )
        for k, val in out.items():
            columns.setdefault(k, []).append(val)
        records.append(p["pair"])
        if num % 512 == 511:
            print(num + 1, flush=True)
    data = {k: np.concatenate(v) for k, v in columns.items()}
    data.update(features=feat, prior=prior, limits=np.asarray(LIMITS))
    if (
        not all(np.isfinite(v).all() for v in data.values())
        or len(set(records)) != 4608
        or len(data["cp"]) != 13824
        or data["dev"].sum() != 1536
        or data["n"].sum() != len(data["r"])
    ):
        raise ValueError("Invalid table")
    info = dict(
        monomers=len(ids),
        sites=len(prior),
        pairs=len(records),
        frames=len(data["cp"]),
        contacts=len(data["r"]),
        min_distance=float(data["nearest"].min()),
        min_pivot=float(data["pivot"].min()),
        max_residual=float(data["residual"].max()),
        max_encoder_error=cache.maxerr,
    )
    folder = root / "cache"
    folder.mkdir(exist_ok=True)
    out = folder / "contacts.npz"
    np.savez(out, **data)
    meta = dict(
        info=info,
        arrays=digest(out),
        model=R1,
        audit=AUDIT,
        geometry=POSES,
        previous=PREVIOUS,
        release=RELEASE,
        records=records,
        ids=ids,
        code=digest(Path(__file__)),
    )
    print(info, save(folder / "contacts.json", meta))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "production", "base", "previous"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    stage(a.root, a.production, a.base, a.previous)
