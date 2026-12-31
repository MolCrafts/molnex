"""Quantify positive-HOMO cases after sealing the two-conformer choice."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from medium.shards import load
from multiframe import freeze, kernel, latent, moments, replay
from multiframe.direct import NAMES, ledger
from multiframe.training import metric
from nonbonded.identity import digest, read, save
from reference import ELEMENTS

FILES = (
    "f59b083a6b158c8d7fdfaf0b3fd7b24c7d5a7e11e354f69c1c1191231a8f6a87",
    "239f48dfc1d1acf68814aa52b8cb1050968c32f1f2f661e73662980b995fc1b2",
)


def audit(source, work, model_dir):
    base, w = freeze.require(work)
    if base != "r1":
        raise ValueError("Expected an R1-based release")
    rec = read(work / "results/replay.json")
    name = rec["choice"]
    i = kernel.ARMS.index(name)
    j = len(kernel.ARMS) + kernel.BASES.index(base)
    rows, alt = latent.roster(source)
    uids = [r["uid"] for r in rows]
    refs = {k: ledger(source, k, h, uids) for k, h in zip(NAMES, FILES, strict=True)}
    model, _ = load(
        model_dir / "shards/b8m", ELEMENTS, "effective", expected_hash=latent.MODELS[base]
    )
    w0 = latent.weights(model)
    file = work / "results/development.npz"
    if digest(file) != rec["arrays"]:
        raise ValueError("Changed replay file")
    with np.load(file) as a:
        v = a["squared"]
    all_scores = metric(v, names=(*kernel.ARMS, *kernel.BASES))
    suspect = {}
    with ExitStack() as stack:
        grids = {k: moments.panel(source, k, stack) for k in NAMES}
        for r in rows:
            uid = r["uid"]
            meta = [refs[k]["references"][k][uid] for k in NAMES]
            if not any(g["positive_homo"] for g in meta):
                continue
            if any(g["net"] != -1 for g in meta):
                raise ValueError("Unexpected flagged system")
            (q,), b, err = replay.charge_block(model, r, w0, [w])
            obs = replay.grid_scores(source, r, alt, grids, refs, np.stack([q, b]))
            if r["split"] == "dev":
                pos = rec["records"].index(uid)
                np.testing.assert_allclose(obs, v[pos, [i, j]], rtol=0, atol=2e-10)
            stats = metric(obs[None], names=(name, base))
            suspect[uid] = dict(
                role=r["split"],
                atoms=len(q),
                error=err,
                homo=[g["homo"] for g in meta],
                newton=[g["newton"] for g in meta],
                scores={
                    arm: {f: s[f] for f in ("first", "alternate", "score")}
                    for arm, s in stats.items()
                },
            )
    mask = np.array([uid in suspect for uid in rec["records"]])
    if len(suspect) != 14 or np.sum(mask) != 2 or len(mask) != 384:
        raise ValueError("Missing paired cases")
    controls = metric(v[~mask], names=(*kernel.ARMS, *kernel.BASES))
    diff = {k: [all_scores[k]["score"], controls[k]["score"]] for k in controls}
    for k, s in diff.items():
        np.testing.assert_allclose(s[0], rec["scores"][k]["score"], atol=2.0e-9, rtol=0)
    print(diff, flush=True)
    print(
        save(
            work / "evidence/quality.json",
            dict(
                labels=FILES,
                release=freeze.OUT,
                replay=digest(work / "results/replay.json"),
                flagged=suspect,
                development=diff,
                code=digest(Path(__file__)),
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "work", "model_dir"):
        p.add_argument(k, type=Path)
    audit(**vars(p.parse_args()))
