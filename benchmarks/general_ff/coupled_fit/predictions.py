"""Lock all paired gas-phase predictions before loading the shared 64 holdout ledger."""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from coupled_fit import baseline, cache, fields, freeze, kernel, profiles, replay
from fixed_fit import publish
from fixed_fit.contract import digest, read, require, save
from medium_contacts import panel
from medium_fit import confirm as prior
from medium_fit import freeze as earlier
from medium_fit import reference
from rank_coulomb import predictions as electro
from rank_validation import metrics

BRANCHES = {"s78r2": "static", "p78r2": "mutual"}
DIAGNOSTICS = {
    kind + "_" + m: tag + "_" + m
    for kind, tag in (("shift60", "shift60"), ("shift65", "shift65"), ("control78", "control"))
    for m in kernel.MODES
}
MODELS = (*prior.MODELS, *BRANCHES, *DIAGNOSTICS)


def verified(root, large, contacts, fitted, old):
    h, values, rows = prior.approved(large, contacts, old)
    manifest = publish.header(root, fitted, kernel.NAME)
    result = read(root / "results/replay.json", manifest["replay"])
    ready = read(root / "evidence/readiness.json", result["readiness"])
    require(
        manifest["origin"] == freeze.origin(ready)
        and h["release"] == ready["compare"] == result["compare"]
        and manifest["choice"] == result["choice"] == replay.paired.winners(result["scores"])
        and manifest["protocol"]
        == result["protocol"]
        == fields.SPEC
        == digest(root / "evidence/training.md")
        and result["program"] == digest(Path(replay.__file__))
        and result["arrays"] == digest(root / "results/development.npz")
        and manifest["freeze"] == digest(root / "evidence/freeze.md")
        and result["common"]
        == replay.decision(
            result["choice"], result["scores"], replay.original_criterion(large, h["release"])
        )
        and result["eligible"] == {m: v["passed"] for m, v in result["common"].items()},
        "Different matched release",
    )
    return h, values, rows, manifest, result


def engine(root, native, settings, prior_lock):
    meta, outputs = baseline.artifact(root / "records", "native-confirm-joint", native)
    sign = meta["signature"]
    require(
        sign["profile"] == settings
        and sign["spec"] == fields.SPEC
        and sign["split"] == "confirm"
        and sign["mode"] == "joint"
        and sign["numbers"] == list(range(384))
        and sign["engine"] == cache.ENGINE
        and sign["program"] == cache.RUNNER
        and sign["sections"] == cache.ACCELERATOR
        and meta["pairs"] == prior_lock["pairs"]
        and meta["keys"] == prior_lock["keys"]
        and meta["graphs"] == 128
        and meta["network_calls_per_step"] == 0
        and set(meta["results"]) == {f"{m}-{i:04d}" for m in kernel.MODES for i in range(384)}
        and meta["frames"] == 2304
        and meta["errors"]["energy"] < 1e-5
        and meta["errors"]["interaction"] < 1e-5
        and meta["errors"]["force"] < 1e-4
        and meta["errors"]["body_force"] < 1e-4,
        "Incomplete native replay",
    )
    return meta, outputs


def lock(root, large, contacts, static, weights, fitted, old, native, standalone):
    torch.set_num_threads(1)
    h, values, rows, manifest, result = verified(root, large, contacts, fitted, old)
    release = manifest["origin"]["static"]["weights"]
    args = SimpleNamespace(
        root=root, static=static, weights=weights, mode="joint", release=release, fitted=fitted
    )
    doc, entries, ids = reference.roster(large, contacts, "confirm")
    require(rows == [r for _, r in entries] and len(ids) == 128, "Different comparison order")
    elements = sorted({z for k in ids for z in doc["monomers"][k]["z"]})
    gen = profiles.Generator(args, elements)
    checked, native_values = engine(root, native, gen.info, h)
    _, static_values = electro.reference(static, release, standalone)
    mats = dict(gen.matrices)
    for mode in kernel.MODES:
        mats["shift60_" + mode] = gen.original[mode]
        mats["shift65_" + mode] = earlier.recover(large, mode, h["release"])[0]
    cache0 = {k: gen.scalar(doc["monomers"][k]["smiles"], mats) for k in ids}
    require(len(gen.cache) == 128, "Wrong graph count")
    out = []
    for row in rows:
        coords = panel.cartesian(doc, row, True)
        obs, q = reference.pair(cache0[row["left"]], cache0[row["right"]], coords)
        require(q["minimum_eigenvalue"] > 0 and q["residual"] < 1e-10, "Invalid response")
        out.append(obs)
    calc = {k: np.concatenate([v[k] for v in out]) for k in out[0]}
    cp = static_values["energy"][:, electro.MODELS.index(fields.BRANCH)]
    err = float(abs(cp - calc["cp"]).max())
    require(err < 1e-7, "Static and matched readouts differ")
    for k, mode in (BRANCHES | DIAGNOSTICS).items():
        for prefix, shape, limit in (("", (384, 3), 1e-5), ("f_", (384, 3, 3), 1e-4)):
            name = prefix + mode
            if k in BRANCHES:
                np.testing.assert_allclose(native_values[name], calc[name], atol=limit, rtol=0.0)
            data = native_values[name] if k in BRANCHES else calc[name]
            values[prefix + k] = data.reshape(shape)
            metrics.checked(values[prefix + k], shape)
    dst = root / "evaluation/predictions.npz"
    require(
        not dst.exists()
        and not (root / "evaluation/results.json").exists()
        and not (large / "evaluation/results.json").exists(),
        "Prediction lock already evaluated",
    )
    dst.parent.mkdir(exist_ok=True)
    np.savez(dst, **values)
    receipt = dict(
        program=digest(Path(__file__)),
        models=MODELS,
        protocol=fields.SPEC,
        prior=old,
        release=fitted,
        standalone=standalone,
        native=native,
        errors=checked["errors"],
        graph=gen.info,
        parity=err,
        indices=h["indices"],
        pairs=h["pairs"],
        keys=h["keys"],
        common=result["common"],
        eligible=result["eligible"],
        arrays=digest(dst),
    )
    print(save(dst.with_suffix(".json"), receipt))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "large", "contacts", "static", "weights"):
        p.add_argument(name, type=Path)
    for name in ("fitted", "old", "native", "standalone"):
        p.add_argument(name)
    lock(**vars(p.parse_args()))
