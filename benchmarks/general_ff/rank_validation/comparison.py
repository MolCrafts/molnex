"""Bind all unscored predictions, both selected rank-two arms and the analysis before scoring."""

from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np

from generalization import paired
from native_rank import selection
from nonbonded.identity import digest, read, save
from rank_fit import data as fit
from rank_validation import audit, metrics, native, panel
from rigid_force import references as ref

OFFICIAL = "379ef982f9c9ddfdaaaf4fb9fba1fb96afa3693dc5e22420fa54c6a1e9e1d600"
TABLES = "762a2d3fdc7af75aa3c541d2fdeb81f91172d7abe83776f78de1dab8733ccb78"


def signature():
    return {
        p.stem: digest(p)
        for p in (
            Path(__file__),
            Path(metrics.__file__),
            Path(audit.__file__),
            Path(native.__file__),
            Path(panel.__file__),
            Path(paired.__file__),
            Path(ref.__file__),
        )
    }


def block(root, name, h, rows):
    path = root / "predictions" / (name + ".npz")
    meta = read(path.with_suffix(".json"), h)
    if meta["arrays"] != digest(path) or meta["pairs"] != 512:
        raise ValueError("Changed predictions")
    if name == "byteff":
        if (
            h != OFFICIAL
            or meta["input"] != panel.DESIGN
            or meta["comparison"] != panel.COMPARISON
            or meta["metadata"] != TABLES
            or meta["existing"] != 202
            or meta["geometry"] != digest(Path(panel.__file__))
            or meta["source"] != digest(Path(__file__).with_name("external.py"))
        ):
            raise ValueError("Unverified external data")
        params = read(root / "records/active-official.meta.json", TABLES)
        if digest(root / "records/active-official.json") != params["records"]:
            raise ValueError("ByteFF parameters changed")
        models = ("ff", "pol")
    else:
        models = native.SUITES[name]
        if (
            meta["policy"] != native.signature(name)
            or meta["snapshots"] != len(models) * 1536
            or meta["review"] != digest(Path(native.__file__))
            or meta["pilot"] != panel.pilot(rows)
        ):
            raise ValueError("Unverified native predictions")
    with np.load(path, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["keys"], [r["key"] for r in rows])
        np.testing.assert_allclose(
            data["x_nearest"], np.stack([r["nearest"] for r in rows]), atol=1.0e-10, rtol=0
        )
        out = {}
        for k in models:
            for prefix, shape in (("", (512, 3)), ("f_", (512, 3, 3))):
                v = data[prefix + k]
                metrics.checked(v, shape)
                out[prefix + k] = v
    return out


def assemble(root, model, reference, previous, new):
    rows = panel.pairs(root)
    quality = read(root / "evidence/quality.json", reference)
    if audit.check(root, quality["manifest"]) != quality:
        raise ValueError("Inconsistent quality control")
    proof = read(model / "release/manifest.json", selection.READOUTS["60A"])
    replay = read(model / "results/replay.json", proof["replay"])
    if (
        proof["task"] != "60A"
        or proof["protocol"] != fit.PROTOCOL
        or proof["origin"]["permanent_rank"] != 2
        or replay["choice"] != proof["choice"]
        or proof["freeze"] != digest(model / "evidence/freeze.md")
        or digest(model / "evidence/training.md") != fit.PROTOCOL
        or proof["selection"] != digest(model / "results/selected.json")
    ):
        raise ValueError("Incomplete model freeze")
    for arm, info in proof["tables"].items():
        if info["sha256"] != digest(model / "release" / (arm + ".npy")):
            raise ValueError("Unverified readout")
    stamps = {"30A": previous, "60A": new, "byteff": OFFICIAL}
    values = {}
    for name, h in stamps.items():
        values.update(block(root, name, h, rows))
    lock = dict(
        inputs=panel.DESIGN,
        protocol=panel.COMPARISON,
        quality=reference,
        manifests=stamps,
        releases={k: selection.READOUTS[k] for k in native.SUITES},
        choice=proof["choice"],
        program=signature(),
        seed=metrics.SEED,
        samples=metrics.SAMPLES,
        arms=list(metrics.MODELS),
        primary=list(metrics.PRIMARY),
    )
    return lock, rows, values


def targets(root, quality, rows):
    """Decode signed values only after the comparison authorization has matched."""
    design, _ = panel.inputs(root)
    qm = read(root / "qm/manifest.json", quality["manifest"])
    monomers = read(root / "base/qm/isolated.json", ref.MONO)["records"]
    plan = read(root / "evidence/plan.json", audit.PLAN)
    probe = read(root / "evidence/gpu.json", plan["gpu"])
    original = {(d["key"], d["pose"]): d for d in probe["records"]}
    repeated = []

    @lru_cache(maxsize=None)
    def isolated(name):
        path = root / "base/qm/isolated" / (name + ".json")
        meta = read(path, monomers[name]["file"])
        if meta["name"] != name or meta["input"] != panel.POSES or meta["pilot"] != ref.PILOT:
            raise ValueError("Stale isolated reference")
        return meta["report"]["energy"]

    y = np.empty((512, 3))
    f = np.empty((512, 3, 3))
    for i, (p, r) in enumerate(zip(design["records"], rows, strict=True)):
        k = p["key"]
        stamp = qm["records"][k]
        obj = read(root / "qm" / (k + ".json"), stamp["file"])
        if (
            obj["input"] != panel.DESIGN
            or obj["program"] != plan["solver"]
            or obj["position"] != i
            or obj["key"] != k
            or k != r["key"]
            or obj["pair"] != r["pair"]
            or len(obj["values"]) != 3
        ):
            raise ValueError("Unexpected target identity")
        for j, (g, z) in enumerate(zip(p["poses"], obj["values"], strict=True)):
            ab = [g["a"], g["b"]]
            _, net = ref.validate(z, z, p["basis"], audit.LIMITS)
            if (
                z["key"] != k
                or z["pair"] != r["pair"]
                or z["orientation"] != ab
                or z["pose"] != j
                or z["n"] != r["n"]
                or z["initial"] not in ("fragment", "default")
                or (z["initial"] == "default") != bool(z["initial_failure"])
                or not abs(net - z["translation"]) <= 1.0e-12
                or not 0.0 <= z["translation"] <= stamp["net"]
                or z["cycles"] > stamp["cycles"]
                or z["electron_error"] > stamp["charge"]
                or z["monomers"] != [isolated(s) for s in ab]
            ):
                raise ValueError("Different geometry, orientation, quality or zero")
            y[i, j] = (z["energy"] - sum(z["monomers"])) * ref.KCAL
            if not abs(y[i, j] - z["interaction"]) < 1.0e-8:
                raise ValueError("Unit or isolation error")
            f[i, j] = z["force"]
            if (k, j) in original:
                v = original[k, j]
                repeated.append(
                    dict(
                        energy=abs(v["interaction"] - z["interaction"]),
                        force=float(np.linalg.norm(np.subtract(z["force"], v["force"]))),
                    )
                )
    if len(repeated) != 6:
        raise ValueError("Missing calibration repeat")
    for k in ("energy", "force"):
        np.testing.assert_allclose(
            [v[k] for v in repeated], [s[k] for s in qm["repeats"]], rtol=0, atol=1.0e-12
        )
    return dict(energy=y, force=f)


def run(root, model, quality, previous, new, unlock=None):
    lock, rows, v = assemble(root, model, quality, previous, new)
    form = root / "evidence/locked.json"
    if unlock is None:
        if form.exists():
            raise FileExistsError(form)
        print(save(form, lock))
        return
    if read(form, unlock) != lock:
        raise ValueError("Unsealed comparison")
    out = root / "evaluation"
    out.mkdir(exist_ok=True)
    if (out / "results.json").exists():
        raise FileExistsError("Already scored")
    v.update(targets(root, read(root / "evidence/quality.json", quality), rows))
    scores = metrics.score(v, rows)
    path = out / "all.npz"
    np.savez_compressed(
        path,
        **v,
        keys=np.array([r["key"] for r in rows]),
        nearest=np.stack([r["nearest"] for r in rows]),
    )
    print(scores["tables"]["all"]["all"]["contrasts"][scores["primary"]])
    print(save(out / "results.json", dict(**scores, arrays=digest(path), lock=unlock)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("model", type=Path)
    for k in ("quality", "previous", "new"):
        p.add_argument(k)
    p.add_argument("--unlock")
    run(**vars(p.parse_args()))
