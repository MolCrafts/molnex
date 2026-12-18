"""Preregistered 27, 30 and 31 endpoints. Independent panels remain separate."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from generalization import evaluate, paired, panels, readouts
from nonbonded.identity import digest, read, save

ENERGY = (
    ("p27", "p25"),
    ("p27", "p26"),
    ("p27", "pol"),
    ("p27", "ff"),
    ("s27", "s25"),
    ("s27", "s26"),
    ("s27", "pol"),
    ("s27", "ff"),
    ("p27", "s27"),
    ("p30", "p27"),
    ("p30", "pol"),
    ("p30", "pe"),
    ("pe", "p27"),
    ("s30", "s27"),
    ("s30", "pol"),
    ("s30", "se"),
    ("se", "s27"),
    ("p30", "s30"),
    ("p30", "ff"),
    ("s30", "ff"),
)
ELECTRO = (
    ("cloud", "cp"),
    ("cloud", "effective_cloud"),
    ("cloud", "mono"),
    ("cloud", "point"),
    ("cloud", "ff_q"),
    ("cloud", "ELEC"),
    ("cp", "point"),
    ("cp", "ff_q"),
    ("cp", "ELEC"),
    ("point", "ff_q"),
)
ATOM = {6: "C", 7: "N", 8: "O", 9: "F", 15: "P", 16: "S", 17: "Cl", 35: "Br", 53: "I"}


def fields(desc, ids, field):
    return {
        v: np.array([g[field] == v for g in desc], bool)[ids]
        for v in sorted({g[field] for g in desc})
    }


def splits(name, desc, data):
    ids = data["pid"]
    common = np.isfinite(data["pol"])
    out = dict(all=np.ones(len(ids), bool), common=common, missing=~common)
    for k in ("category", "seen", "label" if name == "shef" else "scope"):
        out.update({k + "_" + str(t): m for t, m in fields(desc, ids, k).items()})
    for z, v in ATOM.items():
        out["contains_" + v] = np.array([z in g["elements"] for g in desc])[ids]
    if name == "organic":
        for j, band in enumerate(("inner", "middle", "outer")):
            pose = data["pose"] == j
            out[band] = pose
            for key, m in list(out.items()):
                if key.startswith(("category_", "scope_", "contains_")) and key.count("_") == 1:
                    out[key + "_" + band] = m & pose
    else:
        for k, m in list(out.items()):
            if k.startswith(("category_", "seen_")):
                out["common_" + k] = m & common
    return {k: v for k, v in out.items() if np.any(v)}


def decomposition(a, mask, keys):
    # The non-Coulomb residual is simply total minus the declared electrostatic reference.
    # This algebra is not a Pauli, dispersion or induction reference.
    cloud = a["cp"][mask] - a["coulomb"][mask]
    output = {}
    for k in (*keys, "pol", "ff"):
        if not np.isfinite(a[k][mask]).all():
            continue
        err = a[k][mask] - a["total"][mask]
        es = (
            a["ff_q" if k == "ff" else "ELEC"][mask] - a["coulomb"][mask]
            if k in ("ff", "pol")
            else cloud
        )
        rest = err - es
        output[k] = dict(
            es_bias=float(es.mean()),
            es_mae=float(abs(es).mean()),
            other_mae=float(abs(rest).mean()),
            other_bias=float(rest.mean()),
            opposite=float((es * rest < 0).mean()),
            cancelled=float((abs(es) + abs(rest) - abs(err)).mean() / 2.0),
        )
    numbers = (
        "total",
        "coulomb",
        "induced",
        "POLARIZATION",
        "PAULI",
        "CHARGE_TRANSFER",
        "DISP",
        *[term + k for term in ("rep_", "disp_") for k in keys],
    )
    means = {k: float(a[k][mask].mean()) for k in numbers if np.isfinite(a[k][mask]).all()}
    return dict(components=output, means=means)


def stats(a, desc, keys, mask, main, name):
    sensitivity = ("roles" if name == "shef" else "monomers") if main else None
    external = ("ff", "pol") if np.isfinite(a["pol"][mask]).all() else ("ff",)

    def errors(target, methods, tests, vector=False, bootstrap=sensitivity):
        data = {k: a[("f_" if vector else "") + k] - a[target] for k in methods}
        return paired.aggregate(data, a["pid"], mask, desc, tests, bootstrap)

    energy = (*keys, *external)
    es = ["cp", "mono", "point", "ff_q"]
    if "pol" in external:
        es.extend(["ELEC", "pol_q"])
    out = dict(energy=errors("total", energy, ENERGY), decomposition=decomposition(a, mask, keys))
    if name == "organic":
        es.extend(["cloud", "shells", "valence", "effective_cloud"])
        out["force"] = errors("force", energy, ENERGY, True)
        if "cloud" in a:
            # Hold CP error bands fixed, across force fields. No electrostatic
            # quantum forces are implied by the two energy references.
            out["cp_bias"] = float((a["cp"][mask] - a["coulomb"][mask]).mean())
    else:
        out["m06"] = errors("m06", energy, ENERGY)
        out["sapt"] = errors("sapt", energy, ENERGY)
    out["electrostatic"] = errors("coulomb", es, ELECTRO)
    return out


def report(name, desc, keys, a):
    n, frames = panels.SIZES[name]
    if (
        len(set(g["pair"] for g in desc)) != n
        or len(a["pid"]) != frames
        or not np.array_equal(a["pid"], np.repeat(np.arange(n), frames // n))
    ):
        raise ValueError("Wrong pair weighting")
    np.testing.assert_array_equal(a["pair"], np.array([v["pair"] for v in desc])[a["pid"]])
    counts = Counter(v["seen"] for v in desc)
    live = np.isfinite(a["pol"])
    if live.sum() != (296 if name == "shef" else frames):
        raise ValueError("Official coverage mismatch")
    masks = splits(name, desc, a)
    if name == "organic":
        v = abs(a["cp"] - a["coulomb"])
        for tag, select in (
            ("under_1", v < 1.0),
            ("1_5", (v >= 1) & (v < 5)),
            ("over_5", v >= 5.0),
        ):
            if select.any():
                masks["cp_error_" + tag] = select
    entries = {}
    for label, mask in masks.items():
        main = label in ("all", "common")
        if label == "common" and live.all():
            entries[label] = entries["all"]
            continue
        entries[label] = stats(a, desc, keys, mask, main, name)

    def contrast(field, group, k):
        return entries[group][field]["paired"][k]

    conclusions = {
        "p27_p25": contrast("energy", "all", "p27-p25"),
        "p27_p26": contrast("energy", "all", "p27-p26"),
        "p27_pol": contrast("energy", "common", "p27-pol"),
    }
    if name == "organic":
        conclusions["cloud_cp"] = contrast("electrostatic", "all", "cloud-cp")
        for target in ("energy", "force"):
            for k in ("p30-p27", "p30-pe", "p30-pol", "p27-pol"):
                conclusions[target + "_" + k] = contrast(target, "common", k)
    return dict(
        pairs=n,
        frames=frames,
        common_pairs=len(np.unique(a["pid"][live])),
        seen=dict(counts),
        results=entries,
        comparisons=conclusions,
    )


def run(root, name, key, forces, physical):
    path = root / "evaluation" / (name + ".npz")
    stamps = evaluate.sealed_runs(root, name, forces, physical)
    info = read(path.with_suffix(".json"), key)
    if (
        info["arrays"] != digest(path)
        or info["name"] != name
        or info["program"] != digest(Path(evaluate.__file__))
        or info["readouts"] != digest(Path(readouts.__file__))
        or any(info["versions"][k] != v for k, v in stamps.items())
    ):
        raise ValueError("Different measurement")
    with np.load(path, allow_pickle=False) as f:
        a = dict(f)
    result = report(name, info["records"], info["methods"], a)
    result.update(
        source=key,
        program=digest(Path(__file__)),
        bootstrap=digest(Path(paired.__file__)),
        name=name,
        versions=info["versions"],
        checks=info["checks"],
        label=info["label"],
    )
    print(name, result["comparisons"], flush=True)
    print(save(path.with_name(name + "-results.json"), result))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("name", choices=tuple(panels.SIZES))
    p.add_argument("key")
    for k in ("forces", "physical"):
        p.add_argument("--" + k, type=Path)
    run(**vars(p.parse_args()))
