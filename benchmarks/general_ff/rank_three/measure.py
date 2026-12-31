"""Audit the native trimer records, then compare like-for-like panels to 35."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from fixed_fit.contract import digest, read, require, save
from native_rank import selection
from native_rank.validation import LIMITS
from rank_cluster import validation
from rank_three import audit, design
from three_body import metrics, reconstructed, samples

PURE_STAMPS = {
    "P0": "cc571af084463e9f71e6a004c3930c9af4215513ce22f67b79e85d262315401d",
    "P1": "9589cb559d75aeba79a775d5a42ac9bd5c4e01b70240dd70c10b3a8727c8730b",
    "P2": "ad339896a3d456b546f56257db0a932ba38c9d4c125d99ec01713dce02b88730",
}
DIFF = (
    ("P1", "P0"),
    ("P2", "P0"),
    ("P2", "P1"),
    ("P0", "pol"),
    ("P1", "pol"),
    ("P2", "pol"),
    ("P2", "zero"),
    ("pol", "zero"),
)


def summarize(y, models, crystals, tests):
    labels = tuple(models)
    e = np.asarray(list(models.values())) - y[None]
    ids, inv = np.unique(crystals, return_inverse=True)
    if e.shape != (len(labels), len(crystals)) or len(ids) != 23 or not np.isfinite(e).all():
        raise ValueError("Missing crystal or incorrect observables")
    stats = metrics.aggregate(e)
    scores = {
        k: dict(
            mae=float(s[0]), rmse=float(s[1]), bias=float(err.mean()), maximum=float(abs(err).max())
        )
        for k, err, s in zip(labels, e, stats, strict=True)
    }
    draws = np.random.default_rng(137).integers(len(ids), size=(4096, len(ids)))
    counts = np.bincount(inv)
    weight = np.stack([np.bincount(u, minlength=len(ids)) for u in draws])
    denom = weight @ counts
    w = weight[:, inv] / denom[:, None]
    boot = np.stack((w @ abs(e).T, np.sqrt(w @ (e * e).T)), axis=-1)
    contrasts = {}
    for a, b in tests:
        i, j = labels.index(a), labels.index(b)
        band = np.quantile(boot[:, i] - boot[:, j], [0.025, 0.975], axis=0)
        contrasts[a + "-" + b] = dict(
            mean=(stats[i] - stats[j]).tolist(),
            lower=band[0].tolist(),
            upper=band[1].tolist(),
            better=int((abs(e[i]) < abs(e[j])).sum()),
        )
    return dict(n=len(crystals), crystals=len(ids), scores=scores, contrasts=contrasts)


def panel(y, models, ids, clean, tests):
    selected = {"all": np.ones(len(y), dtype=bool), "original": clean}
    require(len(y) == 69 and clean.sum() == 67, "Unexpected geometry substitutions")
    return {
        k: summarize(y[ix], {m: v[ix] for m, v in models.items()}, ids[ix], tests)
        for k, ix in selected.items()
    }


def reference(source, rows):
    old = read(source / "evaluation/reconstructed.json", design.PARENT)
    three = read(source / "evaluation/three.json", reconstructed.THREE)
    local = read(source / "validation/local.json", metrics.LOCAL)
    external = read(source / "validation/external.json", metrics.EXTERNAL)
    actual = read(source / "reference/energies.json", three["references"])
    raw = source / "evaluation/reconstructed.npz"
    require(
        three["local"] == metrics.LOCAL
        and three["external"] == metrics.EXTERNAL
        and external["schema"][3] == "POLARIZATION"
        and external["passed"]
        and not external["missing"]
        and old["primary"] == reconstructed.THREE
        and old["checksum"] == digest(raw)
        and [t["tag"] for t in actual] == [r["tag"] for r in rows],
        "Source mismatch",
    )
    with np.load(raw, allow_pickle=False) as f:
        np.testing.assert_array_equal(f["labels"], samples.ORDER)
        fields = {
            k: v
            for k, v in zip(f["models"].tolist(), f["energies"].transpose(2, 0, 1), strict=True)
        }
    ref = np.array([t["e3"] for t in actual])
    np.testing.assert_allclose(
        fields["reference"][:, 1] - fields["reference"][:, 0], ref, atol=1e-12, rtol=0
    )
    np.testing.assert_allclose(
        fields["reference"][:, 0], [sum(t["e2"]) for t in actual], atol=1e-12, rtol=0
    )
    pol = np.array([external["cases"][k]["difference"][3] for k in samples.ORDER])
    prev = np.array([local["cases"][k]["difference"][0] for k in samples.ORDER])
    ff = fields["ff"][:, 1] - fields["ff"][:, 0]
    require(
        abs(ff).max() <= 1e-6 and abs(fields["pol"][:, 1] - fields["pol"][:, 0] - pol).max() < 2e-3,
        "Unexpected official component residual",
    )
    return dict(reference=ref, pol=pol, zero=np.zeros(69)), fields, prev, old, three


def native(root, source, dest, driver, weights, name, stamp):
    rows, catalog = design.inputs(root, source)
    path = root / "records"
    record = read(path / (name + "-full.json"), stamp)
    before = read(path / (name + "-pilot.json"), record["parent"])
    info = selection.plan(weights, design.settings(name), [1, 6, 7, 8])
    provenance = design.provenance(name, info)
    sig = record["signature"]
    pilot = design.pilot(rows, catalog)
    require(
        len(stamp) == 64
        and len(record["parent"]) == 64
        and sig == before["signature"]
        and all(sig[k] == v for k, v in provenance.items())
        and sig["program"] == digest(driver)
        and sig["checks"] == digest(Path(audit.__file__))
        and sig["verification"] == digest(Path(validation.__file__))
        and sig["pilot"] == pilot == before["order"]
        and record["order"] == pilot + [i for i in range(69) if i not in pilot]
        and set(record["cases"]) == set(samples.ORDER)
        and set(before["cases"]) == {samples.ORDER[i] for i in pilot}
        and all(v == record["cases"][k] for k, v in before["cases"].items()),
        "Unexpected run or pilot",
    )
    folder = dest / name
    require(read(folder / "signature.json") == sig, "Changed native run signature")
    output = []
    maxima = {k: 0.0 for k in LIMITS}
    for row in rows:
        tag = row["tag"]
        case = record["cases"][tag]
        parts = case["parts"]
        for part, names, req, _ in design.requests(row, catalog, name):
            start = folder / tag / part
            data = read(start / "result.json")
            if parts[part] != data or data["names"] != names:
                raise ValueError("Wrong subgroup pairing")
            if (
                data["log"] != digest(start / "engine/log.lammps")
                or data["frames"] != digest(start / "engine/frames.dump")
                or data["inference"] != digest(start / "input/inference.json")
            ):
                raise ValueError("Changed result")
            _, deck = design.verify_input(start / "input", req, names, info)
            for k, h in deck["files"].items():
                f = start / "input" / k
                if k != "system.table" or tag == "03b":
                    require(digest(f) == h, "Changed native input")
            for k, v in LIMITS.items():
                actual = data["maximum"][k]
                require(0 <= actual <= v, "Numerical tolerance failure")
                maxima[k] = max(maxima[k], actual)
            if req["polarization"]:
                for q in data["numerics"].values():
                    require(
                        q["minimum_eigenvalue"] > 0 and q["residual"] <= 1e-10, "Unstable response"
                    )
        summary = audit.parity(parts, name)
        require(summary == case["summary"], "Changed subset result")
        output.append(summary)
    values = {k: np.array([r[k] for r in output]) for k in output[0]}
    return values, dict(
        maximum=maxima,
        stamp=stamp,
        pilot=record["parent"],
        cases=len(output) * 4,
        maximum_pair_residual=float(max(abs(values[k]).max() for k in ("permanent", "overlay"))),
    )


def run(a):
    rows, _ = design.inputs(a.root, a.source)
    old, energies, p0, previous, primary = reference(a.source, rows)
    ids = np.array([int(t[:2]) for t in samples.ORDER])
    clean = np.array([r["alternate_delta"] is None for r in rows])
    names = list(design.PURE)
    if a.version != "pure":
        names.extend(design.FULL["60A"])
    if a.version == "65A":
        names.extend(design.FULL["65A"])
    stamps = dict(PURE_STAMPS, **dict(zip(names[3:], a.stamps, strict=True)))
    records = {}
    inputs = {k: vars(a)[k] for k in ("root", "source", "dest", "driver", "weights")}
    for name in names:
        values, records[name] = native(**inputs, name=name, stamp=stamps[name])
        if name in design.PURE:
            old[name] = values["induction"]
        else:
            energies[name] = np.column_stack([values["two"], values["total"]])
            goal = old["P2"] if name.startswith("P") else old["zero"]
            diff = float(abs(values["nonadditive"] - goal).max())
            require(diff <= audit.TOL, "Mismatched three-body response")
            records[name]["closure"] = diff
        print(name, records[name]["maximum_pair_residual"], flush=True)
    err = float(abs(p0 - old["P0"]).max())
    require(err <= audit.TOL, "Unmatched monopole response")
    measures = {
        "nonadditive": panel(
            old["reference"], {k: v for k, v in old.items() if k != "reference"}, ids, clean, DIFF
        )
    }
    for subset in ("all", "original"):
        for name, baseline in (("P0", "p"), ("pol", "pol"), ("zero", "zero")):
            delta = (
                measures["nonadditive"][subset]["scores"][name]["mae"]
                - primary[subset]["metrics"][baseline]["mae"]
            )
            require(abs(delta) < audit.TOL, "Historical score mismatch")
    if a.version != "pure":
        comparisons = [(k, ref) for k in names[3:] for ref in ("pol", "ff", k[0].lower() + "30")]
        comparisons.append(("P60", "S60"))
        if a.version == "65A":
            comparisons.extend([("P65", "P60"), ("S65", "S60"), ("P65", "S65")])
        for j, kind in enumerate(("two_body_sum", "total")):
            models = {k: v[:, j] for k, v in energies.items() if k != "reference"}
            measures[kind] = panel(energies["reference"][:, j], models, ids, clean, comparisons)
            for subset in ("all", "original"):
                baseline = previous["scores"][kind][subset]["metrics"]
                for key, v in baseline.items():
                    np.testing.assert_allclose(
                        v["mae"], measures[kind][subset]["scores"][key]["mae"], atol=1e-11, rtol=0
                    )
    path = a.root / "records" / ("results-" + a.version + ".npz")
    require(not path.exists(), "Results already exist")
    np.savez_compressed(
        path,
        tags=samples.ORDER,
        groups=ids,
        original=clean,
        **{"three_" + k: v for k, v in old.items()},
        **{"energies_" + k: v for k, v in energies.items()},
    )
    print(
        save(
            path.with_suffix(".json"),
            dict(
                source=design.PARENT,
                spec=design.SPEC,
                native=records,
                version=a.version,
                program=digest(Path(__file__)),
                monopole_error=err,
                scores=measures,
                arrays=digest(path),
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "source", "dest", "driver", "weights"):
        p.add_argument(k, type=Path)
    p.add_argument("version", choices=("pure", "60A", "65A"))
    p.add_argument("stamps", nargs="*")
    run(p.parse_args())
