"""Paired, per-graph comparison across both profiles and two independently selected datasets."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from bonded_profiles import assessment, frozen, mixture, models, projection, scans, targets
from bonded_profiles import physics as h
from bonded_profiles import representability as rep
from bonded_profiles import select_joint as j
from field_response.common import digest, read, require, save

EXTERNAL = ("ByteFF-26", "ByteFF-Pol-25")
VERSIONS = ("140", "144")
KEYS = ("prior", *(base + suffix for base in VERSIONS for suffix in ("", "-gaff2", "-opls-aa")))
REFERENCES = (assessment.MM, *EXTERNAL)
FIELDS = ("relative_energy", "force_component", "barrier")
ORIGIN = "ea869cf1b74800868169c1fc97b93eed736a114cd3305e63c68396a33ca0239f"


def external(a, rows, stamp):
    baseline = read(a.reference / "records/active-official.meta.json", ORIGIN)
    folder = Path(__file__).resolve().parent
    out = {}
    identity = None
    for i in range(a.parts):
        path = a.external / (a.data + f"-{i}.json")
        doc = read(path)
        require(
            doc["part"] == i
            and doc["parts"] == a.parts
            and doc["limit"] is None
            and doc["data"] == a.data
            and doc["targets"] == stamp
            and doc["split"] == "confirmation"
            and doc["program"] == digest(folder / "competitors.py")
            and doc["inference"] == digest(folder.parent / "torsion_scan/external.py")
            and doc["official"] == digest(folder.parent / "compare/official.py")
            and tuple(doc["fields"]) == FIELDS,
            "Incompatible external results",
        )
        expected = doc["reference"]
        if identity is None:
            identity = expected
        require(
            identity == expected
            and all(
                identity[k] == baseline[k]
                for k in ("code", "assets", "commit", "release", "torch", "numpy", "rdkit")
            ),
            "External setup",
        )
        require(
            set(doc["rows"]) == {r["uid"] for r in rows[i :: a.parts]}
            and not out.keys() & doc["rows"].keys(),
            "Non-exclusive external coverage",
        )
        for tag, values in doc["rows"].items():
            require(set(values) == set(EXTERNAL), "Missing output")
            for k, v in values.items():
                require(
                    v == "elements"
                    or (
                        isinstance(v, list) and len(v) == 3 and np.isfinite(v).all() and min(v) >= 0
                    ),
                    "Invalid reference",
                )
            out[tag] = values
    require(len(out) == len(rows), "External coverage")
    return out, identity


def setup(a):
    scan = read(a.scan / "records/lock.json", frozen.SCAN_LOCK)
    require(
        scan["held"] == j.PANEL
        and scan["models"]["140"] == j.PARENT
        and scan["program"] == frozen.PROGRAM["scans.py"]
        and scan["plan"] == scans.SPEC,
        "Wrong scan lock",
    )
    old = read(a.spice / "records/lock.json", j.PARENT)
    frozen.verify_parent(old, assessment.signature(a.spice))
    new = read(a.joint / "records/lock.json", scan["models"]["144"])
    require(
        new["mixture"] == digest(mixture.__file__)
        and new["parent"] == j.PARENT
        and new["program"] == digest(j.__file__)
        and new["lj"] == old["lj"]
        and new["selection"] == digest(a.joint / "records/selection.json")
        and new["table"] == digest(a.joint / "models/settings.json"),
        "Joint model changed",
    )
    models_by_tag = {}
    for tag, key, root in (("140", old, a.spice), ("144", new, a.joint)):
        models_by_tag[tag] = (mixture.networks(root / "models", key), key["settings"])
    return models_by_tag, scan["models"]


def errors(e, f, res):
    v, force = res
    pred = v.sum(1)
    require(e.shape == pred.shape and f.shape == force.shape, "Output shape")
    return [
        float((pred - e).std()),
        float(np.sqrt(np.mean((force - f) ** 2))),
        float(abs(np.ptp(pred) - np.ptp(e))),
    ]


def evaluate(a):
    torch.set_num_threads(1)
    nets, seal = setup(a)
    spice = a.data == "spice"
    root = a.spice if spice else a.scan
    source = (targets.Targets if spice else scans.Scans)(root, a.base, "confirmation")
    stamp = digest(
        root
        / ("records/confirmation-target.json" if spice else "records/confirmation-targets.json")
    )
    tables = models.pair_tables(a.spice / "models/contact.json")
    enrolled = source.rows
    others, identity = external(a, enrolled, stamp)
    rows = []
    checked = 0
    graphs = models.graphs([r["smiles"] for r in enrolled], a.weights, tables[0])
    flags = 0
    unfitted = 0
    for i, (row, (mol, g)) in enumerate(zip(enrolled, graphs, strict=True)):
        x, e, f = source[i]
        require(np.array_equal(row["z"], g.z), "Mapped order changed")
        unfitted += int(any(not tables[2][models.vdw.NAMES[t]] for t in g.types))
        flags += int((~h.label_quality(x, f)).sum())
        vals = {"prior": errors(e, f, h.evaluate(g, x, h.prior(g)))}
        for tag, (branches, options) in nets.items():
            c = models.predict(branches, g)
            vals[tag] = errors(e, f, h.evaluate(g, x, c))
            for profile in rep.PROFILES:
                p = h.PROFILES[profile]
                v, y, _ = projection.project(
                    g, c, p, tables[1], projection.Settings(**options[profile])
                )
                vals[tag + "-" + profile] = errors(e, f, h.evaluate(v, x, y, p))
        ctrl = assessment.mmff(mol, x, verify=checked < 8)
        if ctrl is not None:
            vals[assessment.MM] = errors(e, f, ctrl)
            checked += 1
        vals.update({k: v for k, v in others[row["uid"]].items() if isinstance(v, list)})
        rows.append((row["uid"], len(e), vals))
        if i % 256 == 0:
            print(a.data, i, checked, flags, flush=True)
    stats = report(rows)
    if spice and (root / "records/scores.json").exists():
        independent = read(root / "records/scores.json")
        require(independent["stamp"] == j.PARENT, "Mismatched control run")
        for name in ("prior", "internal", *rep.PROFILES):
            k = {"prior": "prior", "internal": "140"}.get(name, "140-" + name)
            np.testing.assert_allclose(
                stats["full"]["metrics"][k]["mean"][:2],
                independent["all"]["methods"][name]["mean"],
                rtol=0,
                atol=2e-9,
            )
    print(
        save(
            a.scan / "records" / (a.data + "-comparison.json"),
            dict(
                methods=seal,
                targets=stamp,
                source=a.data,
                fields=FIELDS,
                flagged_frames=flags,
                unfitted_lj_graphs=unfitted,
                program=digest(__file__),
                external=identity,
                **stats,
            ),
        )
    )


def summary(rows, methods, pairs):
    require(rows, "No common coverage")
    q = {k: np.array([r[2][k] for r in rows]) for k in methods}
    metrics = {}
    for k, x in q.items():
        require(
            x.shape == (len(rows), 3) and np.isfinite(x).all() and x.min() >= 0,
            "Invalid calculation",
        )
        metrics[k] = dict(
            mean=x.mean(0).tolist(),
            median=np.median(x, 0).tolist(),
            p95=np.quantile(x, 0.95, axis=0).tolist(),
            worst=x.max(0).tolist(),
            worst_ids=[rows[i][0] for i in x.argmax(0)],
        )
    # One row per unique scaffold. Reuse the same 4096 index draws across all methods.
    deltas = {}
    if pairs:
        diff = np.stack([q[k] - q[v] for k, v in pairs], axis=1)
        rng = np.random.default_rng(143)
        avg = diff.mean(0)
        win = (diff < 0).sum(0)
        estimates = []
        for _ in range(64):
            n = len(rows)
            counts = np.stack(
                [np.bincount(ix, minlength=n) for ix in rng.integers(n, size=(64, n))]
            )
            estimates.append((counts @ diff.reshape(n, -1) / n).reshape(64, len(pairs), 3))
        bounds = np.quantile(np.concatenate(estimates), [0.025, 0.975], axis=0)
        for i, (k, v) in enumerate(pairs):
            deltas[k + " minus " + v] = dict(
                mean=avg[i].tolist(),
                ci=bounds[:, i].T.tolist(),
                wins=win[i].tolist(),
                both=bool((bounds[1, i, :2] < 0).all()),
            )
    print(len(rows), {k: np.round(v["mean"], 4).tolist() for k, v in metrics.items()}, flush=True)
    return dict(graphs=len(rows), frames=sum(r[1] for r in rows), metrics=metrics, deltas=deltas)


def report(rows):
    result = dict(
        full=summary(
            rows,
            KEYS,
            [("144", "140"), ("140", "prior"), ("144", "prior")]
            + [(b + "-" + p, b) for b in VERSIONS for p in rep.PROFILES],
        )
    )
    for name in REFERENCES:
        sub = [r for r in rows if name in r[2]]
        if sub:
            result[name] = summary(sub, (*KEYS, name), [(k, name) for k in KEYS[1:]])
    sub = [r for r in rows if set(REFERENCES).issubset(r[2])]
    if sub:
        result["common"] = summary(
            sub, (*KEYS, *REFERENCES), [(k, v) for k in VERSIONS for v in REFERENCES]
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("spice", "scan", "joint", "base", "weights", "reference", "external"):
        p.add_argument(k, type=Path)
    p.add_argument("data", choices=("spice", "scan"))
    p.add_argument("--parts", type=int, required=True)
    evaluate(p.parse_args())
