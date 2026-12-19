"""Evaluate independent liquid-trimer references against seven precommitted models."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from field_response import common as c
from field_response.common import require
from liquid_triples import protocol as p
from liquid_triples import seal
from recorded_sources import sources_for
from water_triples import audit, metrics

COMPARISONS = (("U", "C"), ("U", "B"), ("U", "Q"), ("T", "U"), ("O", "H"))


def gather(root, rows, pin, approval, pieces):
    base = c.read(root / "records/electronic-probe.json", approval)
    header = base["header"]
    code = sources_for(root / "records/electronic-probe.json")
    require(
        header["lock"] == pin
        and header["analysis"] == seal.signature(code)
        and header["electronic"]["graphs"] == seal.GEOMETRY
        and header["electronic"]["source"] == code(Path(c.__file__).with_name("quantum.py"))
        and header["electronic"]["common"] == code(c.__file__)
        and header["electronic"]["threads"] == 1
        and base["parts"] == base["part"] == 0
        and set(base["proofs"]) == {rows[0]["key"]},
        "Unapproved electronic setup",
    )
    n = len(pieces)
    proofs = dict(base["proofs"])
    for j, stamp in enumerate(pieces):
        doc = c.read(root / f"records/part-{j}-{n}.json", stamp)
        expected = {v["key"] for v in rows[1:] if (v["number"] - 1) % n == j}
        require(
            doc["header"] == header
            and doc["part"] == j
            and doc["parts"] == n
            and doc["approval"] == approval
            and set(doc["proofs"]) == expected,
            "Changed validation partition",
        )
        proofs.update(doc["proofs"])
    require(len(set(proofs.values())) == len(proofs) == len(rows) == 96, "Incomplete labels")
    reference = {}
    checks = []
    for row in rows:
        key = row["key"]
        doc = c.read(root / "qm" / (key + ".json"), proofs[key])
        value, evidence = audit.check(doc, row, header)
        checks.append(evidence)
        fields = []
        for i, site in enumerate(doc["linear"]["sites"]):
            require(i == site["target"], "Mismatched central molecule")
            fields.extend([site["sources"][str(j)]["field"] for j in site["partners"]])
        require(
            np.shape(fields) == (6, 3, 3)
            and np.isfinite(fields).all()
            and np.linalg.norm(fields) > 1e-10,
            "Invalid input fields",
        )
        reference[key] = dict(energy=value, fields=fields)
    return reference, dict(
        proofs=proofs, maximum={k: max(v[k] for v in checks) for k in checks[0]}
    )


def statistics(rows, reference, model):
    require(
        len(rows) == 48 and len({r["source"] for r in rows}) == 1,
        "Do not pool different liquids",
    )
    keys = [z["key"] for z in rows]
    energy = np.array([reference[k]["energy"] for k in keys])
    target = np.array([reference[k]["fields"] for k in keys]).reshape(48, -1)
    require(
        target.shape == (48, 54) and np.isfinite(target).all(), "Incomplete reference fields"
    )
    errors = {}
    stats = {}
    fields = {}
    for arm in p.ARMS:
        outcome = np.array([[model[k][arm][v] for v in metrics.OUTCOMES] for k in keys])
        errors[arm] = outcome - energy
        stats[arm] = metrics.summary(errors[arm])
        fields[arm] = {}
        for name in ("U", "T"):
            vector = np.asarray([model[k][arm]["fields"][name] for k in keys]).reshape(48, -1)
            err = np.linalg.norm(vector - target, axis=1) / np.linalg.norm(target, axis=1)
            require(np.isfinite(err).all(), "Invalid relative field")
            fields[arm][name] = dict(
                mean=float(err.mean()),
                seeds=err.reshape(3, -1).mean(1).tolist(),
                maximum=float(err.max()),
                p95=float(np.percentile(err, 95)),
                values=err.tolist(),
            )
        for j, quantity in enumerate(metrics.OUTCOMES):
            stats[arm].setdefault("worst", {})[quantity] = keys[
                int(np.argmax(abs(errors[arm][:, j])))
            ]
    draws = np.random.default_rng(metrics.RNG).integers(
        0, len(p.g.STEPS), size=(metrics.DRAWS, len(p.g.SEEDS), len(p.g.STEPS))
    )
    contrasts = {}
    for a, b in COMPARISONS:
        change = metrics.difference(abs(errors[a]) - abs(errors[b]), draws)
        score = metrics.decision(change, stats[b])
        field_effect = {k: fields[a][k]["mean"] - fields[b][k]["mean"] for k in ("U", "T")}
        contrasts[a + "-" + b] = dict(change=change, decision=score, field=field_effect)
    passed = all(
        contrasts[k]["decision"]["passed"] and max(contrasts[k]["field"].values()) < 0
        for k in ("U-C", "U-B")
    )
    return dict(
        keys=keys,
        scores=stats,
        fields=fields,
        contrasts=contrasts,
        passed=passed,
        errors={k: v.tolist() for k, v in errors.items()},
    )


def run(root, pin, approval, pieces):
    rows = seal.locked(root, pin)
    plan = c.read(root / "records/lock.json", pin)
    ref, info = gather(root, rows, pin, approval, pieces)
    summary = {}
    for source, stamp in plan["inputs"].items():
        models = c.read(root / f"records/native-{source}.json", stamp)["predictions"]
        cohort = [v for v in rows if v["source"] == source]
        obs = statistics(cohort, ref, models)
        print(source, obs["passed"])
        for arm, r in obs["scores"].items():
            print(arm, round(obs["fields"][arm]["U"]["mean"], 5), r["mae"], r["p95"])
        summary[source] = obs
    print(
        c.save(
            root / "records/results.json",
            dict(
                lock=pin,
                pilot=approval,
                pieces=pieces,
                reference=ref,
                provenance=info,
                outcomes=list(metrics.OUTCOMES),
                summary=summary,
                passed=all(z["passed"] for z in summary.values()),
            ),
        )
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("root", type=Path)
    a.add_argument("pin")
    a.add_argument("approval")
    a.add_argument("pieces", nargs="+")
    run(**vars(a.parse_args()))
