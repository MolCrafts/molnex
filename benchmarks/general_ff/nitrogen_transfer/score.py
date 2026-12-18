"""Evaluate a frozen NH2 readout on absolute and same-graph differential QM observables."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

import reference
from field_response import common as c
from nitrogen_transfer import forecast, labels
from recorded_sources import forecasts_match, sources_for

PILOT = "2ed85cd4d0769564151fa6a866d5649df0039c75f3de3aaea5640fb1b01b067b"
FORECAST = "37c7dd2692efca64265c3a62cad29612d96326b767de0e3201f74120806e1d35"
FAMILIES = ("amide", "conjugated", "amine")
ABSOLUTE = ("dipole_D", "esp16", "esp20")
REVERSAL = ("normal_D", "vector_D")
RESAMPLES = 4096
SEED = 118137


def difference(predictions, reference_value):
    pred = np.asarray(predictions, dtype=float)
    ref = np.asarray(reference_value, dtype=float)
    c.require(
        pred.shape == (2, len(ref))
        and ref.ndim == 1
        and len(ref) > 0
        and np.isfinite(pred).all()
        and np.isfinite(ref).all(),
        "Expected one common, finite target",
    )
    return pred - ref


def compare(r, ref):
    err = difference(r["dipoles"], ref["dipole"]) * reference.DEBYE
    c.require(err.shape == (2, 3), "Expected two dipole vectors")
    out = [np.linalg.norm(err, axis=1)]
    for k in ("1.6", "2.0"):
        d = difference(r["potentials"][k], ref[k])
        out.append(np.sqrt(np.mean(d * d, axis=1)))
    return np.stack(out, axis=1), err


def flip(first, second, normal):
    n = np.asarray(normal, dtype=float)
    delta = np.asarray(second) - np.asarray(first)
    c.require(
        n.shape == (3,)
        and abs(np.linalg.norm(n) - 1) < 1e-10
        and delta.shape == (2, 3)
        and np.isfinite(delta).all(),
        "Invalid paired inversion",
    )
    return np.stack((np.abs(delta @ n), np.linalg.norm(delta, axis=1)), axis=1)


def measurements(data, rng):
    a = np.asarray(data, dtype=float)
    c.require(
        a.ndim == 3 and a.shape[1] == 2 and len(a) > 0 and np.all(a >= 0) and np.isfinite(a).all(),
        "Need paired nonnegative errors",
    )
    idx = rng.integers(0, len(a), size=(RESAMPLES, len(a)))
    return a, (a[:, 1] - a[:, 0])[idx].mean(axis=1)


def decision(n, stats, reverse):
    allowed = REVERSAL[:1] if reverse else ABSOLUTE
    threshold = 0.20 if reverse else 0.10
    good = [
        k
        for k in allowed
        if stats[k]["ratio"] is not None
        and stats[k]["ratio"] <= 1 - threshold
        and stats[k]["interval"][1] < 0
    ]
    bad = [k for k, v in stats.items() if v["interval"][0] > 0]
    return dict(eligible=n >= 30, good=good, worse=bad, passed=bool(n >= 30 and good and not bad))


def describe(parts, reverse):
    # Within each family the unique scaffolds carry equal weight. Use
    # stratified resampling in the equally weighted three-family aggregate.
    data = np.concatenate([v for v, _ in parts])
    keys = REVERSAL if reverse else ABSOLUTE
    c.require(data.shape[2] == len(keys), "Unexpected metric count")
    mean = np.mean([v.mean(axis=0) for v, _ in parts], axis=0)
    ci = np.quantile(np.mean([b for _, b in parts], axis=0), (0.025, 0.975), axis=0)
    delta = data[:, 1] - data[:, 0]
    stats = {}
    for j, k in enumerate(keys):
        old, new = mean[:, j]
        stats[k] = dict(
            mean=mean[:, j].tolist(),
            delta=float(new - old),
            ratio=float(new / old) if old > 0 else None,
            interval=ci[:, j].tolist(),
            improved=int(np.count_nonzero(delta[:, j] < 0)),
            worsened=int(np.count_nonzero(delta[:, j] > 0)),
            ties=int(np.count_nonzero(delta[:, j] == 0)),
            pooled_p95=np.quantile(data[:, :, j], 0.95, axis=0).tolist(),
        )
    return dict(n=len(data), metrics=stats, **decision(len(data), stats, reverse))


def summarize(rows, reverse):
    field = "reversal" if reverse else "absolute"
    items = [r for r in rows if r[field] is not None]
    c.require(
        len(items) == len({r["group"] for r in items})
        and {r["band"] for r in items} == set(FAMILIES),
        "One independent pair per scaffold",
    )
    rng = np.random.default_rng(SEED)
    arrays = {k: measurements([r[field] for r in items if r["band"] == k], rng) for k in FAMILIES}
    results = {k: describe([part], reverse) for k, part in arrays.items()}
    results["macro"] = describe(list(arrays.values()), reverse)
    return results


def audit(root):
    lock, rows = labels.load(root)
    panel = forecast.panel(root)
    pilot = c.read(root / "records/pilot.json", PILOT)
    # Recompute every input before opening labels. The registered pair binds
    # the old and MolPy reflections separately, including the untouched atoms.
    generated = {p["uid"] + "_" + v: x.tolist() for p in panel for v, x in forecast.inputs(p)}
    recorded = {r["uid"]: r["x"] for r in rows}
    expected = set(generated)
    c.require(
        lock["program"] == sources_for(root / "records/lock.json")(forecast.__file__) == FORECAST
        and lock["panel"] == forecast.PANEL
        and lock["sites"] == len(panel) == 98
        and len({r["group"] for r in panel}) == 98
        and len(rows) == 134
        and expected == set(recorded)
        and forecasts_match(root / "records/lock.json", recorded, generated)
        and {k + "_base.npz" for k in expected} == {p.name for p in (root / "qm").iterdir()}
        and pilot["program"] == sources_for(root / "records/pilot.json")(labels.__file__)
        and pilot["source"] == labels.PREDICTIONS
        and pilot["good"]
        and set(pilot["subset"]) == set(lock["pilot"].values()),
        "Incomplete or modified panel",
    )
    return lock, panel, {r["uid"]: r for r in rows}, pilot["subset"]


def evaluate(root):
    lock, panel, rows, pilot = audit(root)
    receipts = {}
    examples = []
    for p in panel:
        errors = {}
        for view in ("original", "inverted") if p["inverted"] else ("original",):
            key = p["uid"] + "_" + view
            r = rows[key]
            c.require(
                r["parent"] == p["uid"]
                and r["view"] == view
                and r["group"] == p["group"]
                and r["normal"] == p["normal"]
                and r["band"] == p["site"][0]
                and r["z"] == p["z"]
                and r["net"] == 0,
                "Input mismatch",
            )
            path = root / "qm" / (key + "_base.npz")
            proof = labels.verify(path, r, lock)
            c.require(
                np.isfinite(proof["elapsed"])
                and proof["elapsed"] > 0
                and (key not in pilot or proof == pilot[key]),
                "Invalid run or changed pilot",
            )
            receipts[key] = proof
            with np.load(path, allow_pickle=False) as ref:
                absolute, err = compare(r, ref)
            errors[view] = err
            if view == "original":
                initial = absolute
        result = None
        if p["inverted"]:
            result = flip(errors["original"], errors["inverted"], p["normal"]).tolist()
        examples.append(
            dict(
                group=p["group"],
                parent=p["uid"],
                band=p["site"][0],
                heavy=p["heavy"],
                projection=p["t"],
                absolute=initial.tolist(),
                reversal=result,
                errors_D={k: v.tolist() for k, v in errors.items()},
            )
        )
    c.require(
        len(receipts) == len({v["file"] for v in receipts.values()}) == 134,
        "Repeated QM result",
    )
    original = summarize(examples, False)
    reversal = summarize(examples, True)
    c.require(
        [original[k]["n"] for k in FAMILIES] == [27, 31, 40]
        and all(reversal[k]["n"] == 12 for k in FAMILIES),
        "Unbalanced holdout",
    )
    # The undersized family is never independently qualified, even if the
    # predeclared equal-family statistic is supported.
    ok = all(d["macro"]["passed"] for d in (original, reversal))
    return dict(
        program=c.digest(__file__),
        lock=labels.PREDICTIONS,
        pilot=PILOT,
        observations=examples,
        labels=receipts,
        models=["R1", "R1+C"],
        resamples=RESAMPLES,
        seed=SEED,
        original=original,
        reversal=reversal,
        supported=ok,
        production=False,
        qm=dict(
            cpu_seconds=sum(v["elapsed"] for v in receipts.values()),
            newton=sum(v["newton"] for v in receipts.values()),
            max_electron_error=max(v["electrons_error"] for v in receipts.values()),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    a = p.parse_args()
    report = evaluate(a.root)
    for name in ("original", "reversal"):
        for k, record in report[name].items():
            print(
                name,
                k,
                record["n"],
                record["passed"],
                {m: v["mean"] for m, v in record["metrics"].items()},
            )
    print(report["supported"], report["qm"])
    print(c.save(a.root / "records/results.json", report))
