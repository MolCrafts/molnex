"""Equal-weight, paired molecular error estimates. Never refit during scoring."""

from __future__ import annotations

import hashlib

import numpy as np

from molzoo.general_ff import physics, readout, supervision, vdw
from molzoo.general_ff.validation import encode, require

FIELDS = ("relative_energy_rmse", "force_component_rmse", "energy_range_abs")
DEV = ("spice/dev", "scan/dev", "spice/common", "scan/common")
SEED = 140144
REPLICATES = 4096
THRESHOLDS = dict(mean_pct=1.0, p95_pct=3.0, readout_saving_pct=20.0)


def base(name):
    return "spice" if name.startswith(("spice", "w")) else "joint"


def describe(heads, encoder_size):
    """Count only networks required for this prediction. Buffers are not weights."""
    results: dict[str, dict] = {}
    for name, group in heads.items():
        models = list(dict.fromkeys(h for h in (group.primary, group.late) if h is not None))
        count = sum(p.numel() for m in models for p in m.parameters())
        buffers = sum(b.numel() * b.element_size() for m in models for b in m.buffers())
        storage = sum(p.numel() * p.element_size() for m in models for p in m.parameters())
        results[name] = dict(
            reference=base(name),
            width=group.primary.width,
            networks=len(models),
            readout_parameters=count,
            total_parameters=encoder_size + count,
            readout_bytes=storage,
            buffer_bytes=buffers,
            total_weight_bytes=8 * encoder_size + storage,
            primary_fraction=group.primary_fraction,
            readout_sha256=[supervision.fingerprint(m) for m in models],
        )
    for row in results.values():
        control = results[row["reference"]]
        for key in ("readout_parameters", "total_parameters", "total_weight_bytes"):
            row[key + "_saved_pct"] = 100 * (1 - row[key] / control[key])
    return results


def errors(labels, result):
    parts, force = result
    y = parts.sum(axis=1)
    e, f = np.asarray(labels.energies), np.asarray(labels.forces)
    require(y.shape == e.shape and force.shape == f.shape, "Mismatched labels")
    return [
        float((y - e).std()),
        float(np.sqrt(np.mean((force - f) ** 2))),
        float(abs(np.ptp(y) - np.ptp(e))),
    ]


def score(rows, heads, support):
    """One evaluation per series and candidate. All dev frames remain in the score."""
    names = list(heads)
    predicted = readout.predict_many(heads, [r.graph for r in rows])
    sources = hashlib.sha256()
    records = []
    for i, row in enumerate(rows):
        graph, labels = row.graph, row.labels
        xyz = np.asarray(labels.positions)
        geo = physics.Geometry(graph, xyz)
        keep = physics.label_quality(xyz, labels.forces)
        key = row.item.uid
        sources.update(encode([key, row.item.key, xyz.shape]))
        for data in (xyz, labels.energies, labels.forces):
            sources.update(np.ascontiguousarray(data, dtype="<f8"))
        vals = [
            errors(labels, geo.evaluate(graph, predicted[name][i], physics.INTERNAL))
            for name in names
        ]
        require(np.isfinite(vals).all(), "Nonfinite molecular scores")
        unsupported = sorted({vdw.NAMES[t] for t in graph.types if not support[vdw.NAMES[t]]})
        records.append(
            dict(
                uid=key,
                frames=len(xyz),
                flagged=int((~keep).sum()),
                elements=sorted(set(graph.z.tolist())),
                unfitted_lj=unsupported,
                errors=vals,
            )
        )
    return dict(models=names, series=records, labels_sha256=sources.hexdigest())


def summary(x, uids):
    return dict(
        mean=x.mean(0).tolist(),
        median=np.median(x, 0).tolist(),
        p95=np.quantile(x, 0.95, axis=0).tolist(),
        worst=x.max(0).tolist(),
        worst_ids=[uids[i] for i in x.argmax(0)],
    )


def paired(x, control, uids, draws):
    """Draw indices once per panel so every contrast uses the same resamples."""
    diff = x - control
    denom = control[draws].mean(axis=1)
    require((denom > 0).all(), "Degenerate molecular reference")
    means = diff[draws].mean(axis=1)
    return dict(
        delta=diff.mean(0).tolist(),
        relative_pct=(100 * diff.mean(0) / control.mean(0)).tolist(),
        interval95=np.quantile(means, [0.025, 0.975], axis=0).tolist(),
        relative_interval95_pct=np.quantile(100 * means / denom, [0.025, 0.975], axis=0).tolist(),
        p95_delta_pct=(
            100 * (np.quantile(x, 0.95, axis=0) / np.quantile(control, 0.95, axis=0) - 1)
        ).tolist(),
        wins=(diff < 0).sum(0).tolist(),
        ties=(diff == 0).sum(0).tolist(),
        losses=(diff > 0).sum(0).tolist(),
        largest_delta=diff.max(0).tolist(),
        largest_delta_ids=[uids[i] for i in diff.argmax(0)],
    )


def summarize(evidence):
    records = evidence["series"]
    names = evidence["models"]
    uids = [r["uid"] for r in records]
    count = len(uids)
    values = np.array([r["errors"] for r in records], dtype=float)
    require(
        len(set(uids)) == count > 0
        and len(set(names)) == len(names)
        and values.shape == (count, len(names), len(FIELDS))
        and np.isfinite(values).all()
        and values.min() >= 0,
        "Invalid molecular errors",
    )
    draws = np.random.default_rng(SEED).integers(count, size=(REPLICATES, count))
    metrics = {}
    for j, name in enumerate(names):
        x = values[:, j]
        item = summary(x, uids)
        if name not in ("spice", "joint"):
            item["against"] = base(name)
        else:
            item["against"] = "joint" if name == "spice" else "spice"
        item["paired"] = paired(x, values[:, names.index(item["against"])], uids, draws)
        metrics[name] = item
    return dict(
        graphs=count,
        frames=sum(r["frames"] for r in records),
        flagged=sum(r["flagged"] for r in records),
        unfitted_lj_graphs=sum(bool(r["unfitted_lj"]) for r in records),
        elements={
            str(z): sum(z in r["elements"] for r in records)
            for z in sorted({z for r in records for z in r["elements"]})
        },
        metrics=metrics,
    )


def screen(summaries, descriptions):
    """A result can pass a prescreen only. Nothing in this routine promotes weights."""
    result = {}
    for name, info in descriptions.items():
        if name in ("spice", "joint") or name.startswith("w"):
            continue
        pairs = {tag: summaries[tag]["metrics"][name]["paired"] for tag in DEV}

        def max_entry(field):
            return max(
                (float(pair[field][k]), panel, FIELDS[k])
                for panel, pair in pairs.items()
                for k in (0, 1)
            )

        mean = max_entry("relative_pct")
        tail = max_entry("p95_delta_pct")
        upper = max(max(p["relative_interval95_pct"][1][:2]) for p in pairs.values())
        tests = dict(
            mean=mean[0] <= THRESHOLDS["mean_pct"],
            p95=tail[0] <= THRESHOLDS["p95_pct"],
            saving=info["readout_parameters_saved_pct"] >= THRESHOLDS["readout_saving_pct"],
        )
        result[name] = dict(
            reference=info["reference"],
            tests=tests,
            eligible=all(tests.values()),
            largest_mean_pct=list(mean),
            largest_p95_pct=list(tail),
            upper95_mean_pct=upper,
        )
    return result
