"""Compare graph-only parameter tables to PBE0 after the final snapshot is frozen."""

from __future__ import annotations

import time
from collections import Counter

import numpy as np
import torch
from spherical import GRID

from mbis import valence_shell
from medium.qm_metrics import COLUMNS, aggregate, decisions, numpy_scores, partitions
from medium.shards import OPTIONS
from medium.validate_reference import (
    PANELS,
    SCALES,
    arguments,
    checked,
    digest,
    frames,
    panels,
    read,
)
from predict import density_field, graph, laboratory
from qm_report import raw_parameters, score, tensor
from train import load_weights, save_json

TOTAL = {"primary": 576, "legacy": 288, "alternate": 96, "challenge": 160, "stress": 160}
METHODS = {
    "mbis",
    "source_full",
    "b5all_direct",
    "b5all_full",
    "b5all_cloud",
    "b7s",
    "b7e",
    "b8m",
    "b8m_direct",
    "b8m_full",
    "b8m_cloud",
}


def cloud(z, pred):
    q = pred["charge"]
    val = pred["valence"]
    _, core, outer = valence_shell(
        z,
        q.numpy(),
        pred["shell_population"].numpy(),
        pred["shell_inverse_width"].numpy(),
        step=GRID,
    )
    torch.testing.assert_close(q.new_tensor(outer.populations[:, 0]), val, rtol=0, atol=1e-12)
    torch.testing.assert_close(q.new_tensor(core), q + val, rtol=0, atol=1e-10)
    return dict(
        core=q + val,
        shell_population=val[:, None],
        shell_inverse_width=q.new_tensor(outer.inverse_widths),
        dipole=q.new_zeros(len(q), 3),
        quadrupole=q.new_zeros(len(q), 3, 3),
    )


def table(r, kind, x, control, new):
    g = graph(r["z"], r["graph"])
    q, source = raw_parameters(r)
    methods = {
        "b7s": (control["b7s"], None),
        "b7e": (control["b7e"], None),
        "mbis": (q, None),
        "b8m": (new["effective"], None),
    }
    if kind != "alternate":
        methods["source_full"] = (q, source)
    for arm, raw in (("b5all", control), ("b8m", new)):
        params = raw["physical"]
        charge = params["charge"]
        methods[arm + "_direct"] = (charge, None)
        methods[arm + "_full"] = (charge, laboratory(params, g, x))
        methods[arm + "_cloud"] = (charge, cloud(r["z"], params))
    if set(methods) != (METHODS - ({"source_full"} if kind == "alternate" else set())):
        raise ValueError("Unexpected ranks")
    return methods


def verified_scores(x, methods, grids, ref, field):
    tx = tensor(x)
    pts = {s: tensor(v) for s, v in grids.items()}
    worst = 0.0
    data = {}
    for k, (q, p) in methods.items():
        value = score(q, p, tx, pts, ref, field)
        raw = None if p is None else {name: v.numpy() for name, v in p.items()}
        alt = numpy_scores(tx.numpy(), grids, q.numpy(), raw, ref)
        np.testing.assert_allclose(value, alt, rtol=0, atol=1e-9)
        worst = max(worst, float(np.abs(alt - value).max()))
        data[k] = value
    return data, worst


def historical(route, challenge):
    route_data = read(route / "analysis/route_records.json")["records"]
    result = {v["uid"] + "_" + kind: v["scores"] for kind, rows in route_data.items() for v in rows}
    result.update(
        {
            uid + "_base": v["scores"]
            for uid, v in read(challenge / "analysis/challenge_records.json").items()
        }
    )
    if len(result) != 544:
        raise ValueError("Incomplete historical checks")
    return result


def check_previous(values, old):
    delta = 0.0
    for k in ("b7s", "b7e", "mbis", "b5all_direct"):
        np.testing.assert_allclose(values[k], old[k], rtol=0, atol=1e-9)
        delta = max(delta, float(np.max(np.abs(np.array(values[k]) - old[k]))))
    return delta


def load_tables(root, route, books):
    analysis = root / "analysis"
    freeze = read(analysis / "frozen.json")
    sources = {}
    tables = {}
    expected = {v["uid"] for _, rows in books.values() for v in rows}
    for name in ("selected", "baselines"):
        record = read(analysis / (name + ".json"))
        if record["panels"] != PANELS or record["molecules"] != len(expected):
            raise ValueError("Different panels")
        if name == "selected":
            if (
                record["source"] != freeze["source"]
                or record["manifest"] != freeze["manifest"]
                or record["checks"] != len(expected) * len(OPTIONS)
                or record["max_error"] > 1e-10
                or record["charge_error"] > 1e-10
            ):
                raise ValueError("Incomplete subset checks")
        else:
            for arm, h in record["sources"].items():
                checked(route / "runs" / arm / "model.pt", h)
            if record["error"] > 1e-10:
                raise ValueError("Invalid baseline")
        file = checked(analysis / (name + ".pt"), record["tables"])
        tables[name] = load_weights(file, "cpu")
        if set(tables[name]) != expected:
            raise ValueError("Incomplete molecular coverage")
        sources[name] = record["tables"]
    return tables, sources, freeze


def verify_frame(folder, store, reference, key):
    path = checked(folder / (key + ".npz"), reference["sha256"])
    with np.load(path) as archive:
        qm = dict(archive)
    grids = {s: store[key + "_" + s] for s in SCALES}
    return grids, qm


@torch.inference_mode()
def run(a):
    books = panels(a.root, a.route, a.challenge)
    tables, sources, freeze = load_tables(a.root, a.route, books)
    out = a.root / "analysis"
    pending = a.subset is not None
    ledger = out / ("reference_progress.json" if pending else "references.json")
    audit = read(ledger)
    if audit["panels"] != PANELS or audit["partial"] != pending:
        raise ValueError("Different audit")
    targets = set(a.subset) if pending else set(TOTAL)
    expected = {k: TOTAL[k] for k in targets}
    if any(audit["groups"][k]["completed"] != v for k, v in expected.items()):
        raise ValueError("Incomplete reference data")
    field = density_field()
    old = historical(a.route, a.challenge)
    rows = []
    start = time.perf_counter()
    for name, (folder, records) in books.items():
        with np.load(folder / "points.npz") as store:
            for subset, r, key, x in frames(name, records):
                if subset not in targets:
                    continue
                meta = audit["references"][key]
                if meta["subset"] != subset or meta["net"] != r["net"] or meta["band"] != r["band"]:
                    raise ValueError("Inconsistent reference data")
                uid = r["uid"]
                grids, ref = verify_frame(folder, store, meta, key)
                methods = table(
                    r, subset, tensor(x), tables["baselines"][uid], tables["selected"][uid]
                )
                values, delta = verified_scores(x, methods, grids, ref, field)
                previous = check_previous(values, old[key]) if name != "primary" else 0.0
                rows.append(
                    dict(
                        key=key,
                        uid=uid,
                        group=r["group"],
                        band=r["band"],
                        net=r["net"],
                        n=len(r["z"]),
                        subset=subset,
                        positive_homo=meta.get("positive_homo"),
                        homo=meta.get("homo"),
                        scores=values,
                        numpy_error=delta,
                        historical_error=previous,
                    )
                )
                if len(rows) % 50 == 0:
                    print("verified", len(rows), round(time.perf_counter() - start, 2), flush=True)
    if Counter(r["subset"] for r in rows) != expected or len(set(r["key"] for r in rows)) != len(
        rows
    ):
        raise ValueError("Incomplete comparisons")
    prefix = "diagnostic-" + "-".join(sorted(targets)) if pending else "molecular"
    path = out / (prefix + "-records.json")
    save_json(rows, path)
    groups = {
        name: aggregate(block, main=name == "primary") for name, block in partitions(rows).items()
    }
    result = dict(
        source=freeze["source"],
        panels=PANELS,
        references=digest(ledger),
        tables=sources,
        individual=digest(path),
        columns=COLUMNS,
        groups=groups,
        decisions=None if pending else decisions(groups),
        points=sum(audit["groups"][k]["points"] for k in expected),
        count=len(rows),
        scores=sum(len(r["scores"]) * len(COLUMNS) for r in rows),
        numpy_error=max(r["numpy_error"] for r in rows),
        historical_error=max(r["historical_error"] for r in rows),
    )
    save_json(result, out / (prefix + ".json"))
    for k in sorted(targets):
        print(k, {n: np.round(v["mean"][:2], 5).tolist() for n, v in groups[k]["metrics"].items()})
    print(
        result["decisions"],
        result["count"],
        result["scores"],
        result["numpy_error"],
        result["historical_error"],
    )


if __name__ == "__main__":
    parser = arguments()
    parser.add_argument("--subset", choices=tuple(TOTAL), nargs="+")
    torch.set_num_threads(1)
    run(parser.parse_args())
