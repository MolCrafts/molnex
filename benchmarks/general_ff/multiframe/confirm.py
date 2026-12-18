"""24A paired confirmation, behind the release lock. No model sees a second geometry."""

from __future__ import annotations

import argparse
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from compare import molecular
from medium.assess import verified_scores, verify_frame
from multiframe import diagnostic, external, freeze, quantum_pairs, tables
from nonbonded.identity import digest, read, save
from production.assessment import field, grids
from qm_report import tensor

LABELS = "a63de05ca1158b85e14c1fc8646785a855ee5e22089a5c350c5ed85f8e14cafe"
OTHER = "f6d0289871c3161a398443d3953aaaa815b3913391526e5c1f16bb7d3a182700"
DATA = {}


def inputs(root, work):
    if not freeze.OUT or digest(work / "evidence/diagnostic.md") != diagnostic.PROTOCOL:
        raise ValueError("Unsigned selection or diagnostics")
    release = read(work / "release/manifest.json", freeze.OUT)
    if release["task"] != "24A" or digest(work / "evidence/freeze.md") != release["freeze"]:
        raise ValueError("Changed readout")
    info, books = quantum_pairs.panels(root, external.CONFIRM)
    if info["purpose"] != "confirm" or [len(books[k]) for k in ("independent", "alternate")] != [
        768,
        489,
    ]:
        raise ValueError("Incomplete panel")
    return (
        info,
        books,
        [{k: r[k] for k in ("uid", "net", "z", "graph")} for r in books["independent"].values()],
    )


@torch.inference_mode()
def pair(uid):
    q = DATA["ours"][uid]
    table = DATA["official"][uid]
    terms = {k: (tensor(v), None) for k, v in q.items()}
    if "params" in table["ff"]:
        terms["ff"] = tensor(table["ff"]["params"]["q"]), None
    has_pol = "params" in table["pol"]
    if has_pol:
        terms["pol_q"] = tensor(table["pol"]["params"]["q"]), None
    rows = []
    target = []
    for k in ("independent", "alternate"):
        if uid not in DATA["book"][k]:
            continue
        row = DATA["book"][k][uid]
        ledger = DATA["ledger"]
        meta = ledger["references"][k][uid]
        folder = DATA["root"] / k
        store = grids(folder)
        points, ref = verify_frame(folder, store, meta, uid + "_base")
        checked = quantum_pairs.check(row, ref, store, ledger["panels"][k])
        if any(meta[t] != v for t, v in checked.items()):
            raise ValueError("Stale quantum reference")
        if has_pol:
            permanent = terms["pol_q"][0]
            terms["pol"] = permanent, molecular.multipoles(permanent, table["pol"]["induced"][k])
        scores, error = verified_scores(row["x"], terms, points, ref, field())
        target.append(diagnostic.targets(row, points, ref))
        rows.append(
            dict(
                uid=uid,
                group=row["group"],
                n=len(row["z"]),
                net=row["net"],
                elements=sorted(set(row["z"])),
                reference=meta["sha256"],
                name=k,
                scores=scores,
                positive_homo=meta["positive_homo"],
                rmsd=row.get("rmsd", 0.0),
                check=error,
            )
        )
    result = None
    if len(rows) == 2:
        result = diagnostic.compare(
            DATA["book"]["independent"][uid], *target, q, [r["scores"] for r in rows]
        )
    return rows, result


def run(a):
    torch.set_num_threads(1)
    info, books, rows = inputs(a.root, a.work)
    folder = a.work / "evaluation"
    folder.mkdir(exist_ok=True)
    dst = folder / "tables.npz"
    if a.mode == "tables":
        if not (a.b8m and a.r1 and a.control):
            raise ValueError("Missing table source")
        print(tables.write(dst, rows, external.CONFIRM, a.b8m, a.r1, a.work, control=a.control))
        return
    if not a.export or not 1 <= a.workers <= 12:
        raise ValueError("Missing export or wrong worker count")
    ours, report = tables.open_tables(dst, rows, a.export, control=True)
    ledger = read(a.root / "cpu/references.json", LABELS)
    if report["input"] != external.CONFIRM or any(
        ledger[k] != info[k]
        for k in ("purpose", "calculator", "panels", "acceptance", "per_charge")
    ):
        raise ValueError("Wrong panel")
    expected = read(a.root / "records/catalog-official.meta.json", OTHER)
    cat, official, meta = molecular.validate_tables(a.root)
    if (
        expected != meta
        or meta["origin"] != external.CONFIRM
        or meta["induction"] != "torch.float32"
        or cat != external.catalogue(a.root)
        or set(cat) != set(ours)
    ):
        raise ValueError("Different external protocol")
    DATA.update(ours=ours, official=official, ledger=ledger, book=books, root=a.root)
    out = []
    floors = {}
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("fork")) as pool:
        for i, (items, bound) in enumerate(pool.map(pair, ours, chunksize=6), 1):
            out.extend(items)
            if bound:
                floors[items[0]["uid"]] = bound
            if i % 128 == 0:
                print(i, len(out), len(floors), flush=True)
    worst = max(r["check"] for r in out)
    if len(out) != 1257 or set(floors) != set(books["alternate"]) or not 0 <= worst < 1.0e-9:
        raise ValueError("Incomplete confirmation")
    result = dict(
        protocol=external.CONFIRM,
        release=freeze.OUT,
        labels=LABELS,
        external=OTHER,
        tables=a.export,
        source=digest(Path(__file__)),
        diagnostic=digest(Path(diagnostic.__file__)),
        check=worst,
        records=out,
        floors=floors,
    )
    print(worst, save(folder / "records.json", result))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "work"):
        p.add_argument(k, type=Path)
    p.add_argument("mode", choices=("tables", "score"))
    for k in ("b8m", "r1", "control"):
        p.add_argument("--" + k, type=Path)
    p.add_argument("--export")
    p.add_argument("--workers", type=int, default=6)
    run(p.parse_args())
