"""Original 52 confirm-only exports and signed 55A native readout replays."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

import native_byteff_scans
import native_directional
import native_scan_panel
from angular_profile import samples
from directional_fit import freeze, native, replay
from native_rank import selection
from native_scans import table
from native_shef import SERIAL
from nonbonded.identity import digest, read, save
from rank_cluster import export


def original(a, book, rows, auth):
    if digest(a.engine) != SERIAL or not a.weights or not a.external or len(rows) != 16:
        raise ValueError("Wrong engine or table")
    external = read(a.profile / "records/ff26-confirm.json", a.external)
    if (
        external["permit"] != a.permit
        or external["program"] != auth["programs"]["external"]
        or external["design"] != samples.DESIGN
        or external["spec"] != samples.NATIVE
    ):
        raise ValueError("Invalid upstream record")
    # The archived ten-point driver intentionally accepts only ten poses.
    control = dict(
        external,
        records={k: dict(v, values=v["values"][:10]) for k, v in external["records"].items()},
    )
    subset = [dict(r, poses=r["poses"][:10]) for r in rows]
    a.output.mkdir()
    checks = {}
    for r in subset:
        checks[r["key"]] = native_byteff_scans.replay(a.output / "ff26", r, control, a.engine)
    records = {}
    code = native_scan_panel.sources()
    for mode in table.MODES:
        groups = {}
        for row in subset:
            cfg, _, elements = export.decode(table.request(book, row, mode, 0))
            groups.setdefault(tuple(elements), []).append((cfg, row))
        for elements, group in groups.items():
            info = selection.plan(a.weights, group[0][0], list(elements))
            model = selection.load(a.weights, info)
            for _, r in group:
                key = r["key"] + "-" + mode
                result = native_scan_panel.execute(
                    book, r, mode, a.engine, model, info, a.output / key, False
                )
                records[key] = dict(
                    pair=r["key"], identity=r["identity"], role=r["role"], mode=mode, **result
                )
            del model
            print(len(records), mode, flush=True)
    if len(records) != 96 or len(checks) != 16 or code != native_scan_panel.sources():
        raise ValueError("Incomplete set of exports")
    print(
        save(
            a.output / "index.json",
            dict(
                phase="confirm",
                permit=a.permit,
                external=a.external,
                source=code,
                spec=table.SPEC,
                design=table.DESIGN,
                engine=SERIAL,
                records=records,
                failures=0,
                reference=checks,
            ),
        ),
        flush=True,
    )


def run(a):
    torch.set_num_threads(1)
    hidden = a.stage != "dev"
    if hidden != bool(a.permit):
        raise ValueError("Missing permission or wrong phase")
    book, rows = samples.join(a.profile, a.original, a.permit)
    if hidden:
        auth = read(a.profile / "evidence/open.json", a.permit)
        if auth["programs"]["panel"] != digest(Path(__file__)):
            raise ValueError("Unsealed native path")
        if a.stage == "original":
            original(a, book, rows, auth)
            return
        obj, w = freeze.readout(a.root, auth["sealed"])
        if not obj["origin"]["eligible"] or auth["decision"] != "release":
            raise ValueError("Unavailable readout")
        sources = dict(release=auth["sealed"])
    else:
        rows = [r for r in rows if r["role"] == "dev"]
        records, sources = replay.candidates(a.root)
        w = {k: r["weights"] for k, r in records.items()}
    code = native_directional.header(a.root, a.engine)
    if not a.previous or not a.index or (not hidden and a.index != native.BASE):
        raise ValueError("No verified baseline")
    base = read(a.previous / "index.json", a.index)
    if (
        not base["passed"]
        or base["permit"] != a.permit
        or base["engine"] != samples.ENGINE
        or code["base"] != base["source"]
        or len(rows) != 16
    ):
        raise ValueError("Changed baseline")
    a.output.mkdir()
    results = {}
    for row in rows:
        key = row["key"]
        source = a.previous / key / "p2"
        data = native.load_source(source, row, base["records"][key])
        for arm in sorted(w):
            name = key + "-" + arm
            results[name] = native_directional.evaluate(
                a.engine, source, a.output / name, row, *data, arm, w[arm]
            )
        print(key, len(results), flush=True)
    if len(results) != len(rows) * len(w) or code != native_directional.header(a.root, a.engine):
        raise ValueError("Incomplete readout")
    print(
        save(
            a.output / "index.json",
            dict(
                training=native.PROTOCOL,
                stage=a.stage,
                permit=a.permit,
                sources=sources,
                driver=code,
                previous=a.index,
                records=results,
            ),
        ),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "profile", "original", "engine", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("stage", choices=("original", "dev", "confirm"))
    p.add_argument("--weights", type=Path)
    p.add_argument("--external")
    p.add_argument("--permit")
    p.add_argument("--previous", type=Path)
    p.add_argument("--index")
    run(p.parse_args())
