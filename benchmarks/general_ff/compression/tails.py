"""Inspect the cases whose error exceeds the teacher by 0.5 D without exposing graph IDs."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import molpy as mp
import numpy as np

from compression import measure
from field_response.common import require
from nonbonded.identity import digest, read, save
from predict import graph
from reference import DEBYE

MEASUREMENT = "d1ff5028fd9f7caa3306052025b731d438d8d14bb1ffe8294b16c21702e7cf8c"


def inspect(root, source):
    items, frames = measure.study(root)
    graphs = [graph(r["z"], r["graph"]) for r in items]
    geoms = measure.geometry(items, frames, graphs)
    baseline = np.load(root / "records/tables-full.npy", allow_pickle=False)
    ref, _ = measure.scores(baseline, items, geoms)
    spec = read(root / "records/measured.json", MEASUREMENT)
    require(
        spec["results"]["full"]["tables"] == digest(root / "records/tables-full.npy"),
        "Different baseline",
    )
    results = {}
    for label, (file, token) in source.items():
        require(digest(file) == token, "Incorrect output")
        table = np.load(file, allow_pickle=False)
        err, _ = measure.scores(table, items, geoms)
        hits = []
        start = 0
        views = {}
        for j, r in enumerate(items):
            n = len(r["z"])
            d = table[start : start + n] - baseline[start : start + n]
            start += n
            for i in r["poses"]:
                x, axes, _ = geoms[0][i]
                delta_q = d[:, 1] @ x * DEBYE
                delta_mu = np.einsum("iab,ia->b", axes, d[:, 2:4]) * DEBYE
                np.testing.assert_allclose(
                    delta_q + delta_mu, err[i, 2] - ref[i, 2], rtol=0, atol=1e-10
                )
                before, after = [float(np.linalg.norm(z[i, 2])) for z in (ref, err)]
                if after - before <= 0.5:
                    continue
                charge, local = [float(np.linalg.norm(v)) for v in (delta_q, delta_mu)]
                channel = "charge" if charge > local else "dipole"
                tag = frames[i]["subset"]
                record = dict(
                    ledger_row=j,
                    group=tag,
                    net=r["net"],
                    before_D=before,
                    after_D=after,
                    worse_D=after - before,
                    q_shift_D=charge,
                    local_shift_D=local,
                    largest_charge_e=float(abs(d[:, 1]).max()),
                    largest_site=mp.Element.by_number(int(r["z"][np.argmax(abs(d[:, 1]))])).symbol,
                    larger=channel,
                    other=bool(set(r["z"]) - {1, 6, 7, 8}),
                )
                hits.append(record)
        for group in ("independent", "alternate"):
            data = sorted((k for k in hits if k["group"] == group), key=lambda t: -t["worse_D"])
            views[group] = dict(
                n=len(data),
                channel=Counter(v["larger"] for v in data),
                net=Counter(v["net"] for v in data),
                peak_site=Counter(v["largest_site"] for v in data),
                other=sum(v["other"] for v in data),
                cases=data,
            )
        results[label] = views
        d = views["independent"]
        print(label, d["n"], d["channel"], d["net"], d["other"], d["peak_site"])
    return results


def run(root):
    d = read(root / "records/measured.json", MEASUREMENT)
    cases = inspect(
        root,
        {tag: (root / f"records/tables-{tag}.npy", r["tables"]) for tag, r in d["results"].items()},
    )
    print(
        save(
            root / "records/tails.json",
            dict(source=MEASUREMENT, code=digest(__file__), results=cases),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    run(p.parse_args().root)
