"""Score a complete frozen 29 partition, computing all frames with one table per graph."""

from __future__ import annotations

import argparse
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from cloud_fit import freeze as cloud
from cross_domain import freeze as context
from generalization import freeze, readouts
from long_range import curves
from long_range.quality import boundaries, portions
from nonbonded import sealed
from nonbonded.identity import digest, read, save
from rigid_force import freeze as forces
from rigid_force import radial

STATE = {}


def releases(a):
    jobs = {"27A": (a.organic, freeze.OUT)}
    if a.section != "A":
        if not a.forces or not a.physical:
            raise ValueError("Missing second-stage locks")
        jobs.update({"30A": (a.forces, forces.OUT), "31B": (a.physical, cloud.OUT)})
    elif a.forces or a.physical:
        raise ValueError("Unexpected later candidate on A")
    return curves.required(a.section, jobs)


def predict(item):
    i, g = item
    row = STATE["rows"][g["index"]]
    _, x, s = portions(row, STATE["fields"])
    l, r = g["left"], g["right"]
    a, b = STATE["sites"][l], STATE["sites"][r]
    keys = STATE["keys"]
    d = STATE["fields"]["distance"][s]
    out, _ = readouts.predict(a, b, x, keys)
    np.testing.assert_allclose(out["nearest"], d, atol=1.0e-10, rtol=0.0)
    check = 0.0
    if i % 64 == 0 or g["polar_elements"]:
        j = int(np.argmin(abs(d - 3.5)))
        pick = slice(j, j + 1)
        sample = {k: v[pick] for k, v in out.items()}
        check = readouts.fd_check(a, b, x[pick], sample, keys)
    u, v = radial.lj_point(
        STATE["upstream"][l]["ff"], STATE["upstream"][r]["ff"], *radial.displacement(x, row["n"])
    )
    values = dict(pid=np.full(len(x), i, dtype=np.int32), ff=u, f_ff=v)
    for k in keys:
        values[k] = out[k]
        values["f_" + k] = out["f_" + k]
    if g["polar_elements"]:
        official = STATE["pol"]
        if official["index"] != g["index"] or official["pair"] != g["pair"]:
            raise ValueError("Pol identity mismatch")
        polar = np.asarray(official["values"])
        if polar.shape != (len(x), 4) or not np.isfinite(polar).all():
            raise ValueError("Missing Pol")
        values.update(pol=polar[:, 0], f_pol=polar[:, 1:])
    else:
        values.update(pol=np.full(len(x), np.nan), f_pol=np.full((len(x), 3), np.nan))
    for k in ("energy", "distance", "force", "net", "gap", "order"):
        values[k] = STATE["fields"][k][s]
    if not boundaries(d)["main"].any() or any(
        not np.isfinite(z).all() for k, z in values.items() if k not in ("pol", "f_pol")
    ):
        raise ValueError("Missing main interval or invalid values")
    return values, check, float(out["pivot"].min()), float(out["solve"].max())


def run(a):
    begin = time.monotonic()
    stamps = releases(a)
    section = a.section
    if not 1 <= a.workers <= 12:
        raise ValueError("Invalid worker count")
    folder = a.root / "evaluation"
    check = read(folder / (section + "-official.json"), a.comparator)
    if (
        check["section"] != section
        or check["releases"] != stamps
        or check["roster"] != curves.RESERVE
        or check["source"] != digest(Path(__file__).with_name("external.py"))
        or check["upstream"] != digest(Path(radial.__file__).with_name("upstream.py"))
        or check["tables"] != curves.EXTERNAL
    ):
        raise ValueError("Changed official test")
    desc, rows, fields, r1, tables = curves.inputs(a.root, section, stamps)
    keys = readouts.NAMES + (readouts.EXTRA if section != "A" else ())
    cache = readouts.tablebook(a.production, a.des, a.context, a.organic, a.forces)
    ids = sorted({g[k] for g in desc for k in ("left", "right")})
    sites = {l: cache.get(r1[l]) for l in ids}
    STATE.update(
        rows=rows, fields=fields, sites=sites, keys=keys, upstream=tables, pol=check["pol"]
    )
    print(section, len(desc), len(sites), cache.worst, time.monotonic() - begin, flush=True)
    results = []
    chk = err = 0.0
    pivot = 1.0
    # The forked workers read shared NumPy arrays only. The graph network has
    # finished all inference in the parent, and native BLAS is single threaded.
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=mp.get_context("fork")) as pool:
        for result, d, p, e in pool.map(predict, enumerate(desc), chunksize=2):
            chk = max(chk, d)
            pivot = min(pivot, p)
            err = max(err, e)
            results.append(result)
            if len(results) % 64 == 0:
                print(
                    section,
                    len(results),
                    round(time.monotonic() - begin, 2),
                    chk,
                    pivot,
                    err,
                    flush=True,
                )
    data = {k: np.concatenate([r[k] for r in results]) for k in results[0]}
    np.testing.assert_array_equal(np.bincount(data["pid"]), [g["frames"] for g in desc])
    dst = folder / (section + ".npz")
    np.savez(dst, **data)
    info = dict(
        section=section,
        versions={"25": sealed.OUT, "26A": context.OUT, **stamps},
        programs=[digest(Path(m.__file__)) for m in (curves, radial, readouts)],
        program=digest(Path(__file__)),
        reserve=curves.RESERVE,
        comparator=a.comparator,
        records=desc,
        arrays=digest(dst),
        methods=keys,
        seconds=time.monotonic() - begin,
        checks=dict(graphs=len(ids), drift=cache.worst, difference=chk, pivot=pivot, residual=err),
    )
    print(
        section,
        len(results),
        info["checks"],
        info["seconds"],
        save(dst.with_suffix(".json"), info),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "des", "context", "organic", "production"):
        p.add_argument(k, type=Path)
    p.add_argument("section", choices=curves.PARTITIONS)
    p.add_argument("comparator")
    for k in ("forces", "physical"):
        p.add_argument("--" + k, type=Path)
    p.add_argument("--workers", type=int, default=6)
    torch.set_num_threads(1)
    run(p.parse_args())
