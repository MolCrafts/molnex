"""Fresh RHF/6-31G* dimer blocks from the campaign158 generator, new seeds only.

Calls the project's own geometry generator (``campaign158/labels.py::coords``)
and cold-start RHF labeller (``solve21.cold``) read-only, writing everything
under ``benchmarks/dimer/qm/``. Block indices never overlap the published
ones: ``train`` blocks start at 16 (published 0–15), ``dev``-distribution
blocks start at 2 (published dev 0–1 stay held out and are never generated
here), and no ``eval`` block is ever touched.

Run with the project's QM interpreter:
    source <ordinary-verlet>/advance144/runtime.sh   (from ordinary-verlet/)
    $QPY -IBu gen.py train 16 48 --workers 40
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import multiprocessing as mp
import os
import sys
import traceback
from pathlib import Path

OV = Path("/mdata/lijichen/physics-mlip/lab/projects/configurable-mlip/work/ordinary-verlet")
sys.path[:0] = [str(OV / "study153"), str(OV / "src")]
sys.path.append(os.environ["BASE"] + "/refs")
os.chdir(OV)
import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location("campaign158_labels", OV / "campaign158/labels.py")
L = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(L)  # definitions only; nothing runs at import
from data8 import REFBASE  # noqa: E402
from draw import bind28, geom, np, sha  # noqa: E402
from retry import extended  # noqa: E402
from solve21 import cold  # noqa: E402

OUT = Path(__file__).resolve().parent
sample = bind28(cold, MT=OUT, extended=extended, CODE=sha(OV / "study153/retry.py"), RESOLVE=sha(L.PLAN))
FIRST = {"train": 16, "dev": 2}


def label(job):
    c, j, z, g, x = job
    out = {}
    for k, mask in zip(("pair", "a", "b"), (g >= 0, g == 0, g == 1)):
        try:
            q = sample(z[mask], x[mask], f"new-{c}", 3 * j + ("pair", "a", "b").index(k))
            assert q["stats"]["scf_converged"] and np.shape(q["point"]["F"]) == (mask.sum(), 3)
            out[k] = (q["point"]["E"], np.asarray(q["point"]["F"]), np.asarray(q["point"]["dip"]))
        except Exception:
            return j, None, traceback.format_exc()[-300:]
    return j, out, None


def block(pool, split, c, b, limit, base=None):
    """Label one block. ``base`` replaces the generator's seed constant (a new,
    disjoint seed universe: all 100 block indices are then free)."""
    tag = f"{split}-{c}-{b:02}" if base is None else f"{split}-{c}-s{base}-{b:02}"
    path = OUT / ("test" if base == 7581216 else "data") / f"{tag}.npz"  # 7581216: held-out test universe
    path.parent.mkdir(exist_ok=True)
    if path.exists():
        return
    coords = L.coords if base is None else bind28(L.coords, SEED=base)
    d = coords(split, c, b)
    z, g, x, meta = d["z"], d["frag"], d["x"][:limit], d["meta"][:limit]
    res = dict((j, (o, err)) for j, o, err in pool.map(label, [(c, j, z, g, x[j]) for j in range(len(x))], chunksize=1))
    ok = np.array([j for j in range(len(x)) if res[j][0] is not None], int)
    arrays = dict(x=x[ok], z=z, frag=g, meta=meta[ok])
    for k, ids in (("pair", (0, 1)), ("a", (0,)), ("b", (1,))):
        ref = sum(REFBASE[geom.TYPES[c][i]] for i in ids)
        arrays[k] = np.stack([np.r_[res[j][0][k][0] - ref, res[j][0][k][1].ravel()] for j in ok])
        arrays["dip_" + k] = np.stack([res[j][0][k][2] for j in ok])
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.rename(path)
    print(f"{path.name}: {len(ok)}/{len(x)} labelled", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=list(FIRST))
    p.add_argument("first", type=int)
    p.add_argument("last", type=int, help="exclusive")
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--limit", type=int, default=256)
    p.add_argument("--seed-base", type=int, default=None, help="alternative generator seed constant")
    a = p.parse_args()
    if a.seed_base is None:
        assert FIRST[a.split] <= a.first < a.last <= 100, "block index reserved"
    else:  # seeds used are base + {0,100,200} + b: keep clear of the published universe
        assert abs(a.seed_base - L.SEED) > 1000 and 0 <= a.first < a.last <= 100
    with cf.ProcessPoolExecutor(a.workers, mp_context=mp.get_context("fork")) as pool:
        for b in range(a.first, a.last):
            for c in (1, 5):
                block(pool, a.split, c, b, a.limit, a.seed_base)
