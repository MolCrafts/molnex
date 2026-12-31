"""Audit the same coordinates and unmodified charges in two field evaluators."""

from __future__ import annotations

import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from compare.catalog import SCORES, args, panel
from medium.assess import verified_scores, verify_frame
from medium.validate_reference import checked, digest, read
from production.assessment import field, grids
from qm_report import tensor
from train import save_json

DATA = {}


def validate_tables(root, name="catalog"):
    f = root / "records"
    meta = read(f / (name + "-official.meta.json"))
    tables = read(checked(f / (name + "-official.json"), meta["records"]))
    inputs = read(checked(f / (name + ".json"), meta["catalog"]))
    if set(inputs) != set(tables) or len(inputs) != meta["templates"]:
        raise ValueError("Incomplete graph coverage")
    for uid, row in inputs.items():
        for name, m in meta["models"].items():
            vals = tables[uid][name]
            missing = sorted(set(row["z"]) - set(m["elements"]))
            if missing:
                if vals != {"missing": missing}:
                    raise ValueError("Domain mismatch")
                continue
            if "params" not in vals:
                raise ValueError(f"Unexpected failure {uid} {name} {vals}")
            if abs(sum(vals["params"]["q"]) - row["net"]) > 1e-5:
                raise ValueError(uid)
            if name == "pol" and set(vals.get("induced", {})) != set(row["frames"]):
                raise ValueError("Missing dipoles")
    return inputs, tables, meta


def multipoles(q, mu):
    n = len(q)
    return dict(
        core=q,
        shell_population=q.new_zeros(n, 1),
        shell_inverse_width=q.new_ones(n, 1),
        dipole=tensor(mu),
        quadrupole=q.new_zeros(n, 3, 3),
    )


@torch.inference_mode()
def score(i):
    name, folder, sub, row, key, x, meta, _ = DATA["cases"][i]
    uid = row["uid"]
    fid = name + "/" + key
    source = DATA["catalog"][uid]
    old = DATA["previous"][fid]
    if (
        source["frames"][fid] != x
        or row["z"] != source["z"]
        or old["uid"] != uid
        or old["subset"] != sub
        or old["reference"] != meta["sha256"]
        or old["group"] != row["group"]
    ):
        raise ValueError(fid)
    output = dict(old, scores=dict(old["scores"]))
    tables = DATA["tables"][uid]
    methods = {}
    if "params" in tables["ff"]:
        methods["ff"] = (tensor(tables["ff"]["params"]["q"]), None)
    if "params" in tables["pol"]:
        q = tensor(tables["pol"]["params"]["q"])
        mu = tables["pol"]["induced"][fid]
        methods["pol_q"] = (q, None)
        methods["pol"] = (q, multipoles(q, mu))
    # Always re-score a control to detect a possible frame or axis mismatch.
    methods["r1"] = (DATA["r1"][uid]["effective"], None)
    points, reference = verify_frame(folder, grids(folder), meta, key)
    values, error = verified_scores(x, methods, points, reference, field())
    np.testing.assert_allclose(values["r1"], old["scores"]["r1"], rtol=0, atol=1e-10)
    output["scores"].update(values)
    output["external_check"] = error
    return output


def main(a):
    torch.set_num_threads(1)
    if not 1 <= a.workers <= 16:
        raise ValueError(a.workers)
    start = time.monotonic()
    cat, tables, meta = validate_tables(a.root)
    info = read(a.run / "analysis/selected.json")
    r1 = torch.load(
        checked(a.run / "analysis/selected.pt", info["tables"]),
        map_location="cpu",
        weights_only=True,
    )
    old = read(checked(a.run / "analysis/records.json", SCORES))
    cases = panel(a)
    DATA.update(cases=cases, catalog=cat, tables=tables, previous={r["key"]: r for r in old}, r1=r1)
    rows = []
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("fork")) as pool:
        for j, r in enumerate(pool.map(score, range(len(cases)), chunksize=6), 1):
            rows.append(r)
            if j % 256 == 0 or j == len(cases):
                print(j, round(time.monotonic() - start, 1), flush=True)
    if len(rows) != len(old) or {o["key"] for o in rows} != set(DATA["previous"]):
        raise ValueError("Incomplete scoring")
    path = a.root / "records/molecular.json"
    save_json(rows, path)
    result = dict(
        seconds=time.monotonic() - start,
        tables=meta["records"],
        prior=SCORES,
        scores=digest(path),
        frames=len(rows),
        grid_points=sum(r["points"] for r in rows),
        check=max(r["external_check"] for r in rows),
    )
    save_json(result, path.with_suffix(".meta.json"))
    print(result)


if __name__ == "__main__":
    p = args()
    p.add_argument("--workers", type=int, default=10)
    main(p.parse_args())
