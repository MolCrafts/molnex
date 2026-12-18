"""Read all shipped single points through MolPy. Independently check forces from a clean build."""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

import numpy as np

import native_compact_response as small
from compact_response import export
from field_response import common as c
from native_rank.validation import peak
from nonbonded.pair_export import REAL

CLEAN = "092775e5f45f776409daf8f373f40d901695cc9a2a84ec7551cfa65faecb895f"


def run(a):
    c.require(c.digest(a.clean) == CLEAN and c.digest(a.stock) == small.STOCK, "Unexpected engine")
    base = a.kit / "examples"
    poses = c.read(base / "poses.json")
    results = {}
    rejects = {}
    a.dest.mkdir(parents=True)
    check = small.test.parent.check
    for t in sorted(base.glob("*/table/parameters.json")):
        folder = t.parent.parent
        book = c.read(t)
        rank = book["meta"]["rank"]
        for branch in ("off", "on") if book["response"] else ("off",):
            key = folder.name + "-" + branch
            d = a.dest / key
            src = folder / branch
            rows, updates, xyz, deck = export.inputs(t.parent, poses, on=branch == "on")
            stamps = {v.name: c.digest(v) for v in src.iterdir()}
            c.require(
                set(stamps) == set(deck)
                and all((src / k).read_text() == s for k, s in deck.items()),
                "Not the table export",
            )
            exe = a.clean if rank else a.stock
            text, proof = check.runner.engine_case(exe, src, d, stamps, 1)
            pos = np.concatenate(xyz)
            x, force, thermo = check.reader.frames(d / "frames.dump", text, len(pos), 0, bool(rank))
            np.testing.assert_allclose(x[0], pos, rtol=0, atol=1e-11)
            if rank:
                ref, force0 = small.test.validation.derivatives(rows, updates, x[0])
            else:
                molecule = np.repeat(np.arange(len(rows)), [len(v) for v in xyz])
                q = np.concatenate([r["q"] for r in rows])
                i, j = np.nonzero(np.triu(molecule[:, None] != molecule[None], 1))
                r = pos[i] - pos[j]
                dist = np.linalg.norm(r, axis=1)
                terms = REAL * q[i] * q[j] / dist
                by_pair = (terms / dist**2)[:, None] * r
                force0 = np.zeros_like(pos)
                np.add.at(force0, i, by_pair)
                np.add.at(force0, j, -by_pair)
                ref = terms.sum()
            energy = float(thermo[0, 1])
            errors = dict(
                energy=float(abs(ref - energy)),
                force=peak(force[0] - force0),
                net=peak(force[0].sum(0)),
            )
            c.require(max(errors.values()) < 1e-7, "Different independent reference")
            results[key] = dict(
                e=energy,
                engine="extended" if rank else "stock",
                force_max=peak(force[0]),
                errors=errors,
                proof=proof,
                inputs=stamps,
            )
            print(key, energy, max(errors.values()), flush=True)
            if folder.name == "shared-2-all":
                out = a.dest / ("reject-" + branch)
                shutil.copytree(src, out)
                test = subprocess.run(
                    [a.stock, "-in", "system.in"],
                    cwd=out,
                    capture_output=True,
                    text=True,
                    timeout=40,
                    check=False,
                )
                log = test.stdout + test.stderr
                (out / "response.txt").write_text(log)
                errors = [ln for ln in log.splitlines() if "ERROR" in ln]
                print("stock", branch, test.returncode, errors, flush=True)
                c.require(
                    test.returncode > 0 and errors, "Original engine accepted extended inputs"
                )
                rejects[branch] = {"status": test.returncode, "log": c.digest(out / "response.txt")}
    c.require(len(results) == 19 and len(rejects) == 2, "Incomplete replay")
    print(
        c.save(
            a.dest / "summary.json",
            dict(
                program=c.digest(__file__),
                stock=small.STOCK,
                clean=CLEAN,
                results=results,
                rejected=rejects,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("kit", "clean", "stock", "dest"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
