"""Use the matched FFTW water driver for the eight original zero-step contrasts."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import native_fft_water as native
from fft_water import terms
from fixed_fit.contract import require
from liquid_check import system as water
from nonbonded.identity import digest, read, save
from rank_water import audit, series
from water_terms import cases


def run(a):
    a.engine = terms.ENGINE
    a.dest = a.archive.parent / "terms"
    pins = native.verify(a)
    header = terms.header(a.root, Path(__file__))
    require(
        header["launcher"] == digest(native.__file__) and pins == header["native"],
        "Wrong native launcher",
    )
    builds, refs = terms.controls(a.root, a.source)
    if a.sample != cases.PILOT:
        require(a.proof, "Need a pilot")
        pilot = read(a.root / "records/terms-warm.json", a.proof)
        require(
            pilot["header"] == header
            and pilot["verified"]
            and set(pilot["rows"]) == {cases.PILOT}
            and pilot["seed"] is None
            and not pilot["pilot"],
            "Invalid preflight",
        )
    tag = a.sample if a.seed is None else f"{a.sample}-{a.seed}"
    target = a.root / f"records/terms-{tag}.json"
    require(not target.exists(), "Existing term analysis")
    rows = {}
    for slot, xyz, controls in terms.frames(a, builds, refs):
        data = {}
        status = {}
        for key in cases.VARIANTS:
            with tempfile.TemporaryDirectory() as tmp:
                inputs, case = cases.variant(refs, key, slot, xyz, Path(tmp))
                dest = a.dest / case["stage"] / case["name"]
                if not (dest / "status.json").exists():
                    native.launch(a, case, dest, series.write(inputs, case, dest), pins)
                else:
                    m = read(dest / "status.json")
                    require(
                        m["engine"] == a.engine and m["cores"] == a.cores,
                        "Different engine or cores",
                    )
                rec, t, x, _ = audit.trial(inputs, a.dest, case, header["launcher"], pins, a.proof)
            data[key] = cases.observation(t[0], x[0])
            status[key] = rec["status"]
        proof = cases.validate(data, controls)
        rows[slot] = dict(
            status=status, checks=proof, data=cases.compact(data), control=cases.compact(controls)
        )
        print(slot, proof, flush=True)
    require(len(rows) == (1 if a.sample == cases.PILOT else 8), "Missing snapshot")
    print(
        save(
            target,
            dict(
                header=header,
                rows=rows,
                sample=a.sample,
                seed=a.seed,
                origin=a.origin,
                pilot=a.proof,
                verified=True,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "source", "archive", "lmp", "mpx"):
        p.add_argument(k, type=Path)
    p.add_argument("sample", choices=(cases.PILOT, *series.MODES))
    p.add_argument("--seed", type=int, choices=water.SEEDS)
    p.add_argument("--cores", type=int, required=True, nargs=4)
    p.add_argument("--origin")
    p.add_argument("--proof")
    run(p.parse_args())
