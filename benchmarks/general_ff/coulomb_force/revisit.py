"""Apply the calibrated derivative to the old panel only after the new prediction lock."""

from __future__ import annotations

import argparse
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

from coulomb_force import approval, dataset, generate
from medium_coulomb.approval import require
from rigid_force.references import digest, read, write

SPEC = "510af47cc3aa0e39edb23246fa703b16b5faab56c52a9bb30711aedabca04071"
DESIGN = "91fa11558e5d6ef3bc3a40b95d532c6313dd33508da6ddf45f04380b4bc72a84"
REVISIT = "bdcf0399b0f460ae8704e4f77c42e928565a82dc4a3cb4b1e8e74d7ca5877d24"
PROGRAM = "b73f5378275e00b047ad995436fd88d072a67174d73d0465f2fd8e558fff3d2e"


def decision(root, model, pin, proof, archive):
    approval.approved(root, proof)
    status = read(model / "eval/lock.json", pin)
    m = read(model / "release/result.json", status["weights"])
    item = status["observations"]["confirm"]
    require(
        status["protocols"] == {"87": approval.calibrate.SPEC, "88": SPEC}
        and digest(model / "evidence/spec.md") == SPEC
        and status["purpose"] == "retrospective"
        and not status["targets"]
        and status["analysis"]["design"] == m["design"] == DESIGN
        and status["analysis"]["revisit"] == REVISIT
        and status["analysis"]["pilot"]["checks"] == proof
        and status["fit"] == m["fit"]
        and m["rows"] == 7296
        and m["readout"] == digest(model / "release/readout.npz")
        and m["controls"] == digest(model / "release/controls.npy")
        and digest(Path(generate.__file__)) == PROGRAM
        and item["identity"] < 1e-7
        and item["frames"] == 1152
        and item["arrays"] == digest(model / "eval/confirm-predictions.npz")
        and status["observations"]["dev"]["arrays"] == digest(model / "eval/dev-predictions.npz")
        and {"j1", "j72", "j88", "rp88", "rs88", "p88", "s88", "p78", "p65"} <= set(item["models"]),
        "Unverified holdout geometry or model",
    )
    checked = archive.roster
    require(
        list(checked.indices) == item["indices"]
        and [checked.doc["records"][i]["pair"] for i in checked.indices] == item["pairs"]
        and [checked.doc["records"][i]["key"] for i in checked.indices] == item["keys"],
        "Different validation order",
    )
    return item


def run(root, source, contacts, model, pin, proof, workers):
    require(1 <= workers <= 12, "Invalid CPU count")
    data = dataset.Data(source, contacts, "confirm")
    item = decision(root, model, pin, proof, data)
    batch = root / "qm/confirm"
    guard = root / "evidence/revisit.json"
    gate = dict(
        approval=proof,
        authorization=pin,
        program=digest(Path(__file__)),
        source=data.link,
        arrays=item["arrays"],
    )
    if guard.exists():
        require(read(guard, digest(guard)) == gate, "Existing extension with different proof")
    else:
        require(not batch.exists(), "Preexisting derivative labels")
        write(guard, gate)
    batch.mkdir(exist_ok=True)
    dest = root / "records/confirm.json"
    require(not dest.exists(), "Already complete")
    start = perf_counter()
    tokens = {}
    peak = fmax = 0.0
    reused = 0
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=generate.initialize,
        initargs=(root, source, contacts, "confirm", proof),
    ) as pool:
        for i, h, err, mx, old in pool.map(generate.one, data.roster.indices, chunksize=1):
            require(i not in tokens, "Repeated record")
            tokens[i] = h
            peak = max(peak, err)
            fmax = max(fmax, float(mx))
            reused += old
            if len(tokens) % 32 == 0 or len(tokens) == 1:
                print(len(tokens), reused, round(perf_counter() - start, 2), peak, fmax, flush=True)
    require(
        set(tokens) == set(data.index["pairs"])
        and {p.name for p in batch.iterdir()} == {i + ".json" for i in tokens},
        "Incomplete retrospective records",
    )
    decision(root, model, pin, proof, data)
    print(
        write(
            dest,
            dict(
                source=data.link,
                split="confirm",
                pairs=tokens,
                max_energy_difference=peak,
                max_force=fmax,
                workers=workers,
                seconds=perf_counter() - start,
                used=reused,
                approval=proof,
                program=PROGRAM,
                guard=digest(guard),
                authorization=pin,
                extension=digest(Path(__file__)),
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "source", "contacts", "model"):
        p.add_argument(k, type=Path)
    p.add_argument("pin")
    p.add_argument("proof")
    p.add_argument("workers", type=int)
    run(**vars(p.parse_args()))
